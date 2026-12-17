"""The dataset (M3, at D2's small scale first): top players' real decisions, each paired with what that player saw.

For each game:
  1. its replay's commands are read (warroom/replay.py), and each player's selection is replayed message by
     message, so every order knows which units it moved (DL-7: selections folded into the order);
  2. the trainer re-simulates the replay headless and writes that player's observation at every frame where an
     order was given (-wrextract ... -wrextractframes), with the same builder live play uses (M1 parity);
  3. each order becomes one example: observation -> (order type, unit rows, target row or map point, template,
     angle, frames until that player's next order).
A replay our build doesn't re-simulate exactly stops at its first mismatch, so its extraction ends early and the
game is dropped by itself.

    python -m bot.extract --map "[RANK] Vendetta ZH v1" --until 270 --parallel 8
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np

os.environ.setdefault("WARROOM_DATA", r"C:\WarRoomBot\wrdata")   # (29 Oct: the SSD; D: is the slow archive disk)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import buttons, ladder, obs_spec as S  # noqa: E402
from warroom.replay import (ARG_BOOL, ARG_INT, ARG_LOC, ARG_OBJ, ARG_REAL, CREATE_TEAM, ADD_TEAM, NON_ACTIONS,  # noqa: E402
                            SELECT_TEAM, SELECTION, read_replay)

OFF = S.offsets()
CHUNK = OFF["actions"]
OUT = r"C:\WarRoomBot\data"
PRO_REPLAYS = os.environ.get("WARROOM_REPLAYS", r"C:\WarRoomBot\wrdata\builds\replays")
FIRST_LOOK = 30              # the frame of the bot's first observation in play (bridge); the "wait" row is taken there
INDEX = os.environ.get("WARROOM_INDEX", r"C:\WarRoomBot\wrdata\builds\index.json")
WINE = os.name != "nt"        # on Linux (hosta) the trainer runs under Wine: its file arguments are Z:\ paths


def wpath(p: str) -> str:
    return "Z:" + os.path.abspath(p).replace("/", "\\") if WINE else p
COMPATIBLE = {"216b3eea-81fb5632", "b9db8815-81fb5632", "913e0fa4-81fb5632", "0b1c9440-81fb5632", "e9fc88ff-81fb5632"}
E = S.ENTITY.index

# engine message -> the model's order type (bot/obs_spec.py ORDERS); others are not decisions the model makes
TYPE = {1068: "move", 1069: "attack_move", 1059: "attack_object", 1074: "stop", 1072: "guard_position",
        1075: "scatter", 1061: "force_attack_ground", 1071: "waypoint", 1060: "force_attack_object",
        1073: "guard_object", 1047: "queue_unit", 1043: "rally_point", 1049: "construct", 1050: "construct",
        1045: "queue_upgrade", 1048: "cancel_unit", 1052: "sell", 1051: "cancel_construct", 1064: "repair",
        1066: "enter", 1054: "evacuate", 1053: "exit", 1067: "dock", 1042: "power_at_object",
        1041: "power_at_location", 1040: "power", 1086: "power_override_destination", 1038: "weapon_at_location",
        1079: "switch_weapon", 1044: "buy_science", 1096: "mine_clearing",
        1065: "resume_construction", 1062: "get_repaired",
        # 1078 is TOGGLE_OVERCHARGE: until 28 Oct it was wrongly read as a weapon switch
        1078: "overcharge", 1076: "internet_hack", 1039: "weapon_at_object", 1037: "weapon", 1046: "cancel_upgrade",
        1094: "create_formation", 1057: "combat_drop_object", 1056: "combat_drop_location"}
# left out on purpose, checked on the replays: 1097 a client setting the game sends by itself; 27 (CLEAR_GAME_DATA)
# always the last message of a replay; 1093 (SELF_DESTRUCT) the loser surrendering, 8 s (median) before the end;
# beacons and cheering (talking to the opponent, not playing)
NOT_DECISIONS = {1097, 27, 1093}
COMMUNICATION = {"PLACE_BEACON", "REMOVE_BEACON", "SET_BEACON_TEXT", "DO_CHEER"}
DROPPED = Counter()          # every other order type the extraction skips, reported at the end (nothing silently lost)
ORDER = {n: i for i, n in enumerate(S.ORDERS)}


VOCABS = ("templates", "upgrades", "powers", "sciences")
VOCAB_DIR = os.path.join(ladder.TRAINER, "UserData", "WarRoom")
_vocab_lock = threading.Lock()


def vocabulary(prefix: str | None = None) -> dict:
    """Engine ids -> indices in the model's vocabularies: template ids, upgrade name keys, special power ids (and
    power types -> their indices), science numbers. With `prefix`, the files an extraction run wrote beside its output
    (<out>.templates.json, ...): they must equal the canonical ones (the bridge writes those), or the run's indices
    would mean other things than the model's; the first run creates any canonical file still missing."""
    out = {}
    for kind in VOCABS:
        canon = os.path.join(VOCAB_DIR, kind + ".json")
        if prefix:
            with open(f"{prefix}.{kind}.json", encoding="utf-8") as f:
                mine = json.load(f)
            with _vocab_lock:
                if not os.path.isfile(canon):
                    with open(canon, "w", encoding="utf-8") as f:
                        json.dump(mine, f)
            with open(canon, encoding="utf-8") as f:
                if json.load(f) != mine:
                    raise RuntimeError(f"{kind}.json of this run differs from {canon}: rebuild or re-extract everything")
            rows = mine
        else:
            with open(canon, encoding="utf-8") as f:
                rows = json.load(f)
        out[kind] = {r[-1]: i for i, r in enumerate(rows)}
        if kind == "templates":
            out["template_names"] = [r[0] for r in rows]
        if kind == "powers":
            # (30 Oct) a power on several buttons (the battle plans): its further buttons are rows [button, type, id,
            # option] after the powers (WarRoomObs.cpp buildPowerChoices); the power's own row is its lowest option
            out[kind] = {r[2]: i for i, r in enumerate(rows) if len(r) == 3}
            out["power_choices"] = {(r[2], r[3]): i for i, r in enumerate(rows) if len(r) == 4}
            types = {}
            for i, r in enumerate(rows):
                types.setdefault(r[1], []).append(i)
            out["power_types"] = types
    return out


def decisions(rep) -> list[dict]:
    """Every player's orders with the units selected when they gave them."""
    sel, teams = {}, {}
    order, team_order = {}, {}   # (30 Oct) the same selections in message order: the game moves a group's members in
                                 # that order (interface proof: a different order shifted a Humvee's path); proof only
    queued = {}              # (producer, production id) -> engine template id, from the player's own train orders
    chose = set()            # players who have changed their selection (until then the engine's own: their CC)
    seen = Counter()         # (frame, player, type) -> messages so far: names one message exactly (WARROOM_DROP_CMDS)
    out = []
    for c in rep.commands:
        p = c.player
        occ = seen[(c.frame, p, c.type)]
        seen[(c.frame, p, c.type)] += 1
        s = sel.setdefault(p, set())
        if c.type in SELECTION or c.type in SELECT_TEAM or c.type in ADD_TEAM:
            chose.add(p)
        if c.type in SELECTION:
            ids = [v for t, v in c.args if t == ARG_OBJ]
            if c.type in (1001, 1002):
                new = next((v for t, v in c.args if t == ARG_BOOL), True)
                sel[p] = set(ids) if new else s | set(ids)
                order[p] = list(ids) if new else order.get(p, []) + [i for i in ids if i not in s]
            elif c.type == 1003:
                sel[p] = set()
                order[p] = []
            elif c.type == 1004:
                sel[p] = s - set(ids)
                order[p] = [i for i in order.get(p, []) if i not in set(ids)]
            continue
        if c.type in CREATE_TEAM:
            # the group is exactly the units the message names, and each leaves any other group it was in
            # (Player::processCreateTeamGameMessage). Until 28 Oct this copied the tracked selection, which can be
            # empty when the client never sent it: a factory on hotkey 2 then trained units with "no units"
            ids = {v for t, v in c.args if t == ARG_OBJ} or set(s)
            for k in [k for k in teams if k[0] == p]:
                teams[k] = teams[k] - ids
                team_order[k] = [i for i in team_order.get(k, []) if i not in ids]
            teams[(p, c.type - 1006)] = ids
            named = [v for t, v in c.args if t == ARG_OBJ]
            team_order[(p, c.type - 1006)] = named or [i for i in order.get(p, []) if i in ids]
            continue
        if c.type in SELECT_TEAM:
            sel[p] = set(teams.get((p, c.type - 1016), set()))
            order[p] = [i for i in team_order.get((p, c.type - 1016), []) if i in sel[p]]
            continue
        if c.type in ADD_TEAM:
            sel[p] = s | teams.get((p, c.type - 1026), set())
            order[p] = order.get(p, []) + [i for i in team_order.get((p, c.type - 1026), []) if i not in s]
            continue
        if c.type in NON_ACTIONS or c.type in NOT_DECISIONS:
            continue
        if c.type not in TYPE:
            DROPPED[("communication: " if c.name in COMMUNICATION else "") + c.name] += 1
            continue
        d = {"frame": c.frame, "player": p, "type": TYPE[c.type], "units": sorted(sel[p]), "args": c.args, "raw": c.type,
             "sel_order": [i for i in order.get(p, []) if i in sel[p]] + sorted(sel[p] - set(order.get(p, []))),
             "start_selection": p not in chose, "occ": occ}
        ints = [v for t, v in c.args if t == ARG_INT]
        if d["type"] == "queue_unit" and len(ints) >= 2:
            for o in sel[p]:
                queued[(o, ints[1])] = ints[0]
            # also by player (29 Oct): a train order from the start selection (nothing chosen yet, the CC) names no
            # producer here, and its cancel came out tmpl -1 (3 of the 44 proof failures: a dozer that was cancelled)
            queued[(("player", p), ints[1])] = ints[0]
        elif d["type"] == "cancel_unit" and ints:
            d["cancel_template"] = next((queued[(o, ints[0])] for o in sorted(sel[p]) if (o, ints[0]) in queued),
                                        queued.get((("player", p), ints[0]), -1))
        out.append(d)
    return out


NO_TARGET = {"power", "power_at_location", "power_override_destination", "weapon_at_location", "cancel_unit",
             "buy_science", "switch_weapon", "weapon", "cancel_upgrade", "combat_drop_location", "overcharge",
             "internet_hack", "create_formation", "mine_clearing"}
POWER_ID = {"power", "power_at_object", "power_at_location"}
SLOT_FIRST = {"switch_weapon", "weapon_at_location", "weapon_at_object", "weapon"}
GUARD_MODE = {"guard_position", "guard_object"}     # the message's one int: normal, no pursuit, flying units only


def drop_queue_cancel(decs: list[dict]) -> int:
    """(3 Nov, the outcome rule: an order the engine shows changed nothing is not a label.) A queued unit or upgrade
    that is cancelled gives the full price back (ProductionUpdate::cancelUnitCreate / cancelUpgrade deposit
    calcCostToBuild, whatever the progress), so the pair changed nothing but time: both rows go, the time they took is
    carried by the delay of the row before (it now runs to the next order that stays). A cancel with no queue before it
    stays (it cancelled something this game's orders do not show). Returns how many pairs were dropped."""
    open_q, drop = {}, set()
    for i, d in enumerate(decs):
        p = d["player"]
        ints = [v for t, v in d["args"] if t == ARG_INT]
        if d["type"] == "queue_unit" and len(ints) >= 2:
            open_q.setdefault((p, "u", ints[1]), []).append(i)
        elif d["type"] == "cancel_unit" and ints and open_q.get((p, "u", ints[0])):
            j = open_q[(p, "u", ints[0])].pop()
            if d.get("cancel_template", -1) in (-1, next(v for t, v in decs[j]["args"] if t == ARG_INT)):
                drop |= {i, j}
        elif d["type"] == "queue_upgrade" and ints:
            open_q.setdefault((p, "g", ints[0]), []).append(i)
        elif d["type"] == "cancel_upgrade" and ints and open_q.get((p, "g", ints[0])):
            drop |= {i, open_q[(p, "g", ints[0])].pop()}
    decs[:] = [d for i, d in enumerate(decs) if i not in drop]
    return len(drop) // 2


def clamp_point(v):
    """(4 Nov) A click is a fraction of the playable extent (0..1; the engine's TerrainLogic::getExtent starts at the playable
    corner, the map border lies outside it). Players do click into the border (up to ~400 world units past the edge on every
    map, 0.6 of a 500-unit-high map), and the game sends the units to the nearest playable point, so the label is that point."""
    return min(max(v, 0.0), 1.0)


def label(d: dict, row_of: dict, w: float, hh: float, vocab: dict, powers=None, ent=None) -> dict:
    """One order as the model learns it: unit rows, target row, map point (0..1), template or upgrade, rotation, and
    the "power" argument (which special power, which science, or which weapon slot). Extraction and gate 2 both
    label here, so the gate tests exactly the labels the model trains on."""
    t = d["type"]
    units = [row_of[u] for u in d["units"] if u in row_of][:S.MAX_UNITS]
    if not d["units"] and d.get("start_selection") and ent is not None:
        # nothing chosen yet: the engine's start selection, the player's Command Center
        names = vocab["template_names"]
        units = [k for k, r in enumerate(ent) if int(r[E("relation")]) == 0 and 0 <= int(r[E("template")]) < len(names)
                 and names[int(r[E("template")])].endswith("CommandCenter")][:1]
    objs = [v for tt, v in d["args"] if tt == ARG_OBJ]
    ints = [v for tt, v in d["args"] if tt == ARG_INT]
    if t == "enter" and len(objs) > 1:
        objs = objs[1:]                      # the engine reads the container from the second argument
    if t in NO_TARGET:
        target = -1
    elif t == "power_at_object":
        target = row_of.get(objs[0], -1) if objs else -1      # (the last object is the power's source)
    else:
        target = next((row_of[v] for v in objs if v in row_of), -1)
    x, y, tmpl, angle, power = -1.0, -1.0, -1, 0.0, -1
    for tt, v in d["args"]:
        if tt == ARG_LOC and x < 0:
            x, y = clamp_point(v[0] / w), clamp_point(v[1] / hh)
        elif tt == ARG_REAL:
            angle = v
    if t in ("queue_unit", "construct") and ints:
        tmpl = vocab["templates"].get(ints[0], -1)
    elif t in ("queue_upgrade", "cancel_upgrade") and ints:
        tmpl = vocab["upgrades"].get(ints[0], -1)        # upgrades index their own vocabulary
    elif t == "cancel_unit":
        tmpl = vocab["templates"].get(d.get("cancel_template", -1), -1)
    if t in POWER_ID and ints:
        power = vocab["powers"].get(ints[0], -1)
        if len(ints) > 1:       # which of the power's buttons: the option's user-data bits (OPTION_ONE..THREE)
            power = vocab.get("power_choices", {}).get((ints[0], ints[1] & 0xE000), power)
    elif t == "buy_science" and ints:
        power = vocab["sciences"].get(ints[0], -1)
    elif t in SLOT_FIRST and ints:
        power = ints[0]
    elif t in GUARD_MODE and ints:
        power = ints[-1]
    if t in POWER_ID and objs and objs[-1] in row_of:
        units = [row_of[objs[-1]]]           # the source the shortcut bar named, rather than the selection
    if t == "cancel_construct":
        target, units = (units[0] if units else -1), []     # the unfinished building is the target
    if t == "rally_point":
        # the building is inside the message (gate 2, 28 Oct: from the selection, 24% of rally points had no building)
        units, target = ([row_of[objs[0]]] if objs and objs[0] in row_of else []), -1
    if t == "buy_science":
        units = []                           # a purchase is the player's, not any unit's
    if t == "queue_upgrade" and objs and objs[0] in row_of:
        # the building that researches it is inside the message (gate 2: the selection held several, 338 differed)
        units = [row_of[objs[0]]]
    # (30 Oct) no object in the message: an upgrade bought for the selected units (Scout Drone for 3 Humvees: 8.6% of
    # upgrade purchases). The game applies it to the whole selection (AIGroup::queueUpgrade), so the label keeps the
    # selection (units as computed above); it was emptied before, and the bot could never buy drones for a group
    return {"units": units, "target": target, "x": x, "y": y, "tmpl": tmpl, "angle": angle, "power": power}


def run_extract(rep_name: str, wanted: list, until_s: float, work: str) -> tuple:
    """One simulation for both players: (frame, slot) pairs -> {slot: raw observations}, the run's vocabularies and the
    simulation's own outcome (exit code, game time reached)."""
    fpath = os.path.join(work, "frames.txt")
    with open(fpath, "w") as f:
        f.write("\n".join(f"{fr} {sl}" for fr, sl in sorted(set(wanted))))
    out = os.path.join(work, "obs.bin")
    exe = os.environ.get("WARROOM_EXTRACT_EXE", "WarRoomTrainer.exe")      # (3 Nov) e1w or later writes the button state
    cmd = [os.path.join(ladder.TRAINER, exe), "-headless", "-nologo", "-wrstopat", str(until_s),
           "-wrextract", wpath(out), "-wrextractslot", "99", "-wrextractframes", wpath(fpath), "-replay", f"warroom\\{rep_name}"]
    if WINE:
        cmd = ["nice", "-n", "19", "wine", exe] + cmd[1:]
    # (30 Oct) the game also writes the group each order was applied to (game_groups): the labels' units
    env = {**os.environ, "WARROOM_GROUP_LOG": wpath(os.path.join(work, "groups.txt")), "WARROOM_BUTTON_STATE": "1"}
    # (2 Nov) output unused; a captured pipe never reaches EOF under Wine (its services inherit it), so DEVNULL
    # (3 Nov) the headless simulation breaks at the first CRC mismatch and the process then exits 1
    # (ReplaySimulation.cpp: numErrors -> return 1); stdout goes to a FILE (not a pipe: see above), whose last
    # "Game Time: mm:ss/mm:ss" line says how far it got of the replay's length. Both go into the game's verdict.
    with open(os.path.join(work, "stdout.txt"), "wb") as so:
        proc = subprocess.run(cmd, cwd=ladder.TRAINER, stdout=so, stderr=subprocess.DEVNULL, timeout=1800, env=env,
                              **({} if WINE else {"creationflags": subprocess.BELOW_NORMAL_PRIORITY_CLASS}))
    sim = {"returncode": proc.returncode, "game_time": None}
    for line in open(os.path.join(work, "stdout.txt"), encoding="utf-8", errors="replace"):
        m = re.search(r"Game Time: (\d+):(\d+)/(\d+):(\d+)", line)
        if m:
            a, b, c, d = map(int, m.groups())
            sim["game_time"] = [a * 60 + b, c * 60 + d]       # [seconds reached, seconds in the replay]
        if "Cannot open replay" in line:
            sim["cannot_open"] = True
    data = {}
    for slot in range(8):
        p = f"{out}.{slot}"
        data[slot] = open(p, "rb").read() if os.path.isfile(p) else b""
    vocab = vocabulary(out) if os.path.isfile(out + ".powers.json") else None
    return data, vocab, sim


def game_groups(path: str) -> dict:
    """The re-simulation's own record of each order (WarRoomBridge.cpp noteMessageGroup): (frame, player, message type)
    -> the groups it applied those messages to, in message order, members in the group's order."""
    out = {}
    if os.path.isfile(path):
        for line in open(path, encoding="utf-8", errors="replace"):
            p = line.split()
            if len(p) >= 3:
                out.setdefault((int(p[0]), int(p[1]), int(p[2])), []).append(
                    [int(x) for x in p[3].split(",") if x] if len(p) > 3 else [])
    return out


def use_game_groups(decs: list[dict], groups: dict) -> Counter:
    """(30 Oct) An order's units are the group the game applied it to, not the selection re-derived from the replay's
    selection messages: the label check (bot/label_check.py, 20 games) found the re-derived one wrong where the game's
    own rules decide: a building sold a moment ago leaves the selection (two more "sell" clicks did nothing), a unit
    added twice keeps its last place, a building can't be added to a selection, units in a group that just entered a
    transport. `applied` says whether the game applied the order to anyone (0: it did nothing)."""
    n = Counter()
    for d in decs:
        g = groups.get((d["frame"], d["player"], d["raw"]))
        if g is None or d["occ"] >= len(g):
            d["applied"] = -1
            n["no record"] += d["raw"] != 0
            continue
        ids = g[d["occ"]]
        n["changed"] += sorted(ids) != sorted(d["units"])
        d["units"], d["sel_order"], d["start_selection"], d["applied"] = sorted(ids), ids, False, int(bool(ids))
        n["applied to nobody"] += not ids
    return n


PLACE_WITHIN_S = 45          # a building shows up in the player's view after its dozer has walked there
PLACE_MAX_DIST = 0.03        # map fraction: the engine moves a site a little (BuildAssistant), not across the map


def placed(frames: list, by_frame: dict, k: int, tmpl: int, x: float, y: float, taken: set):
    """The building an own construct order became: the first later observation holding an own structure of that template
    that was not there at the order, nearest the clicked point. -> (x, y, sin, cos, id) as the engine placed it, or None."""
    f0 = frames[k]
    ch0 = by_frame[f0]
    n0 = struct.unpack_from("<IIIIIIiIffIIIIII", ch0, 0)[7]
    ids0 = set(np.frombuffer(ch0, np.uint32, S.MAX_ENTITIES, OFF["ids"])[:n0].tolist())
    for f in frames[k + 1:]:
        if f - f0 > PLACE_WITHIN_S * 60:
            break
        ch = by_frame[f]
        n = struct.unpack_from("<IIIIIIiIffIIIIII", ch, 0)[7]
        ids = np.frombuffer(ch, np.uint32, S.MAX_ENTITIES, OFF["ids"])[:n]
        ent = np.frombuffer(ch, np.float32, S.MAX_ENTITIES * S.ENTITY_FLOATS, OFF["entities"]).reshape(S.MAX_ENTITIES, S.ENTITY_FLOATS)[:n]
        best = None
        for r in range(n):
            i = int(ids[r])
            if (not i or i in ids0 or i in taken or int(ent[r, E("relation")]) != 0 or ent[r, E("structure")] < 1
                    or int(ent[r, E("template")]) != tmpl):
                continue
            dist = float(np.hypot(ent[r, E("x")] - x, ent[r, E("y")] - y))
            if dist <= PLACE_MAX_DIST and (best is None or dist < best[0]):
                best = (dist, r, i)
        if best:
            _, r, i = best
            return float(ent[r, E("x")]), float(ent[r, E("y")]), float(ent[r, E("sin")]), float(ent[r, E("cos")]), i
    return None


def examples(chunks: list[bytes], decs: list[dict], vocab: dict, cut: int | None = None, btn: dict | None = None) -> dict | None:
    """Pair a player's observations (one per order frame) with their orders."""
    if not chunks:
        return None
    by_frame = {}
    player = None
    for ch in chunks:
        h = struct.unpack_from("<IIIIIIiIffIIIIII", ch, 0)
        by_frame[h[4]] = ch
        player = h[6]
    everyone = [d for d in decs if d["player"] == player]          # all their orders: when the next one came
    mine = [d for d in everyone if d["frame"] in by_frame and (cut is None or d["frame"] <= cut)]
    if not mine:
        return None
    rows = {"frame": [], "type": [], "units": [], "target": [], "x": [], "y": [], "tmpl": [], "angle": [], "power": [],
            "delay": [], "ent": [], "ent_n": [], "ids": [], "planes": [], "scalars": [], "order_mask": [], "unit_mask": [],
            "buildable": [], "buildable_by": [], "n_buildable": [], "powers": [], "sciences": [], "sel": [], "sel_n": [],
            "ent_tmpl": [], "own_sciences": [], "enemy_sciences": [], "upgrades": [], "enemy_powers": [], "queue": [],
            "events": [], "applied": [], "nomoney": [], "placed": [], **{k: [] for k in buttons.FIELDS}}
    frames = sorted(by_frame)
    taken = set()
    after = {id(d): (everyone[i + 1]["frame"] if i + 1 < len(everyone) else d["frame"] + 600) for i, d in enumerate(everyone)}
    for k, d in enumerate(mine):
        ch = by_frame[d["frame"]]
        h = struct.unpack_from("<IIIIIIiIffIIIIII", ch, 0)
        n, w, hh = h[7], h[8], h[9]
        ids = np.frombuffer(ch, np.uint32, S.MAX_ENTITIES, OFF["ids"])[:n]
        row_of = {int(v): i for i, v in enumerate(ids) if v}
        powers = np.frombuffer(ch, np.float32, S.MAX_POWERS, OFF["powers"])
        ent32 = np.frombuffer(ch, np.float32, S.MAX_ENTITIES * S.ENTITY_FLOATS, OFF["entities"]).reshape(S.MAX_ENTITIES, S.ENTITY_FLOATS)[:n]
        lab = label(d, row_of, w, hh, vocab, powers, ent32)
        dtype = d["type"]
        items = (btn.get(d["frame"]) or {}).get("items") if btn else None
        # (3 Nov) a purchase the engine shows as unaffordable at that moment changed nothing: it is a wait. The
        # button state is the engine's own (CanMakeType / canAffordBuild), not an interpretation of the replay
        nomoney = 0
        if items is not None and dtype in ("queue_unit", "construct", "queue_upgrade") and lab["tmpl"] >= 0:
            if buttons.state_of(items, "upgrade" if dtype == "queue_upgrade" else "thing", lab["tmpl"]) == "no_money":
                nomoney, dtype = 1, "noop"
                lab = {"units": [], "target": -1, "x": -1.0, "y": -1.0, "tmpl": -1, "angle": 0.0, "power": -1}
        # (3 Nov, the outcome rule) a building is labelled where the engine put it and how it faces
        pl = 0
        if dtype == "construct" and lab["tmpl"] >= 0 and lab["x"] >= 0:
            hit = placed(frames, by_frame, frames.index(d["frame"]), lab["tmpl"], lab["x"], lab["y"], taken)
            if hit:
                lab = {**lab, "x": hit[0], "y": hit[1], "angle": float(np.arctan2(hit[2], hit[3]))}
                taken.add(hit[4])
                pl = 1
        nxt = after[id(d)]          # (also past a drift cut: the replay still says when the next order came)
        rows["frame"].append(d["frame"])
        rows["type"].append(ORDER[dtype])
        rows["nomoney"].append(nomoney)
        rows["placed"].append(pl)
        for k_, v_ in buttons.encode(items).items():
            rows[k_].append(v_)
        rows["units"].append((lab["units"] + [-1] * S.MAX_UNITS)[:S.MAX_UNITS])
        # the whole selection, past the 32 the label holds (players select up to 384 units at once): so a later
        # label for big selections needs no new re-simulation
        sel = [row_of[u] for u in d["units"] if u in row_of]
        rows["sel"].append(np.asarray(sel, np.int16))
        rows["sel_n"].append(len(sel))
        for key in ("target", "x", "y", "tmpl", "angle", "power"):
            rows[key].append(lab[key])
        rows["delay"].append(min(600, max(0, nxt - d["frame"])))
        rows["applied"].append(d.get("applied", -1))       # the game applied it to: 1 someone, 0 nobody, -1 no record
        ent = np.frombuffer(ch, np.float32, S.MAX_ENTITIES * S.ENTITY_FLOATS, OFF["entities"]).reshape(S.MAX_ENTITIES, S.ENTITY_FLOATS)[:n]
        rows["ent"].append(ent.astype(np.float16))           # every field is small (cooldown capped at 60 s)
        # but the template index isn't: 2,117 templates, and float16 holds whole numbers exactly only to 2,048 (29 Oct)
        rows["ent_tmpl"].append(ent[:, S.ENTITY.index("template")].astype(np.int16))
        rows["ent_n"].append(n)
        rows["ids"].append(ids)
        rows["planes"].append(np.frombuffer(ch, np.uint8, S.PLANES * S.GRID * S.GRID, OFF["planes"]).reshape(S.PLANES, S.GRID, S.GRID))
        rows["scalars"].append(np.frombuffer(ch, np.float32, S.SCALARS, OFF["scalars"]))
        rows["order_mask"].append(np.frombuffer(ch, np.uint8, len(S.ORDERS), OFF["order_mask"]))
        rows["unit_mask"].append(np.frombuffer(ch, np.uint8, S.MAX_ENTITIES, OFF["unit_mask"])[:n])
        nb = h[10]
        rows["buildable"].append(np.pad(np.frombuffer(ch, np.int32, S.MAX_BUILDABLE, OFF["buildable"])[:nb], (0, S.MAX_BUILDABLE - nb), constant_values=-1))
        rows["buildable_by"].append(np.pad(np.frombuffer(ch, np.int32, S.MAX_BUILDABLE, OFF["buildable_by"])[:nb], (0, S.MAX_BUILDABLE - nb), constant_values=-1))
        rows["n_buildable"].append(nb)
        rows["powers"].append(powers.astype(np.float16))
        rows["sciences"].append(np.frombuffer(ch, np.uint8, S.MAX_SCIENCES, OFF["sciences"]))
        # v3: what else the player's screen shows
        rows["own_sciences"].append(np.frombuffer(ch, np.uint8, S.MAX_SCIENCES, OFF["own_sciences"]))
        rows["enemy_sciences"].append(np.frombuffer(ch, np.uint8, S.MAX_SCIENCES, OFF["enemy_sciences"]))
        rows["upgrades"].append(np.frombuffer(ch, np.uint8, S.MAX_UPGRADES, OFF["upgrades"]))
        rows["enemy_powers"].append(np.frombuffer(ch, np.float32, S.MAX_POWERS, OFF["enemy_powers"]).astype(np.float16))
        rows["queue"].append(np.frombuffer(ch, np.float32, S.MAX_QUEUE * S.QUEUE_FIELDS, OFF["queue"]).reshape(S.MAX_QUEUE, S.QUEUE_FIELDS))
        # v4: what the player was told lately (announcer lines, radar blips)
        rows["events"].append(np.frombuffer(ch, np.float32, S.MAX_EVENTS * S.EVENT_FIELDS, OFF["events"]).reshape(S.MAX_EVENTS, S.EVENT_FIELDS).astype(np.float16))
    out = {k: np.asarray(v) for k, v in rows.items() if k not in ("ent", "ids", "unit_mask", "sel", "ent_tmpl")}
    out["ent_tmpl"] = np.concatenate(rows["ent_tmpl"])
    out["sel"] = np.concatenate(rows["sel"]) if rows["sel"] else np.zeros(0, np.int16)
    out["ent"] = np.concatenate(rows["ent"])
    out["ids"] = np.concatenate(rows["ids"])
    out["unit_mask"] = np.concatenate(rows["unit_mask"])
    out["player"] = np.int32(player)
    return out


SLOT_PLAYER = 2              # the engine numbers a game's players from 2, in the order of their occupied slots,
                             # observers included (checked per game against the observation's header)
DRIFT_MARGIN = 600           # frames kept clear before a re-simulation stopped (see DRIFT in main's report)


def retaliation_of(rep, slot: int) -> bool:
    """The player's Options > Retaliation at the start of the game: their client sends ENABLE_RETALIATION_MODE (1097)
    at about frame 73 when it is on; a player who never sends it plays with it off (the game's starting value).
    A replay take-over gives the bot the same setting (WARROOM_BOT_RETALIATION)."""
    occupied = [x.index for x in rep.slots if x.kind not in ("closed", "open")]
    player = SLOT_PLAYER + occupied.index(slot)
    first = next((c for c in rep.commands if c.type == 1097 and c.player == player), None)
    return bool(first and [v for t, v in first.args if t == ARG_BOOL][-1:] == [True])


def _replay(gid: str):
    """The game's replay: PRO_REPLAYS first, else wherever bot.dataset finds it (stage 1 and 3 replays live in other folders)."""
    f = os.path.join(PRO_REPLAYS, gid + ".rep.gz")
    if os.path.isfile(f):
        return f
    from bot import dataset
    return dataset.replay_path(gid)


def one_game(gid: str, game: dict, until_s: float, out: str) -> str:
    if os.path.isfile(os.path.join(out, f"{gid}.done")):
        return f"{gid}: already done"
    work = os.path.join(out, "work", gid)
    os.makedirs(work, exist_ok=True)
    name = f"x_{gid}.rep"
    dst = os.path.join(ladder.TRAINER, "UserData", "Replays", "warroom", name)
    try:
        src = _replay(gid)
        with (gzip.open if src.endswith(".gz") else open)(src, "rb") as fi, open(dst, "wb") as fo:
            shutil.copyfileobj(fi, fo)
        rep = read_replay(dst)
        decs = [d for d in decisions(rep) if d["frame"] <= until_s * 60]
        n_qc = drop_queue_cancel(decs)
        # (30 Oct) the first look: the bot sees the game first at FIRST_LOOK and, like the player, may wait. A "wait" row
        # there (order type noop, delay = until the player's first order) lets the model learn when to start; without
        # it the bot had to act at once and ran a whole timeline early (overfit test: frame 30 against the pro's 61)
        firsts = {}
        for d in decs:
            firsts.setdefault(d["player"], d["frame"])
        for p_, f1 in firsts.items():
            if f1 > FIRST_LOOK:
                decs.append({"frame": FIRST_LOOK, "player": p_, "type": "noop", "units": [], "args": [], "raw": 0,
                             "start_selection": False, "occ": 0, "sel_order": []})
        decs.sort(key=lambda d: (d["frame"], d["type"] != "noop"))
        if not decs:
            return f"{gid}: no decisions"
        slots = sorted({p["slot"] for p in game.get("players", []) if p.get("slot") is not None})
        # every occupied slot has an engine player, observers too (slot 0 can be an observer)
        occupied = [x.index for x in rep.slots if x.kind not in ("closed", "open")]
        player_of = {s: SLOT_PLAYER + i for i, s in enumerate(occupied)}
        slot_of = {p: s for s, p in player_of.items()}
        wanted = [(d["frame"], slot_of[d["player"]]) for d in decs if d["player"] in slot_of]
        data, vocab, sim = run_extract(name, wanted, until_s, work)
        if vocab is None:
            return f"{gid}: the trainer wrote no vocabularies (old build?)"
        grouped = use_game_groups(decs, game_groups(os.path.join(work, "groups.txt")))
        if not os.path.isfile(os.path.join(work, "groups.txt")):
            return f"{gid}: the trainer wrote no order groups (old build?)"
        saved = []
        slot_verdicts = {}
        for slot in slots:
            raw = data[slot]
            chunks = [raw[i * CHUNK:(i + 1) * CHUNK] for i in range(len(raw) // CHUNK)]
            mine_all = [d for d in decs if d["player"] == player_of[slot]]
            if not chunks:
                saved.append(f"slot {slot}: no observations ({len(mine_all)} decisions)")
                continue
            last = struct.unpack_from("<I", chunks[-1], 16)[0]
            cut = None
            # (3 Nov) per-seat CRC verdict: the last observation against the last decision (a gap over 120 frames = the
            # re-simulation stopped early); the engine's own mismatch is the exit code, in `sim` below
            slot_verdicts[str(slot)] = {"n_obs": len(chunks), "last_obs_frame": int(last),
                                        "last_decision_frame": int(mine_all[-1]["frame"]) if mine_all else None,
                                        "n_decisions": len(mine_all),
                                        "ok": bool(mine_all) and last >= mine_all[-1]["frame"] - 120}
            if mine_all and last < mine_all[-1]["frame"] - 120:
                # the re-simulation stopped early (it no longer matched the real game): keep the decisions well
                # before that point, where it still did
                cut = last - DRIFT_MARGIN
                chunks = [c for c in chunks if struct.unpack_from("<I", c, 16)[0] <= cut]
                mine_all = [d for d in mine_all if d["frame"] <= cut]
                if not chunks or not mine_all:
                    saved.append(f"slot {slot}: drifted at frame {last}, nothing before it")
                    continue
            btn = buttons.load(os.path.join(work, f"obs.bin.{slot}.buttons.jsonl"))
            if not btn:
                saved.append(f"slot {slot}: no button state (exe {os.environ.get('WARROOM_EXTRACT_EXE', 'WarRoomTrainer.exe')} "
                             "is older than e1w)")
                continue
            ex = examples(chunks, decs, vocab, cut, btn)
            if ex is None:
                saved.append(f"slot {slot}: no observations matched")
                continue
            if int(ex["player"]) != player_of[slot] or len(ex["type"]) != len(mine_all):
                saved.append(f"slot {slot}: COVERAGE player {int(ex['player'])} has {len(ex['type'])} of {len(mine_all)} decisions")
                continue
            side = next((p for p in game.get("players", []) if p.get("slot") == slot), {})
            ex["won"] = np.int8(1 if side.get("won") else 0)
            ex["top"] = np.int8(1 if side.get("top") else 0)
            ex["side"] = np.array(side.get("side") or "")
            ex["drift_cut"] = np.int32(cut if cut is not None else -1)
            path = os.path.join(out, f"{gid}_{slot}.npz")
            np.savez_compressed(path + ".tmp.npz", **ex)
            os.replace(path + ".tmp.npz", path)
            # the engine's own sidecar, kept whole (e1x adds "missing_tmpl": the internal names of the unsatisfied
            # prerequisites, which the fixed btn_* arrays do not carry): <gid>_<slot>.buttons.jsonl.gz
            with open(os.path.join(work, f"obs.bin.{slot}.buttons.jsonl"), "rb") as fi,                     gzip.open(path[:-4] + ".buttons.jsonl.gz.tmp", "wb") as fo:
                shutil.copyfileobj(fi, fo)
            os.replace(path[:-4] + ".buttons.jsonl.gz.tmp", path[:-4] + ".buttons.jsonl.gz")
            saved.append(f"slot {slot}: {len(ex['type'])} decisions" + (f" (drifted at frame {last}, kept to {cut})" if cut is not None else ""))
        from bot import dataset
        verdict = {"gid": gid, "until_s": until_s, "sim": sim, "slots": slot_verdicts, "queue_cancel_pairs_dropped": n_qc,
                   **dataset.provenance()}
        verdict["crc_verified"] = dataset.verdict_ok(verdict)
        dataset.atomic_json(os.path.join(out, f"{gid}.verdict.json"), verdict)
        msg = f"{gid}: " + ("; ".join(saved) or "nothing") + ("" if verdict["crc_verified"] else " | NOT CRC-VERIFIED") + f" | units from the game's groups: {dict(grouped)}"
        with open(os.path.join(out, f"{gid}.done"), "w") as f:       # (a rerun, or another machine, skips it)
            f.write(msg + "\n")
        return msg
    except Exception as e:
        return f"{gid}: {type(e).__name__}: {e}"[:300]
    finally:
        if os.path.isfile(dst):
            os.remove(dst)
        shutil.rmtree(work, ignore_errors=True)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m bot.extract")
    ap.add_argument("--map", default="[RANK] Vendetta ZH v1")
    ap.add_argument("--until", type=float, default=270, help="seconds of each game")
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--all-maps", action="store_true", help="every compatible game whose map the trainer has")
    ap.add_argument("--per-map", type=int, default=0, help="with --all-maps: at most this many games per map")
    ap.add_argument("--out", default="")
    ap.add_argument("--reverse", action="store_true", help="last games first (a second machine works from the other end)")
    ap.add_argument("--any-version", action="store_true", help="(30 Oct) also other game versions (test which re-simulate "
                                                                 "exactly: the drift report says)")
    ap.add_argument("--games", default="", help="a file of game ids, one a line: only these (29 Oct: hosta takes the games it "
                                                "re-simulates exactly, the PC the ones that drift there)")
    args = ap.parse_args(argv)
    with open(INDEX, encoding="utf-8") as f:
        games = json.load(f)["games"]
    # map folders by name in any letter case (30 Oct: "[nomoney] 1v1 survival" on disk vs "[NoMoney] 1v1 Survival" in the
    # index skipped 313 games; the game itself opens maps case-insensitively, under Wine too)
    have = {m.lower() for m in os.listdir(os.path.join(ladder.TRAINER, "UserData", "Maps"))}
    pick = {gid: g for gid, g in games.items() if (g.get("version") in COMPATIBLE or args.any_version)
            and ((g.get("map") or "").lower() in have if args.all_maps else g.get("map") == args.map)
            and _replay(gid) is not None}
    gids = sorted(pick)
    if args.games:
        with open(args.games) as f:
            only = {ln.strip() for ln in f if ln.strip()}
        gids = [g for g in gids if g in only]
    if args.per_map:
        per, keep = Counter(), []
        for gid in gids:
            if per[pick[gid]["map"]] < args.per_map:
                per[pick[gid]["map"]] += 1
                keep.append(gid)
        gids = keep
    gids = gids[: args.limit or None]
    if args.reverse:
        gids = gids[::-1]
    name = "all_maps" if args.all_maps else args.map.replace("[RANK] ", "").replace(" ", "_")
    out = args.out or os.path.join(OUT, name + f"_{int(args.until)}s")
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    print(f"{len(gids)} games on {len({pick[g]['map'] for g in gids})} maps -> {out}", flush=True)
    with ThreadPoolExecutor(max_workers=args.parallel) as ex:
        for msg in ex.map(lambda g: one_game(g, pick[g], args.until, out), gids):
            print(msg, flush=True)
    print(f"done in {time.time() - t0:.0f} s", flush=True)
    print("order types skipped (not in the model vocabulary):", dict(DROPPED.most_common()), flush=True)


if __name__ == "__main__":
    sys.exit(main())
