"""Gates 1 and 2, run inside the engine on real replays (standing rule, 28 Oct).

Gate 1, reachability: every object a top player's command named (the units it moved, its target) must be in the
bot's observation on that frame. The engine reports each one: alive, owner, visible, inside something, in the view.

Gate 2, action round trip: each top-player command is encoded exactly as the bot would give it, from the labels the
model trains on (imitate.make_order: unit pointer, map cell and sub-cell, rotation bin, template, power argument),
the real order dispatcher runs it in dry run, and the game messages it would send are compared field by field with
the message the player really sent.

    python -m bot.gate_engine --games 100 [--data <extraction folder>]

Pass: >= 98% of each preserved field (standing rule).

What "the same" means, per field:
  units   the units the order acts on: the selection, or a power's named source, or a rally point's building, or (a
          player's first orders, before they select anything) the Command Center the engine selects for them. The
          player's set counts only units still alive and in their view: a dead unit in a selection can't act.
  target  the object the message names.
  arg     what the order picks: the power (and its button options), the science, the weapon slot, the production
          entry it cancels, the upgrade it cancels.
  point   distance between the two map points, in map units.
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import ladder, obs_spec as S  # noqa: E402
from bot.extract import POWER_ID, PRO_REPLAYS, WINE, decisions, wpath  # noqa: E402
from bot.imitate import ANGLE_BINS, angle_bin, angle_residual, click, click_offset, keep_rows, make_order, unit_mask_of, unit_sequence, units_of  # noqa: E402
from warroom.replay import ARG_LOC, ARG_OBJ, ARG_INT, ARG_REAL, read_replay  # noqa: E402

DATA = r"C:\WarRoomBot\data\all_maps_v2"
OUT = r"C:\WarRoomBot\eval\gates"
EXE = os.path.join(ladder.TRAINER, "WarRoomTrainer.exe")
OT = {n: i for i, n in enumerate(S.ORDERS)}
# a click's worst case on the click grid: half an 8x8 sub-cell of a 64x64 cell, on the widest measured map (3000
# units: 2.9 per axis), as a distance. A building moved to the nearest legal spot is beyond it and fails.
CLICK_TOLERANCE = 3000 / 512 / 2 * math.sqrt(2) + 0.05
STATE_EVERY = 15             # interface proof: frames between recorded positions (as warroom.trainer.replay_state)
ARG_TYPES = POWER_ID | {"buy_science", "switch_weapon", "weapon", "weapon_at_location", "weapon_at_object", "cancel_unit",
                        "cancel_upgrade",
                        "guard_position", "guard_object"}   # (v7, 4 Nov) the guard's mode: make_order now sends the label's


def encode_line(frame: int, order) -> str:
    units = (list(order.units) + [-1] * S.MAX_UNITS)[:S.MAX_UNITS]
    return (f"O {frame} {OT[order.type]} {min(len(order.units), S.MAX_UNITS)} " + " ".join(map(str, units)) +
            f" {S.TARGET[order.target_kind]} {order.target_row} {order.x:.6f} {order.y:.6f} {order.tmpl} {order.angle:.9g} {order.power}")


def one_game(npz: str, work: str, proof: str = "") -> dict:
    """proof "" : gates 1-2 (dry run). proof "all" / "kept": the interface proof (30 Oct): the player's recorded commands are
    taken out and the orders built from the labels are really sent (all rows, or only the rows training keeps); the
    replay's own CRC check reports the first frame where the game stops matching the real one."""
    import torch
    gid, slot = os.path.basename(npz)[:-4].split("_")
    d = np.load(npz)
    player = int(d["player"])
    frames = d["frame"].astype(int)
    name = f"gate_{gid}_{slot}.rep"
    dst = os.path.join(ladder.TRAINER, "UserData", "Replays", "warroom", name)
    with gzip.open(os.path.join(PRO_REPLAYS, gid + ".rep.gz"), "rb") as fi, open(dst, "wb") as fo:
        shutil.copyfileobj(fi, fo)
    try:
        # (30 Oct) the first-look "wait" row (extract.FIRST_LOOK) has no command in the replay: matched rows skip it
        real = np.nonzero(d["type"].astype(np.int64) != OT["noop"])[0]
        fset = set(frames[real].tolist())
        decs = [x for x in decisions(read_replay(dst)) if x["player"] == player and x["frame"] in fset]
        if len(decs) != len(real):
            return {"game": gid, "slot": slot, "skipped": f"decisions {len(decs)} vs rows {len(real)}"}
        off = np.concatenate([[0], np.cumsum(d["ent_n"])])
        _, _, no_effect = keep_rows(d, d["type"].astype(np.int64), reasons=True)
        umask = unit_mask_of(d)
        units_all = units_of(d)
        train_rows = keep_rows(d, d["type"].astype(np.int64))[0]
        if proof.startswith("kept"):
            from bot import imitate as _I
            if _I.COLLAPSE_REPEATS:                 # the same rows training uses (re-clicks kept since 30 Oct)
                train_rows &= ~_I.repeat_rows(d, d["type"].astype(np.int64), train_rows)
        lines, live, label_ids = [], [], []
        # (30 Oct) the selection order from the game itself when the reference run logged it (WARROOM_PROOF_GROUPS, the
        # group each order was applied to: interface_proof's ref run). The order re-derived from the replay misses the
        # game's own rules: a unit added twice keeps its last place (Squad keeps duplicates, AIGroup::add re-enters it)
        groups, seen = None, Counter()
        if proof and os.environ.get("WARROOM_PROOF_GROUPS"):
            from bot.label_check import read_groups
            groups = read_groups(os.environ["WARROOM_PROOF_GROUPS"], int(d["player"]))
        for i, x in zip(real, decs):
            ids = d["ids"][off[i]:off[i + 1]]
            um = torch.from_numpy(umask[off[i]:off[i + 1]])[None]
            seq = unit_sequence(torch.from_numpy(units_all[i])[None], um)[0]
            rows = [int(r) for r in seq if r >= 0]
            typ = int(d["type"][i])
            cell, sub = click(float(d["x"][i]), float(d["y"][i])) if d["x"][i] > -0.5 else (-1, -1)
            ang = int(angle_bin(torch.tensor(float(d["angle"][i])))) if typ == OT["construct"] else -1
            poff, aoff = (0.0, 0.0), 0.0
            if proof.endswith("_offset"):
                # (29 Oct) what a perfect model with the offset heads sends: cell, sub-cell, the offset inside it, and
                # the rotation bin with its offset (from the pro's own angle)
                if d["x"][i] > -0.5:
                    poff = click_offset(float(d["x"][i]), float(d["y"][i]))
                if ang >= 0:
                    ra = next((v for t_, v in x["args"] if t_ == ARG_REAL), None)
                    a_ = torch.tensor(float(ra if ra is not None else d["angle"][i]))
                    ang = int(angle_bin(a_))
                    aoff = float(angle_residual(a_, torch.tensor(ang)))
            o = make_order(typ, rows, int(d["tmpl"][i]), int(d["target"][i]), cell, ang, 30, power=int(d["power"][i]), sub=sub,
                           off=poff, angle_off=aoff)
            if proof.endswith("_exact") and S.ORDERS[typ] in ("guard_position", "guard_object"):
                o.power = next((v for t_, v in reversed(x["args"]) if t_ == ARG_INT), -1)   # (data before 30 Oct lacks the guard mode)
            if proof.endswith("_exact") and d["x"][i] > -0.5:
                o.x, o.y = float(d["x"][i]), float(d["y"][i])     # the pro's own click, not the model's click grid
            if proof.endswith("_exact") and typ == OT["power_at_location"]:
                o.angle = next((v for t_, v in x["args"] if t_ == ARG_REAL), -100.0)     # (INVALID_ANGLE unless aimed)
            if proof.endswith("_exact") and typ == OT["construct"]:
                ra = next((v for t_, v in x["args"] if t_ == ARG_REAL), None)
                o.angle = float(ra if ra is not None else d["angle"][i])   # and their own rotation, not the angle bins
            refs = sorted(set(x["units"]) | {v for t, v in x["args"] if t == ARG_OBJ and v})
            lines.append(f"R {x['frame']} " + " ".join(map(str, refs)))
            key = (int(x["frame"]), S.ORDERS[typ])
            logged = groups.get(key, []) if groups is not None else []
            sel_order = logged[seen[key]] if seen[key] < len(logged) else x.get("sel_order")
            seen[key] += 1
            if not proof.startswith("kept") or train_rows[i]:
                line = encode_line(int(x["frame"]), o)
                wl = next((v for t_, v in x["args"] if t_ == ARG_LOC), None) if proof.endswith("_exact") else None
                if wl is not None:
                    line += f" W {wl[0]:.9g} {wl[1]:.9g} {wl[2]:.9g}"      # bit-exact: the player's own world point
                wo = next((v for t_, v in x["args"] if t_ == ARG_OBJ and v), None) if proof.endswith("_exact") else None
                if proof.endswith("_exact") and S.ORDERS[typ] == "cancel_unit":
                    wo = next((v for t_, v in x["args"] if t_ == ARG_INT), None)   # the queue entry the player clicked
                if wo is not None:
                    line += f" T {wo}"                                    # bit-exact: the player's own target object id
                if proof.endswith("_exact") and typ in (OT["power"], OT["power_at_object"], OT["power_at_location"]):
                    objs = [v for t_, v in x["args"] if t_ == ARG_OBJ]    # (the last is the source; 0: fired from the selection)
                    line += f" Q {objs[-1] if objs else 0} {objs[0] if typ == OT['power_at_location'] and len(objs) > 1 else 0}"
                lines.append(line)
                if proof and sel_order:
                    lines.append("S " + " ".join(map(str, sel_order)))   # the order the player's selection lists them
            live.append({int(v) for v in ids if v})
            label_ids.append({int(ids[r]) for r in units_all[i] if 0 <= r < len(ids)})
        gin = os.path.join(work, f"{gid}_{slot}.gate.txt")
        gout = os.path.join(work, f"{gid}_{slot}" + (f".{proof}" if proof else "") + ".out.jsonl")   # one per mode (29 Oct)
        fpath = os.path.join(work, f"{gid}_{slot}.frames.txt")
        with open(gin, "w") as f:
            f.write("\n".join(lines))
        with open(fpath, "w") as f:
            f.write("\n".join(str(fr) for fr in sorted(fset)))
        live_run = bool(proof) and proof != "ref" and not proof.startswith("dry")   # "ref", "dry_*": not sent (ref: the reference state)
        env = {**os.environ, "WARROOM_GATE_IN": wpath(gin), "WARROOM_GATE_OUT": wpath(gout),
               **({"WARROOM_GATE_LIVE": "1"} if live_run else {}),
               # the frames where the player's recorded messages and ours differ (29 Oct, bot/proof_triage.py)
               **({"WARROOM_GATE_DIFF": wpath(gout.replace(".out.jsonl", ".diff.jsonl"))} if live_run else {})}
        state = os.path.join(work, f"{gid}_{slot}_{proof}.state.jsonl") if proof else None
        args = (["-wrstateevery", str(STATE_EVERY), "-wrstate", wpath(state)] if proof else []) + [
            "-wrstopat", str(int(frames.max() / 60) + 2), "-wrextract", wpath(os.path.join(work, f"{gid}_{slot}_{proof}.bin")),
            "-wrextractslot", slot, "-wrextractframes", wpath(fpath), "-replay", f"warroom\\{name}"]
        if WINE:
            cmd = ["nice", "-n", "19", "wine", "WarRoomTrainer.exe", "-headless", "-nologo"] + args
        else:
            cmd = [EXE, "-headless", "-nologo"] + args
        run = subprocess.run(cmd, cwd=ladder.TRAINER, env=env, capture_output=True, timeout=3600,
                             **({} if WINE else {"creationflags": subprocess.BELOW_NORMAL_PRIORITY_CLASS}))
        recs = [json.loads(line) for line in open(gout, encoding="utf-8")] if os.path.isfile(gout) else []
        for p_ in glob.glob(os.path.join(work, f"{gid}_{slot}_{proof}.bin*")):
            os.remove(p_)
        if proof:
            import re as _re
            m = _re.search(r"CRC Mismatch in Frame (\d+)", (run.stdout or b"").decode(errors="replace") if isinstance(run.stdout, bytes) else (run.stdout or ""))
            last = max((r["f"] for r in recs), default=0)
            return {"game": gid, "slot": slot, "proof": proof, "mismatch": int(m.group(1)) if m else None, "state": state,
                    "last_frame": last, "game_end": int(frames.max()), "decs": decs, "recs": recs,
                    "kept": train_rows.tolist()}
        for p_ in glob.glob(os.path.join(work, f"{gid}_{slot}.bin*")):
            os.remove(p_)
        return {"game": gid, "slot": slot, "decs": decs, "recs": recs, "live": live, "label_ids": label_ids,
                "no_effect": list(no_effect)}
    finally:
        if os.path.isfile(dst):
            os.remove(dst)


def first_difference(real: dict, ours: dict, pos_tol: float = 0.5) -> dict:
    """Interface proof, the observable judge: the first sample frame where any object's existence, owner, position (more
    than pos_tol map units) or health differs between the real replay's state and the interface run's. CRC is stricter
    (it also counts selection clicks, which create AIGroups); this compares what a player could see."""
    a = {fr: {o[0]: o[1:] for o in rows} for fr, rows in real["samples"]}
    b = {fr: {o[0]: o[1:] for o in rows} for fr, rows in ours["samples"]}
    for fr in sorted(set(a) & set(b)):
        ra, rb = a[fr], b[fr]
        if set(ra) != set(rb):
            only_a, only_b = sorted(set(ra) - set(rb))[:5], sorted(set(rb) - set(ra))[:5]
            name = lambda st, i: (st["objects"].get(i) or st["objects"].get(str(i)) or ["?"])[0]
            return {"frame": fr, "what": "objects differ", "only_real": [(i, name(real, i)) for i in only_a],
                    "only_ours": [(i, name(ours, i)) for i in only_b]}
        for oid, va in ra.items():
            vb = rb[oid]
            if math.hypot(va[0] - vb[0], va[1] - vb[1]) > pos_tol or abs(va[2] - vb[2]) > 1e-3:
                tm = (real["objects"].get(oid) or real["objects"].get(str(oid)) or ["?"])[0]
                return {"frame": fr, "what": "object differs", "id": oid, "template": tm, "real": va, "ours": vb}
    return {"frame": None, "compared": len(set(a) & set(b)), "last": max(set(a) & set(b), default=None)}


def human_units(x: dict, live: set, label_ids: set) -> set:
    t = x["type"]
    objs = [v for tt, v in x["args"] if tt == ARG_OBJ]
    if t in POWER_ID and objs and objs[-1]:
        return {objs[-1]}                                   # the source the shortcut bar named
    if t == "rally_point":
        return set(objs[:1])                                # the building, inside the message
    if t == "buy_science":
        return set()                                        # (no units: the selection is irrelevant)
    if t == "queue_upgrade" and objs[:1] and objs[0]:
        return set(objs[:1])                                # the building researching it, inside the message
    # (an upgrade with no object in the message is bought for the selection: compared below as a selection)
    if not x["units"] and x.get("start_selection"):
        return label_ids                                    # the engine's start selection (the label found the CC)
    return set(x["units"]) & live


def bot_units(t: str, sel: list, main: dict | None) -> set:
    objs = [a[1] for a in (main["a"] if main else []) if a[0] == 3]
    if t in POWER_ID and objs and objs[-1]:
        return {objs[-1]}
    if t == "rally_point":
        return set(objs[:1])
    if t == "buy_science":
        return set()
    if t == "queue_upgrade" and not sel:
        return set(objs[:1])
    return {a[1] for a in sel[0]["a"] if a[0] == 3} if sel else set()


def compare(results: list[dict]) -> dict:
    """Gate 1 and gate 2 tables from the engine's records."""
    g1 = Counter()
    g1_missing = Counter()
    g2 = defaultdict(Counter)
    g2_examples = defaultdict(list)
    loc_err = defaultdict(list)
    unexplained = defaultdict(list)          # per order type: every failure no "no effect" reason accounts for

    def fail(t, what, res, f, why_not):
        if why_not:
            g2[t]["explained: " + why_not] += 1
        else:
            g2[t]["UNEXPLAINED"] += 1
            unexplained[t].append(f"{res['game']}_{res['slot']} frame {f}: {what}")
    for res in results:
        if "recs" not in res:
            continue
        by_f1 = defaultdict(list)
        by_f2 = defaultdict(list)
        for r in res["recs"]:
            (by_f1 if r["g"] == 1 else by_f2)[r["f"]].append(r)
        for f, rs in by_f1.items():
            for r in rs:
                if not r["exists"] or r["dead"]:
                    g1["gone (dead or sold): not needed"] += 1
                elif r["in_obs"]:
                    g1["in the bot's view"] += 1
                else:
                    why = "inside a transport/building" if r["contained"] else "not visible to the player" if not r["visible"] else "VISIBLE BUT MISSING"
                    g1[why] += 1
                    g1_missing[(why, r["template"])] += 1
        used = Counter()
        for k_dec, x in enumerate(res["decs"]):
            f = x["frame"]
            k = used[f]
            used[f] += 1
            if k >= len(by_f2.get(f, [])):
                g2[x["type"]]["no engine record"] += 1
                continue
            r = by_f2[f][k]
            t = x["type"]
            ne = res["no_effect"][k_dec]
            g2[t]["n"] += 1
            ok_sent = r["result"] in ("sent", "rewritten")
            g2[t]["sent"] += ok_sent
            if not ok_sent:
                g2[t]["refused: " + r["result"]] += 1
                if len(g2_examples[t]) < 3:
                    g2_examples[t].append(f"{res['game']}_{res['slot']} frame {f}: {r['result']}")
                fail(t, "refused: " + r["result"], res, f, ne)
                continue
            msgs = r["messages"]
            sel = [m for m in msgs if m["t"] in (1001, 1002)]
            main = next((m for m in msgs if m["t"] not in (1001, 1002)), None)
            g2[t]["type kept"] += bool(main and main["t"] == x["raw"])
            hu = human_units(x, res["live"][k_dec], res["label_ids"][k_dec])
            bu = bot_units(t, sel, main)
            if hu or bu:
                g2[t]["has units"] += 1
                g2[t]["units exact"] += bu == hu
                g2[t]["units subset"] += bool(bu) and bu <= hu
                if bu != hu:
                    fail(t, f"units differ: player {sorted(hu)[:6]} bot {sorted(bu)[:6]}", res, f, ne)
            h_obj = [v for tt, v in x["args"] if tt == ARG_OBJ and v]
            b_obj = [a[1] for a in (main["a"] if main else []) if a[0] == 3 and a[1]]
            if t in POWER_ID:
                # only "at object" has a target (the first object); the last one is the source, compared as units
                h_obj = h_obj[:1] if t == "power_at_object" else []
                b_obj = b_obj[:1] if t == "power_at_object" else []
            if t in ("rally_point", "queue_upgrade"):
                h_obj, b_obj = [], []                       # (their object is the unit, compared above)
            if h_obj:
                g2[t]["has target"] += 1
                g2[t]["target kept"] += bool(set(h_obj) & set(b_obj))
                if not set(h_obj) & set(b_obj):
                    fail(t, f"target differs: player {h_obj[:2]} bot {b_obj[:2]}", res, f, ne)
            h_loc = next((v for tt, v in x["args"] if tt == ARG_LOC), None)
            b_loc = next((a[1:4] for a in (main["a"] if main else []) if a[0] == 6), None)
            if h_loc is not None and b_loc is not None:
                e_ = math.hypot(h_loc[0] - b_loc[0], h_loc[1] - b_loc[1])
                loc_err[t].append(e_)
                if e_ > CLICK_TOLERANCE:
                    fail(t, f"point {e_:.1f} map units off", res, f, ne)
            h_int = [v for tt, v in x["args"] if tt == ARG_INT]
            b_int = [a[1] for a in (main["a"] if main else []) if a[0] == 0]
            if t in ("construct", "queue_unit", "queue_upgrade") and h_int:
                g2[t]["has template"] += 1
                g2[t]["template kept"] += h_int[0] in b_int
                if h_int[0] not in b_int:
                    fail(t, f"template differs: player {h_int[0]} bot {b_int[:2]}", res, f, ne)
            if t in ARG_TYPES and h_int:
                g2[t]["has arg"] += 1
                g2[t]["arg kept"] += bool(b_int) and b_int[0] == h_int[0]
                if not (b_int and b_int[0] == h_int[0]):
                    fail(t, f"arg differs: player {h_int[0]} bot {b_int[:1]}", res, f, ne)
                if t in POWER_ID and len(h_int) > 1:
                    g2[t]["has options"] += 1
                    g2[t]["options kept"] += len(b_int) > 1 and b_int[1] == h_int[1]
                    if not (len(b_int) > 1 and b_int[1] == h_int[1]):
                        fail(t, f"options differ: player {h_int[1]} bot {b_int[1:2]}", res, f, ne)
            if t == "construct":
                h_a = next((v for tt, v in x["args"] if tt == ARG_REAL), None)
                b_a = next((a[1] for a in (main["a"] if main else []) if a[0] == 1), None)
                if h_a is not None and b_a is not None:
                    dd = abs((h_a - b_a + math.pi) % (2 * math.pi) - math.pi)
                    g2[t]["angle within half a bin"] += dd <= math.pi / ANGLE_BINS + 1e-3
                    g2[t]["has angle"] += 1
                    if dd > math.pi / ANGLE_BINS + 1e-3:
                        fail(t, f"angle differs by {math.degrees(dd):.0f} deg", res, f, ne)
    return {"g1": g1, "g1_missing": g1_missing, "g2": g2, "g2_examples": g2_examples, "loc_err": loc_err,
            "unexplained": unexplained}


def report(c: dict, out: str, header: str = ""):
    lines = [header] if header else []
    tot = sum(c["g1"].values())
    need = tot - c["g1"]["gone (dead or sold): not needed"]
    ok = c["g1"]["in the bot's view"]
    lines.append(f"GATE 1 - REACHABILITY: {tot} objects named by top players' commands; {need} still in the game")
    lines.append(f"  in the bot's view: {ok} of {need} = {ok / max(1, need):.2%}  (pass: 100% of visible ones)")
    for k, v in c["g1"].most_common():
        lines.append(f"    {k}: {v}")
    if c["g1_missing"]:
        lines.append("  missing, by reason and template (top 25):")
        for (why, tm), v in c["g1_missing"].most_common(25):
            lines.append(f"    {v:6d}  {why:30s} {tm}")
    lines.append("")
    lines.append("GATE 2 - ACTION ROUND TRIP (the real dispatcher in dry run, vs the player's own message)")
    lines.append(f"  {'order':22s} {'n':>6s} {'sent':>6s} {'type':>6s} {'units=':>7s} {'units<=':>8s} {'target':>7s} {'templ':>6s} "
                 f"{'arg':>6s} {'option':>7s} {'angle':>6s} {'point err (median / p90)':>26s}")
    allf = Counter()
    for t, g in sorted(c["g2"].items(), key=lambda kv: -kv[1]["n"]):
        n = g["n"]
        if not n:
            continue
        pct = lambda a, b: f"{a / b:.0%}" if b else "-"
        sent = g["sent"]
        le = c["loc_err"].get(t, [])
        lerr = f"{np.median(le):.1f} / {np.percentile(le, 90):.1f}" if le else "-"
        lines.append(f"  {t:22s} {n:6d} {pct(sent, n):>6s} {pct(g['type kept'], sent):>6s} {pct(g['units exact'], g['has units']):>7s} "
                     f"{pct(g['units subset'], g['has units']):>8s} {pct(g['target kept'], g['has target']):>7s} "
                     f"{pct(g['template kept'], g['has template']):>6s} {pct(g['arg kept'], g['has arg']):>6s} "
                     f"{pct(g['options kept'], g['has options']):>7s} {pct(g['angle within half a bin'], g['has angle']):>6s} {lerr:>26s}")
        for k in ("n", "sent", "type kept", "units exact", "has units"):
            allf[k] += g[k]
        refused = {k: v for k, v in g.items() if k.startswith("refused")}
        if refused:
            lines.append(f"      refused: {refused}  e.g. {c['g2_examples'].get(t, [])[:2]}")
    lines.append("")
    lines.append("GATE 2 VERDICT, 100% per order type: every failure must be a player's order that did nothing in the game")
    for t, g in sorted(c["g2"].items(), key=lambda kv: -kv[1]["n"]):
        if not g["n"]:
            continue
        expl = {k[len("explained: "):]: v for k, v in g.items() if k.startswith("explained: ")}
        bad = g["UNEXPLAINED"]
        lines.append(f"  {'PASS' if bad == 0 else 'FAIL'} {t:26s} n {g['n']:6d}  unexplained {bad:5d}  explained (no effect) {expl if expl else '-'}")
        for e in c["unexplained"].get(t, [])[:8]:
            lines.append(f"         {e}")
    lines.append(f"  ALL: {allf['n']} commands; sent {allf['sent'] / max(1, allf['n']):.1%}; type kept {allf['type kept'] / max(1, allf['sent']):.1%}; "
                 f"units exact {allf['units exact'] / max(1, allf['has units']):.1%}")
    text = "\n".join(lines)
    with open(out, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m bot.gate_engine")
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--parallel", type=int, default=6)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--only", default="", help="comma-separated game ids")
    args = ap.parse_args(argv)
    work = os.path.join(OUT, time.strftime("gates_%Y%m%d_%H%M%S"))
    os.makedirs(work, exist_ok=True)
    files = sorted(glob.glob(os.path.join(args.data, "*.npz")))
    games = sorted({os.path.basename(f).split("_")[0] for f in files})[: args.games]
    if args.only:
        games = [g for g in games if g in set(args.only.split(","))]
    todo = [f for f in files if os.path.basename(f).split("_")[0] in set(games)]
    head = f"gates 1-2 on {len(games)} games ({len(todo)} player-games) from {args.data}"
    print(head + f" -> {work}", flush=True)
    from bot import jobs
    from concurrent.futures import as_completed
    results = []
    with ThreadPoolExecutor(args.parallel) as ex:
        futs = [ex.submit(one_game, f, work) for f in todo]
        for k, fu in enumerate(as_completed(futs)):
            results.append(fu.result())
            jobs.update("gates", "Gates 1-2: pro commands through the bot's path, in the engine", k + 1, len(todo), "player-games")
    jobs.finish("gates")
    skipped = [r for r in results if "skipped" in r]
    if skipped:
        print(f"skipped {len(skipped)}: {[r['skipped'] for r in skipped[:3]]}")
    report(compare(results), os.path.join(work, "gates_1_2.txt"), head)


if __name__ == "__main__":
    sys.exit(main())
