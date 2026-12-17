"""WarRoom-Net, imitation stage (demo D2): learn top players' decisions from what they saw.

Input: the observation the engine builds (bot/obs_spec.py): entity rows, 64x64 map planes, scalars.
Output, one head after another (each conditioned on the ones before, AlphaStar's order):
    type -> delay -> template / upgrade -> units (pointer over own rows) -> target row (pointer) -> map point.
Training uses the real answer for the earlier heads (teacher forcing); play samples them in turn.

v3 (29 Oct), after AlphaStar (Vinyals et al. 2019) and its PyTorch rebuild DI-star: a memory core (an LSTM over the
player's decisions, trained on whole games in order with its state carried from step to step), and the plan (the
statistic z: the first 20 things the player made and everything they made), taken from the game being learned and,
in play, from a top player's game on the same map. The view adds what a player's screen shows (bot/obs_spec.py v3),
the map and the start money.

The whole dataset lives on the GPU (entity rows packed flat, map planes pooled to 32x32), so a batch is a few
index operations: training never waits on disk or the CPU.

    venv\\Scripts\\python -m bot.imitate train --data D:\\WarRoomEngine\\bot\\data\\Vendetta_ZH_v1_270s
"""
from __future__ import annotations

import argparse
import gc
import glob
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import obs_spec as S  # noqa: E402
from bot import buttons  # noqa: E402

E = S.ENTITY.index
assert E("y") == E("x") + 1, "Net._encode reads x and y as one slice"
T = len(S.ORDERS)
OT = {n: i for i, n in enumerate(S.ORDERS)}
CONT = [i for i, n in enumerate(S.ENTITY) if n not in ("template", "relation", "antimask") and not n.startswith("reserved")]
CONT_V1 = [i for i in CONT if S.ENTITY[i] not in ("building", "build_progress", "has_builder")]   # models A, B
DELAY_BINS = torch.tensor([0, 2, 4, 6, 8, 10, 12, 15, 18, 21, 25, 30, 36, 45, 60, 75, 90, 120, 150, 180, 240, 300, 420, 600])
ENTITY_TARGET = {OT[n] for n in ("attack_object", "enter", "dock", "repair", "guard_object", "force_attack_object",
                                  "resume_construction", "get_repaired", "power_at_object", "exit", "cancel_construct",
                                  "weapon_at_object", "combat_drop_object")}
POINT = {OT[n] for n in ("move", "attack_move", "guard_position", "waypoint", "force_attack_ground", "construct", "rally_point",
                         "power_at_location", "power_override_destination", "weapon_at_location", "combat_drop_location")}
TEMPLATE = {OT["queue_unit"], OT["construct"]}
# the order's "power" argument (bot/bridge.py Order.power): which special power (powers.json), which science
# (sciences.json), or which weapon slot (0..2)
POWERS = {OT[n] for n in ("power", "power_at_object", "power_at_location")}   # (an override names no power)
SCIENCE = {OT["buy_science"]}
WEAPON_SLOT = {OT[n] for n in ("switch_weapon", "weapon_at_location", "weapon", "weapon_at_object")}
ARG_POWER, ARG_SCIENCE, ARG_SLOT = 0, S.MAX_POWERS, S.MAX_POWERS + S.MAX_SCIENCES
N_ARG = S.MAX_POWERS + S.MAX_SCIENCES + 3                    # which power | which science | which weapon slot
ARG_TYPES = POWERS | SCIENCE | WEAPON_SLOT
# (v7, 4 Nov) a guard_arg model (cfg "guard_arg") also picks the guard's mode, three more classes after N_ARG: the engine's
# GuardMode (0 normal, 1 without pursuit, 2 flying units only), the int MSG_DO_GUARD_POSITION carries (WarRoomActions.cpp sends
# Order.power). The pros give mode 2 in 1,010 of 28,197 guards of x_stage1_e1x (Raptors and MiGs only, the units with that
# button); models before it never sent one (Order.power -1 = normal), an order a human gives from the UI and the bot could not
GUARD = {OT[n] for n in ("guard_position", "guard_object")}
ARG_GUARD, N_GUARD = N_ARG, 3
GUARD_ARG = False           # the Data flag (train --guard-arg, set_data_flags): a guard row's arg label is ARG_GUARD + its mode
# orders that act through units: with none (a key pressed with nothing selected) they do nothing in the game
NEEDS_UNITS = set(range(T)) - {OT[n] for n in ("noop", "buy_science", "cancel_construct")} - POWERS
LOC_GRID = 64
LOC_MARGIN = 0.05           # the click grid reaches 5% past each map edge (players click there: x -0.007, y 1.03);
                            # models record theirs ("loc_margin", 0 before 28 Oct evening)
LOC_SUB = 8                 # a click: the cell (64 x 64), then where in it (8 x 8); gate 2 measured the cell centre alone
                            # 12-14 map units off players' real clicks
ANGLE_BINS = 16             # building rotation: 22.5 degree steps centred on 0 (players' -45 and -135 fall on bins)
MAP_GRID = 32
TRAINER_DATA = os.environ.get("WARROOM_VOCAB", os.path.join(   # (Colab: a copy beside the data; hosta: the trainer's)
    os.environ.get("WARROOM_TRAINER", r"C:\WarRoomBot\Trainer"), "UserData", "WarRoom"))
N_BO = 100                  # the plan's build order: the first 100 things the player made (AlphaStar's z). 30 Oct night:
                            # was 20, which ends at a median 118 s (31% of all builds); 100 covers 87%. Models keep
                            # their own length (Net n_bo, 20 before plan_next)
KEYFRAMES = False           # (30 Oct) keyframe weights (bot/keyframes.py, <npz>.kw.npy) on every head but "act next"
PACE_KEPT = True            # (30 Oct) delay/gap/prev over the orders that took effect, not every click (Data.__init__)
HIST_KEPT = False           # (3 Nov parity fix, item 1) History's counts/since/ltype over the label set (kept rows), as the bot's
                            # own History counts only its own orders that took effect. False = every pro click (models up to
                            # pass_18: cfg "hist" absent or "all"). `train --hist-kept` sets it and writes cfg["hist"] = "kept";
                            # Policy then keeps the same books in play (undo on refusal, the first-look noop counted).
REFUSED_UPGRADES = False    # (3 Nov, DATA_AUDIT 1.5) keep_rows also drops upgrade clicks the game refused (refused_upgrade_rows).
                            # False for models up to pass_18 (their labels and style logs kept them); the net plan library
                            # always drops them; `train --refused-upgrades` sets it and writes cfg["refused_upgrades"]
VIEW_MASK = False           # (3 Nov) the player's view (view_keep): drop the engine's memory rows of mobile things under fog
                            # (ghost and not a structure), remap every pointer label, leave out labels that pointed at a
                            # dropped row. `train --view-mask` sets it and writes cfg["view_mask"]; Policy views the live
                            # observation the same way (view_observation). False for models up to pass_18
BTN = False                 # (3 Nov) the engine's button state as an input (bot/buttons.py, exe e1x, npz btn_*): one state per
                            # template / upgrade, one-hot over buttons.STATES, a linear layer into glob_in. `train --btn` sets
                            # it and writes cfg["btn"] = len(STATES); play reads Observation.buttons_line the same way
COLLAPSE_REPEATS = True     # (30 Oct night) ON again. v5_a100b, trained with it off (and KEYFRAMES off), repeated its previous
                            # order 93% of the time live (224 orders/min vs the pros' 58): in the pros' data P(next is a
                            # re-click | k in a row) climbs 0.14, 0.31, 0.52 ... 0.78, and the bot's game doesn't change
                            # between its clicks, so a burst never ends. (Off-reason was the interface proof, where a dropped
                            # re-click moved a Dozer 2.8 units: that is replaying the pro, not what the policy learns.)
                            # repeat_rows now compares against the same units' previous order (review item G-4 bug fixed).
REPEAT_FRAMES = 60          # a burst: within 1 s (1-5 s adds only 1.5% more; a later re-click is a deliberate re-issue)
REPEAT_DIST = 3000 / 512 / 2 * math.sqrt(2) + 0.05      # the click grid's worst case in map units (gate 2): the same point
REPEAT_WORLD = (2300.0, 2700.0)                          # world units of the map's 0..1 (Vendetta; other maps differ by under 30%)
# Orders that do nothing the second time. NOT queue_unit / queue_upgrade (each click queues another), construct (another
# building), the powers, sell, cancels, buy_science: those repeat on purpose (measured 30 Oct: 33% of repeated
# queue_unit within 1 s are real extra units).
IDEMPOTENT = {"move", "attack_object", "attack_move", "stop", "guard_position", "guard_object", "scatter", "rally_point",
              "enter", "dock", "waypoint", "force_attack_object", "evacuate", "exit", "get_repaired", "repair"}


def repeat_rows(d, typ: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Kept orders that repeat the previous identical order of an idempotent kind within REPEAT_FRAMES: same type, same
    units, same target object, same template/power, same point within the click grid. 30 Oct: 18% of top players' kept
    orders are such re-clicks; trained on them the model learned "the next order is the same order" and the bot, whose
    game doesn't change between its clicks, repeated itself 93% of the time (329 orders a minute against the pros' 72).
    The first click of a burst stays: it is the decision. Re-aims (same unit, a new point) are separate orders: the
    Dozer-crush micro keeps every click."""
    n = len(typ)
    out = np.zeros(n, bool)
    off = np.concatenate([[0], np.cumsum(d["ent_n"])])
    ids, units, fr, tgt = d["ids"], units_of(d), d["frame"], d["target"]
    xs, ys, tm, pw = d["x"], d["y"], d["tmpl"], d["power"] if "power" in d.files else np.full(n, -1)
    W, H = REPEAT_WORLD
    last = {}
    for r in np.nonzero(keep)[0]:
        t = S.ORDERS[typ[r]]
        u = frozenset(int(ids[off[r] + x]) for x in units[r] if 0 <= x < d["ent_n"][r])
        if t not in IDEMPOTENT:
            last.pop(u, None)                   # any other order by these units ends their burst
            continue
        k = int(tgt[r])
        key = (t, u, int(ids[off[r] + k]) if 0 <= k < d["ent_n"][r] else -1, int(tm[r]), int(pw[r]))
        # against THESE units' previous order (30 Oct, review item G-4 bug: keyed by the whole order, "move A, attack-move
        # B, move A" within 1 s dropped the retreat to A as a repeat)
        p = last.get(u)
        x, y, f = float(xs[r]) * W, float(ys[r]) * H, int(fr[r])
        if p is not None and p[0] == key and f - p[1] <= REPEAT_FRAMES and (xs[r] < -0.5 or (abs(p[2] - x) <= REPEAT_DIST and abs(p[3] - y) <= REPEAT_DIST)):
            out[r] = True
        last[u] = (key, f, x, y)                # (a burst is judged click by click: each against the one before)
    return out



# Plan v2 P2 (--recipe). DI-star's supervised weights (distar/agent/default/sl_training/default_supervised_loss.yaml):
# action_type 30, delay 9, queued 1, selected_units 4, select_unit_num 8, target_unit 4, target_location 8.
# In StarCraft the action type names what is trained, so template, upgrade and argument are order type here, counted per
# decision of the whole batch as one flat head would be (`share`). Cell and sub-cell multiply to one location, so both
# count fully (their existing 0.5 is undone: 16 and 60). Dividing by the weights' sum (64) leaves Adam unchanged and
# keeps the gradient clip a guard against outliers rather than active on every step.
RECIPE = False
RECIPE_W = {"type": 30.0, "delay": 9.0, "units": 4.0, "target": 4.0, "loc": 8.0, "sub": 16.0, "tmpl": 30.0, "arg": 30.0, "upg": 60.0}
RECIPE_SUM = 64.0
TYPE_W = None               # one loss weight per order type (type_weights)


def type_weights(counts: np.ndarray, replays: int) -> np.ndarray:
    """TStarBot-X (2011.13729, 4.4): NOOP x0.2, Smart x0.25; abilities appearing less than once a replay on average x (replays
    / their count), capped at 10; the rest unchanged. Smart is that game's dominant click: here, whichever order is most common."""
    w = np.ones(len(counts), np.float32)
    rare = (counts > 0) & (counts < replays)
    w[rare] = np.minimum(replays / counts[rare], 10.0)
    c = counts.copy()
    c[OT["noop"]] = 0
    w[int(c.argmax())] = 0.25
    w[OT["noop"]] = 0.2
    return w


def move_biased(logits: torch.Tensor, bias: float) -> torch.Tensor:
    """(5 Nov, docs/V7_REGRESSION.md fix B) the type logits (..., orders) with `bias` subtracted from move only. bias 0 returns
    the very tensor it was given (play unchanged, bit for bit)."""
    if not bias:
        return logits
    out = logits.clone()
    out[..., OT["move"]] -= float(bias)
    return out


def load_play_bias(path: str | None, key: str):
    """(5 Nov, docs/V7_REGRESSION.md round 2) one vector of a play-bias file (tools/v7_regression/bias_vectors.py: "type" or "end",
    order name -> nats) as a list over S.ORDERS (0 where the file has no entry), and "<file> md5 <8 hex>" to record what played.
    None -> (None, None). A relative path not found from the working directory is read from the repository root."""
    if not path:
        return None, None
    if not os.path.isfile(path) and not os.path.isabs(path):
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), path)
    import hashlib
    with open(path, "rb") as f:
        raw = f.read()
    d = json.loads(raw)[key]
    bad = sorted(set(d) - set(S.ORDERS))
    if bad:
        raise ValueError(f"{path} [{key}]: not order types: {bad}")
    return [float(d.get(t, 0.0)) for t in S.ORDERS], f"{os.path.basename(path)} md5 {hashlib.md5(raw).hexdigest()[:8]}"


def type_biased(logits: torch.Tensor, vec) -> torch.Tensor:
    """(5 Nov, round 2) logit adjustment from play data (Menon et al. 2021): vec (over S.ORDERS, nats) subtracted from the type
    logits. None returns the very tensor it was given (play unchanged, bit for bit)."""
    if vec is None:
        return logits
    return logits - torch.as_tensor(vec, dtype=logits.dtype, device=logits.device)


def unweight_type_logits(logits: torch.Tensor, type_w) -> torch.Tensor:
    """Logit adjustment (Menon et al. 2021, 4 Nov fix 1): a type head trained with per-type loss weights w learns p_w(c) ~ w_c p(c);
    subtracting log w_c gives back logits of the unweighted p(c) the players' data has. type_w None = trained without weights."""
    if type_w is None:
        return logits
    return logits - torch.log(torch.as_tensor(type_w, dtype=logits.dtype, device=logits.device))


def commit_charge() -> float:
    """(5 Nov) Windows commit charge in percent (CommitTotal / CommitLimit, not RAM %): the limit is 85. 0 elsewhere."""
    if os.name != "nt":
        return 0.0
    try:
        import ctypes

        class PERF(ctypes.Structure):
            _fields_ = [(n, ctypes.c_size_t) for n in ("cb", "CommitTotal", "CommitLimit", "CommitPeak", "PhysicalTotal",
                                                       "PhysicalAvailable", "SystemCache", "KernelTotal", "KernelPaged",
                                                       "KernelNonpaged", "PageSize", "HandleCount", "ProcessCount", "ThreadCount")]
        p = PERF()
        p.cb = ctypes.sizeof(p)
        ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(p), p.cb)
        return 100.0 * p.CommitTotal / p.CommitLimit
    except Exception:
        return 0.0


def train_progress(run: str, ep: int, epochs: int, files_done: int, n_files: int, budget_s: float = 0.0, elapsed_s: float = 0.0,
                   step: int = 0) -> tuple:
    """(5 Nov) the training job's progress line for bot/jobs.py: (label, done, total, unit). With a time budget (--max-minutes) the
    run ends at the budget, not at --epochs (1000 in fast_loop): done/total are seconds of the budget, so the bar's ETA is the time
    left, and the label counts passes without a total. Otherwise files over all passes, as before."""
    if budget_s > 0:
        left = max(0.0, budget_s - elapsed_s)
        return (f"training {run}: {budget_s / 60:.1f} min budget, {int(left // 60)}:{int(left % 60):02d} left, pass {ep + 1}, "
                f"step {step}, {files_done}/{n_files} files this pass", min(elapsed_s, budget_s), budget_s, "s")
    return f"training {run}, pass {ep + 1}/{epochs}", ep * n_files + files_done, epochs * n_files, "files"


def recipe_lr(peak: float, progress: float, warm: float) -> float:
    """Linear warm-up over `warm` of the run (DI-star: 20,000 of 100,000 steps), then a cosine that reaches 0 at the last
    decision of the last pass (SCC's visible gain came when its rate dropped; v8 stopped at 19% of peak)."""
    p = min(max(progress, 0.0), 1.0)
    return peak * p / warm if p < warm else peak * 0.5 * (1 + math.cos(math.pi * (p - warm) / (1 - warm)))


Z_DROP = 0.1                # games learned without their plan (AlphaStar: 10%), so the bot can also play without one
INDEX = os.environ.get("WARROOM_INDEX", r"C:\WarRoomBot\wrdata\builds\index.json")
_INDEX = None


def game_index() -> dict:
    global _INDEX
    if _INDEX is None:
        with open(INDEX, encoding="utf-8") as f:
            _INDEX = json.load(f)["games"]
    return _INDEX


def map_vocab() -> list:
    """Every map in the game index, sorted: the map embedding's vocabulary (each model keeps its own in cfg)."""
    return sorted({g["map"] for g in game_index().values() if g.get("map")})


def pool_planes(planes: np.ndarray, n: int) -> np.ndarray:
    """The 64x64 map planes pooled 2x2 to 32x32, uint8: the floor of the mean, in integers (30 Oct night: the float32
    mean was 60% of the loading time; floor(sum / 4) equals the float mean truncated to uint8, bit for bit)"""
    p = planes.reshape(n, S.PLANES, MAP_GRID, 2, MAP_GRID, 2)
    s = p[:, :, :, 0, :, 0].astype(np.uint16) + p[:, :, :, 0, :, 1] + p[:, :, :, 1, :, 0] + p[:, :, :, 1, :, 1]
    return (s >> 2).astype(np.uint8)


def player_vocab(files: list, min_games: int = 20) -> list:
    """The players the model gets its own vector for (30 Oct): index player ids with >= min_games of the given files."""
    from collections import Counter
    gi, c = game_index(), Counter()
    for f in files:
        gid, slot = os.path.basename(f)[:-4].split("_")
        me = next((q for q in gi.get(gid, {}).get("players", []) if str(q.get("slot")) == slot), {})
        if me.get("id") is not None:
            c[me["id"]] += 1
    return sorted(p for p, n in c.items() if n >= min_games)


def player_id(name_or_id) -> int | None:
    """An index player id from a name (the most-played id with that name) or an id."""
    if name_or_id is None:
        return None
    if str(name_or_id).isdigit():
        return int(name_or_id)
    from collections import Counter
    c = Counter(q.get("id") for g in game_index().values() for q in g.get("players", []) if q.get("name") == name_or_id)
    return c.most_common(1)[0][0] if c else None


MADE_TYPES = (OT["construct"], OT["queue_unit"], OT["queue_upgrade"])


def undo_of(typ: np.ndarray, tmpl: np.ndarray, target: np.ndarray, target_tmpl: np.ndarray):
    """(v6, 2 Nov; ported 3 Nov from measure/v10tree) What each order cancels: (kind, index) per row, kind 0 for none.
    cancel_construct: the unfinished building it targets (its template, target_tmpl: the template of each row's target,
    -1 without one); cancel_unit: the queued unit (tmpl, the extraction's cancelled template); cancel_upgrade: the
    upgrade (tmpl)."""
    kind = np.zeros(len(typ), np.int64)
    idx = np.full(len(typ), -1, np.int64)
    cc = (typ == OT["cancel_construct"]) & (target >= 0) & (target_tmpl >= 0)
    kind[cc], idx[cc] = 1, target_tmpl[cc]
    cu = (typ == OT["cancel_unit"]) & (tmpl >= 0)
    kind[cu], idx[cu] = 1, tmpl[cu]
    cg = (typ == OT["cancel_upgrade"]) & (tmpl >= 0)
    kind[cg], idx[cg] = 2, tmpl[cg]
    return kind, idx


def cancelled_rows(typ: np.ndarray, tmpl: np.ndarray, keep: np.ndarray, undo_kind: np.ndarray, undo_idx: np.ndarray) -> np.ndarray:
    """(v6, ported 3 Nov) The kept made rows a later kept cancel undid, bool (n,): each cancel takes back the newest not
    yet taken back order of the same thing (last in, first out)."""
    out = np.zeros(len(typ), bool)
    stack = {}
    for r in np.nonzero(keep)[0]:
        t = typ[r]
        if t in MADE_TYPES and tmpl[r] >= 0:
            stack.setdefault((2 if t == OT["queue_upgrade"] else 1, int(tmpl[r])), []).append(r)
        elif undo_kind[r] > 0:
            st = stack.get((int(undo_kind[r]), int(undo_idx[r])))
            if st:
                out[st.pop()] = True
    return out


def file_plan_inputs(d, n: int):
    """(v6, ported 3 Nov) From one extracted file: what each row cancels, (kind, index) per row (undo_of), with a
    cancel_construct's building template read from its target row."""
    ent_n = d["ent_n"].astype(np.int64)
    off = np.concatenate([[0], np.cumsum(ent_n)])[:-1]
    et = d["ent_tmpl"].astype(np.int64) if "ent_tmpl" in d.files else np.rint(d["ent"][:, E("template")].astype(np.float32)).astype(np.int64)
    tg = d["target"].astype(np.int64)
    ok = (tg >= 0) & (tg < ent_n)
    target_tmpl = np.where(ok, et[np.where(ok, off + tg, 0)], -1) if len(et) else np.full(n, -1, np.int64)
    return undo_of(d["type"].astype(np.int64), d["tmpl"].astype(np.int64), tg, target_tmpl)


def plan_of(typ: np.ndarray, tmpl: np.ndarray, keep: np.ndarray, n_tmpl: int, n_upg: int, undone: np.ndarray | None = None):
    """A player's plan in one game, from what they made (AlphaStar's z): the first N_BO things in order (kind 1 a unit
    or building, 2 an upgrade; vocabulary index) and everything made at all (templates, then upgrades, as one
    multi-hot). Training shows the model the plan of the game it learns from; play hands it a top player's.
    undone (3 Nov, from v6): made rows a later cancel took back (cancelled_rows), left out, so the plan is what the player
    kept (AlphaStar's z is the buildings and units constructed). None: every kept made order (training up to pass_18)."""
    made = keep & np.isin(typ, list(MADE_TYPES)) & (tmpl >= 0)
    if undone is not None:
        made &= ~undone
    kind = np.where(typ[made] == OT["queue_upgrade"], 2, 1)
    idx = tmpl[made]
    bo = np.zeros((N_BO, 2), np.int64)
    k = min(N_BO, len(idx))
    bo[:k, 0], bo[:k, 1] = kind[:k], idx[:k]
    cum = np.zeros(n_tmpl + n_upg, np.uint8)
    u, g = idx[kind == 1], idx[kind == 2]
    cum[u[u < n_tmpl]] = 1
    cum[n_tmpl + g[g < n_upg]] = 1
    return bo, cum


PLAN_RULES = ("prefix", "net")
PLAN_RULE = "prefix"        # (3 Nov) the training z's rule: `train --plan-rule` sets it (needs --fixed-z for "net") and writes
                            # cfg plan_rule. "prefix": plan_of over the label set (models up to pass_18); "net": plan_z, the
                            # function the net library (plans_net.npz) is built with, so a game's training z IS its library row


def plan_z(d, rule: str, n_tmpl: int, n_upg: int):
    """(3 Nov) One game's plan (z) under a library rule, from its file alone -> (bo, cum, undone). The one function behind
    the plan library (_plan_row) and, with `train --plan-rule net`, the training z (_file_parts): AlphaStar's z is computed
    from the replay, the game's own (docs/research/alphastar.md:17), so the plan a model learned from and the plan it is
    handed for that game are one rule by construction. Independent of the label flags (REFUSED_UPGRADES, COLLAPSE_REPEATS):
    a game has one plan whatever its labels leave out.
    "net": the made orders the game took (refused upgrade clicks out) less those a later cancel took back (cancelled_rows);
    "prefix": every made order of keep_rows with upgrade clicks kept (plans.npz, 30 Oct). undone None for "prefix"."""
    if rule not in PLAN_RULES:
        raise ValueError(f"rule {rule!r}: one of {PLAN_RULES}")
    typ, tm = d["type"].astype(np.int64), d["tmpl"].astype(np.int64)
    undone = None
    if rule == "net":
        keep, _ = keep_rows(d, typ, upgrades=True)
        uk, ui = file_plan_inputs(d, len(typ))
        undone = cancelled_rows(typ, tm, keep, uk, ui)
    else:
        keep, _ = keep_rows(d, typ, upgrades=False)
    bo, cum = plan_of(typ, tm, keep, n_tmpl, n_upg, undone=undone)
    return bo, cum, undone


def check_plan_rule(rule: str, plan_next: bool, z_rep: str = "fixed"):
    """(3 Nov) What play can feed a model: "prefix" (z_done = arange < z_k, the done input training made), or "net" only
    with a fixed z (plan_next False: no done input). A net plan has no prefix to point into: a made-then-cancelled build is
    in the game's past but not in its plan, so training refuses --plan-rule net without --fixed-z and play refuses it too.
    (4 Nov, v7) z_rep "alphastar" and "v2" (Z_REPS) read the net plan only, with no prefix pointer (v2's done flags come
    from MadeCount, the same in training and play)."""
    if rule not in PLAN_RULES or (rule == "net" and plan_next):
        raise ValueError(f"model plan_rule {rule!r} with plan_next={bool(plan_next)}: Policy only knows 'prefix' "
                         f"(z_done = a prefix of the plan) and 'net' with a fixed z (train --plan-rule net --fixed-z)")
    if z_rep not in Z_REPS or (z_rep != "fixed" and (rule != "net" or plan_next)):
        raise ValueError(f"model z_rep {z_rep!r} with plan_rule {rule!r}, plan_next={bool(plan_next)}: z_rep alphastar / v2 "
                         f"read the net plan with no prefix pointer (train --plan-rule net --z-rep ...)")


# ---------------------------------------------------------------- v7 (4 Nov): the plan representation is a cfg option
# Net z_rep (cfg "z_rep"), the decision of 4 Nov (two arms, everything else shared):
#   "fixed"     v6: the first n_bo things in order through Linear(n_bo x 64 -> 128), no pointer (--fixed-z) or the 30 Oct
#               prefix pointer (plan_next);
#   "alphastar" AlphaStar's z exactly: the first 20 constructed buildings and units in order plus the cumulative statistics,
#               no times or positions, z zeroed 10% of the time in SL (docs/research/alphastar.md:17: "first 20 constructed
#               buildings/units, plus cumulative statistics of units/buildings/effects/upgrades ... z zeroed 10% of the time
#               in SL"). Upgrades are not in its build order (they are in the statistic);
#   "v2"        the per-entry plan of docs/Z_DIAGNOSIS_4NOV.md L161-193: per entry the kind and index, the target time
#               (relative and absolute, log-scaled), the place and rotation of a construct, the cost, the count index and a
#               done flag (MadeCount, Q7); a 2-layer transformer (d 64) with a position embedding pooled into glob_in, the
#               next-K window, the next constructs scattered onto the map stem (AlphaStar's scatter connection, TStarBot-X's
#               coordinates, tstarbot_x.md:10); training adds borrowed plans, done jitter and per-entry field drop.
# Both v7 arms read the net rule's plan (plan_z "net"): a game's training bo is its library row.
Z_REPS = ("fixed", "alphastar", "v2")
Z_REP = "fixed"             # the Data flag (train --z-rep, set_data_flags): "v2" adds the per-entry fields (plan_v7)
N_AS = 20                   # alphastar: the first 20 built units and buildings (first_units)
ZV_K = 5                    # v2: the next-K window (Z_DIAGNOSIS L178: "the next-K window (K about 5) embedded explicitly")
ZV_FIELDS = 18              # v2: the numbers of an entry (Net.plan_v2)
ZV_OP = {OT["construct"]: 1, OT["queue_unit"]: 2, OT["queue_upgrade"]: 3}       # an entry's order (0: empty)
ZV_KEYS = ("zv_op", "zv_idx", "zv_t", "zv_xy", "zv_ang", "zv_cost", "zv_rank", "zv_has", "zv_col")
# (v7) the entry fields the net reads, with training's dtypes (plan_v7, Data.zf): what play hands Net.plan_v2 (zv_col is
# training's MadeCount column; play counts by thing, done_from_counts)
ZV_DT = {"zv_op": torch.int8, "zv_idx": torch.int16, "zv_t": torch.float32, "zv_xy": torch.float32, "zv_ang": torch.float32,
         "zv_cost": torch.float32, "zv_rank": torch.int16, "zv_has": torch.bool}
PLAN_MAP_CH = 5 + 8         # v2's plan on the map: weight, sin, cos of the rotation, the place in the cell (x, y), 8 learned
SPAWN_CH = 3                # the start on the map: its cell, and every cell's offset from it (x, y)
TYPE_LOSSES = ("weighted", "plain")   # --type-loss: TStarBot-X's per-type weights (v6) or none (v7: Menon et al. 2021)
# (v7, 4 Nov) the units head's loss, set by the type loss (train_stream, cfg units_loss). "end_x2" (v6, --recipe): the END
# step's CE doubled and each order's steps averaged; both weigh the stop outcome above the continue outcome of the same
# choice, a class weight (Menon et al. 2021) that moves the optimum to stopping early (bot v pros, units per order: guard
# 1.17 v 4.2, move 1.1 v 3.1, attack_object 1.3 v 5.3). "stop" (v7, --type-loss plain): each step's CE plus a stop/continue
# NLL, both proper scoring rules (the optimum is the players' stop rate, and the count keeps extra weight, as DI-star's
# select_unit_num head 8 v selected_units 4, docs/research/di_star.md:22), summed over the order's steps and divided by the
# batch's steps (DI-star's SL loss: "divided by number of valid entries", di_star.md:20)
# "set" (5 Nov, fix D, docs/V7_REGRESSION.md): the units are a set, decoded with the "any unchosen row" rule (UNIT_ORDERS
# "any"). Welleck et al. 2018's multiset loss: the label set's rows in a random order as the teacher-forced prefix (the query
# reads the prefix's mean, so a step depends on the chosen SET only), each choose-a-unit step's target the uniform
# distribution over the label rows not chosen yet (its CE = the KL to that target plus a constant), the END step's target END,
# and "stop"'s stop/continue NLL on every step; normalised as "stop". Its optimum gives every order of the set the same
# probability, so the set's probability is what the "any" decode draws (the ascending teacher scored one order of m! and
# trained the END step only on ascending prefixes, which play no longer makes)
UNITS_LOSSES = ("end_x2", "stop", "set")
# (5 Nov, fix D) share of training decisions whose history inputs (the previous order's type and gap, each unit's since/ltype)
# are blanked to their "none" values (prev, ltype = T; gap, since = 600 frames, as at a game's start and in type_eval --ablate
# prev,since): input dropout against copying the previous order (de Haan et al. 2019, Wen et al. 2020's copycat; ChauffeurNet's
# past-motion dropout, Bansal et al. 2018; the train/test mismatch of teacher-forced history, Bengio et al. 2015). 0 = off
HIST_DROP = 0.0
# (5 Nov, it09) which history inputs HIST_DROP blanks: "all" (fix D runs 1-2) or "order" = the previous order's type and each
# unit's ltype only, keeping the timing inputs gap and since: runs 1-2 moved the delay head's argmax median from 68 to 11 frames
# (label 78) and played 85 orders/min (pros 29)
HIST_DROP_FIELDS = "all"
PRODUCTION_TYPES = ("queue_unit", "queue_upgrade", "buy_science")     # (it10 split) the types whose allocation hist_split re-reads
SPLIT_TRAIN = ("adapt", "type_head_b", "tmpl_head_b", "upg_head_b")      # (it10 split) the only trainable modules of a hist_split net
# (it10 split2) hist_split_enc: the blanked pass runs through its own trainable COPY of these trunk modules (everything Net._encode
# reads except the fixed Fourier frequencies), initialised from the parent; the real pass keeps the frozen originals. Measured with
# autograd on v7_s3w_last: 6.35 M of its 9.9 M parameters.
TRUNK_MODULES = ("btn_in", "core", "encoder", "ent_in", "ev_emb", "ev_in", "fac_emb", "glob_in", "ltype_emb", "map_down", "map_emb",
                 "map_stem", "p3_in", "player_emb", "prev_emb", "pw_in", "queue_in", "rel_emb", "tmpl_emb", "upgq_emb", "won_emb",
                 "z_cum_in", "zatt_res", "zv_ang", "zv_att", "zv_enc", "zv_in", "zv_map", "zv_out", "zv_pos", "zv_q", "zv_win", "zwin_res")
HIST_DROP_FIELD_CHOICES = ("all", "order", "order+gap")   # (it10) order+gap: previous type, ltype and the previous gap; since kept
# (5 Nov, it09) training-time logit adjustment of the type head (Menon et al. 2021, logit-adjusted loss): TYPE_ADJ[t] is added to
# type t's logit inside the cross-entropy only, so the learned logit ends up lower by about that much and play needs no play-time
# bias (the loss-side form of --move-bias 1.39). None = off
TYPE_ADJ = None
# (5 Nov) the units pointer's rule for which rows a step may pick (unit_decode, unit_teacher): "asc" rows after the last pick
# (training's teacher forcing; play before 5 Nov), "any" any row not picked yet (play opt-in: Policy units_decode,
# refusal_count --units-decode). Measured on held-out pro decisions (docs/V7_REGRESSION.md): v7 units per move 1.47 -> 2.43
# (players 2.23), per attack_object 1.89 -> 4.06 (3.72)
UNIT_ORDERS = ("asc", "any")
UNITS_LOSS = "end_x2"
D4_NAMES = ("x,y", "1-x,y", "x,1-y", "1-x,1-y", "y,x", "1-y,1-x", "y,1-x", "1-y,x")


class MadeCount:
    """(v7) n_t of Z_DIAGNOSIS Q7, one class for training (made_counts) and play (Policy, z_rep v2): per thing (kind 1 a unit
    or building, 2 an upgrade; its vocabulary index) the orders that made it less the cancels of it, counting only orders
    that took effect. Cancels reopen (n drops); sells and losses do not (made, not alive). A cancel of a thing with no count
    left changes nothing. refused(): the game refused the last order, whose change is taken back."""

    def __init__(self):
        self.n, self.last = {}, None

    def order(self, typ: int, tmpl):
        """One order sent: typ, and the thing it makes or cancels (a cancel_construct: its target's template). -> the
        thing's key, or None when the order counts nothing."""
        self.last = None
        if tmpl is None or int(tmpl) < 0:
            return None
        typ = int(typ)
        if typ in MADE_TYPES:
            key, d = (2 if typ == OT["queue_upgrade"] else 1, int(tmpl)), 1
        elif typ in (OT["cancel_construct"], OT["cancel_unit"]):
            key, d = (1, int(tmpl)), -1
        elif typ == OT["cancel_upgrade"]:
            key, d = (2, int(tmpl)), -1
        else:
            return None
        if d < 0 and self.n.get(key, 0) <= 0:
            return None
        self.n[key] = self.n.get(key, 0) + d
        self.last = (key, d)
        return key

    def refused(self):
        if self.last is not None:
            key, d = self.last
            self.n[key] -= d
            self.last = None

    def count(self, key) -> int:
        return self.n.get(key, 0)


def _made_orders(typ: np.ndarray, tmpl: np.ndarray, keep: np.ndarray, uk: np.ndarray, ui: np.ndarray):
    """(v7) The orders MadeCount is shown from a file, in order: (row, type, the thing it makes or cancels) for every order
    that took effect (keep) and makes something or names what it cancels (ui where uk > 0, file_plan_inputs). One loop for
    training's counts (made_counts) and a take-over's counts before its hand-over (file_made_count)."""
    for r in np.nonzero(keep & (np.isin(typ, list(MADE_TYPES)) | (uk > 0)))[0]:
        yield int(r), int(typ[r]), int(ui[r]) if uk[r] > 0 else int(tmpl[r])


def made_counts(typ: np.ndarray, tmpl: np.ndarray, keep: np.ndarray, uk: np.ndarray, ui: np.ndarray, things: list) -> np.ndarray:
    """(v7) MadeCount over a file's orders that took effect (keep: the plan's keep_rows), (n, max(1, len(things))) int16: the
    counts BEFORE each decision, one column per thing (things: sorted (kind, index)). A cancel names what it cancels as
    play's order hook does (ui, file_plan_inputs: a cancel_construct's target template). The class itself runs here, so
    training's counts are play's by construction."""
    col = {tuple(t): i for i, t in enumerate(things)}
    delta = np.zeros((len(typ), max(1, len(things))), np.int16)
    mc = MadeCount()
    for r, t, th in _made_orders(typ, tmpl, keep, uk, ui):
        key = mc.order(t, th)
        if key is not None:
            delta[r, col[key]] = mc.last[1]
    return (np.cumsum(delta, 0) - delta).astype(np.int16)


def file_made_count(d, before_frame: int) -> "MadeCount":
    """(v7, take-over) MadeCount after a file's orders before a frame: the counts training shows the file's first decision at
    or after it (plan_v7's mc: the same keep_rows and loop, _made_orders), for a bot that takes the seat over there."""
    typ, tm = d["type"].astype(np.int64), d["tmpl"].astype(np.int64)
    keep, _ = keep_rows(d, typ, upgrades=True)
    uk, ui = file_plan_inputs(d, len(typ))
    fr = d["frame"].astype(np.int64)
    mc = MadeCount()
    for r, t, th in _made_orders(typ, tm, keep, uk, ui):
        if fr[r] < before_frame:
            mc.order(t, th)
    mc.last = None
    return mc


def plan_v7(d, n_tmpl: int, n_upg: int) -> dict:
    """(v7) One game's plan with v2's per-entry fields, from its file alone: the one function behind plans_v7.npz and the v7
    training z, as plan_z is for plans_net.npz. bo, cum, undone: plan_z(d, "net") exactly. Per entry e (the first N_BO made
    orders that took effect and that no later cancel took back, in order): zv_op (1 construct, 2 train, 3 upgrade; 0 empty),
    zv_idx (vocabulary index), zv_t (the order's time, s), zv_xy (a construct's place, map fractions), zv_ang (its rotation,
    rad), zv_cost (the engine's button cost of the thing, npz btn_cost), zv_rank (the k-th of its thing among the entries),
    zv_has (which of time, place, rotation, cost it has), zv_col (its column in `things`: every thing the player made,
    cancelled ones too, the MadeCount columns). Per decision: mc (made_counts) and now (s)."""
    typ, tm = d["type"].astype(np.int64), d["tmpl"].astype(np.int64)
    n = len(typ)
    keep, _ = keep_rows(d, typ, upgrades=True)
    uk, ui = file_plan_inputs(d, n)
    undone = cancelled_rows(typ, tm, keep, uk, ui)
    bo, cum = plan_of(typ, tm, keep, n_tmpl, n_upg, undone=undone)
    made = keep & np.isin(typ, list(MADE_TYPES)) & (tm >= 0)
    kind = np.where(typ == OT["queue_upgrade"], 2, 1)
    things = sorted({(int(k), int(i)) for k, i in zip(kind[made], tm[made])})
    col = {t: j for j, t in enumerate(things)}
    rows = np.nonzero(made & ~undone)[0][:N_BO]
    k = len(rows)
    rank, seen = np.zeros(k, np.int64), {}
    for j, r in enumerate(rows):
        key = (int(kind[r]), int(tm[r]))
        rank[j] = seen.get(key, 0)
        seen[key] = rank[j] + 1
    fr = d["frame"].astype(np.float64)
    x, y, ang = clamp_points(d["x"]), clamp_points(d["y"]), d["angle"].astype(np.float32)   # places as the labels (d4297d4)
    z = {"zv_op": np.zeros(N_BO, np.int8), "zv_idx": np.zeros(N_BO, np.int16), "zv_t": np.zeros(N_BO, np.float32),
         "zv_xy": np.full((N_BO, 2), -1.0, np.float32), "zv_ang": np.zeros(N_BO, np.float32), "zv_cost": np.zeros(N_BO, np.float32),
         "zv_rank": np.zeros(N_BO, np.int16), "zv_has": np.zeros((N_BO, 4), bool), "zv_col": np.full(N_BO, -1, np.int16)}
    op = np.array([ZV_OP[int(typ[r])] for r in rows], np.int8)
    pt = (op == 1) & (x[rows] > -0.5)                      # a construct with its place (has_point)
    z["zv_op"][:k], z["zv_idx"][:k], z["zv_t"][:k] = op, tm[rows], fr[rows] / 60.0
    z["zv_xy"][:k] = np.where(pt[:, None], np.stack([x[rows], y[rows]], 1), -1.0)
    z["zv_ang"][:k] = np.where(pt, ang[rows], 0.0)
    z["zv_rank"][:k] = rank
    z["zv_col"][:k] = [col[(int(kind[r]), int(tm[r]))] for r in rows]
    z["zv_has"][:k, 0], z["zv_has"][:k, 1], z["zv_has"][:k, 2] = True, pt, pt
    if "btn_idx" in d.files and "btn_cost" in d.files:
        bi, bk, bc = d["btn_idx"], d["btn_kind"], d["btn_cost"]
        for j, r in enumerate(rows):
            hit = (bi[r] == tm[r]) & (bk[r] == (1 if typ[r] == OT["queue_upgrade"] else 0))
            if hit.any():
                z["zv_cost"][j], z["zv_has"][j, 3] = float(bc[r][hit][0]), True
    mc = made_counts(typ, tm, keep, uk, ui, things)
    return {"bo": bo, "cum": cum, "undone": undone, **z, "things": np.asarray(things, np.int64).reshape(-1, 2), "mc": mc,
            "now": (fr / 60.0).astype(np.float32)}


def zv_empty() -> dict:
    """(v7) A v2 plan with no entries (play without a plan: z_on 0)."""
    return {"zv_op": np.zeros(N_BO, np.int8), "zv_idx": np.zeros(N_BO, np.int16), "zv_t": np.zeros(N_BO, np.float32),
            "zv_xy": np.full((N_BO, 2), -1.0, np.float32), "zv_ang": np.zeros(N_BO, np.float32), "zv_cost": np.zeros(N_BO, np.float32),
            "zv_rank": np.zeros(N_BO, np.int16), "zv_has": np.zeros((N_BO, 4), bool), "zv_col": np.full(N_BO, -1, np.int16)}


def spawn_of(ent) -> np.ndarray:
    """(v7) Where a player starts: the mean (x, y) of its own structures (relation 0) in one entity table: a file's first
    decision (file_spawn), play's first observation. -> (x, y, has) float32; has 0 without one."""
    e = np.asarray(ent, np.float32)
    if not len(e):
        return np.zeros(3, np.float32)
    own = (e[:, E("relation")] == 0) & (e[:, E("structure")] > 0.5)
    if not own.any():
        return np.zeros(3, np.float32)
    s = e[own][:, [E("x"), E("y")]].mean(0)
    return np.array([s[0], s[1], 1.0], np.float32)


def file_spawn(d) -> np.ndarray:
    n0 = int(d["ent_n"][0]) if len(d["ent_n"]) else 0
    return spawn_of(d["ent"][:n0])


def d4(g: int, xy) -> np.ndarray:
    """(v7) Map g of the square's symmetry group (D4_NAMES) on points (..., 2) in map fractions."""
    p = np.asarray(xy, np.float64)
    a, b = (p[..., 0], p[..., 1]) if g < 4 else (p[..., 1], p[..., 0])
    if g in (1, 3, 5, 7):
        a = 1.0 - a
    if g in (2, 3, 5, 6):
        b = 1.0 - b
    return np.stack([a, b], -1)


def d4_pick(src, dst, g_map: int = -1, r: float = 0.1) -> int:
    """(v7) The map that takes a plan made from start src into a game started at dst: none (0) when they are one start, the
    map's own symmetry (g_map, measured by plan_library_v7) when it takes src to within r of dst, else the nearest of the 8.
    Rotations stay as they are: measured 4 Nov on the 6 most-built templates, the players' rotation histograms of the two
    starts agree best untransformed (3 oils: identity 4 of 6; survival 3 of 6)."""
    s, t = np.asarray(src, np.float64)[:2], np.asarray(dst, np.float64)[:2]
    dist = [float(np.linalg.norm(d4(g, s) - t)) for g in range(8)]
    if dist[0] <= r:
        return 0
    if g_map is not None and 0 <= int(g_map) < 8 and dist[int(g_map)] <= r:
        return int(g_map)
    return int(np.argmin(dist))


def d4_plan(zv_xy: np.ndarray, has_xy: np.ndarray, g: int) -> np.ndarray:
    out = np.array(zv_xy, np.float32, copy=True)
    h = np.asarray(has_xy, bool)
    if g and h.any():
        out[h] = d4(g, out[h]).astype(np.float32)
    return out


def map_symmetry(spawns: np.ndarray, places: list, r: float = 0.1) -> int:
    """(v7) One map's symmetry from its games, measured: the two largest start clusters (within r) A and B, and of the maps
    that take A's centre to within r of B's, the one whose image of A's construct places lies nearest B's (the mean nearest
    distance both ways, a chamfer). spawns (n, 2), places: per game its construct places (k, 2). -1 with one start only."""
    sp = np.asarray(spawns, np.float64).reshape(-1, 2)
    if len(sp) < 2:
        return -1
    lab, cen = np.full(len(sp), -1), []
    for i in range(len(sp)):
        if lab[i] < 0:
            near = (np.linalg.norm(sp - sp[i], axis=1) <= r) & (lab < 0)
            lab[near] = len(cen)
            cen.append(sp[near].mean(0))
    big = np.argsort(-np.bincount(lab))[:2]
    if len(big) < 2:
        return -1
    A, B = cen[big[0]], cen[big[1]]
    pa = [p for p, l in zip(places, lab) if l == big[0] and len(p)]
    pb = [p for p, l in zip(places, lab) if l == big[1] and len(p)]
    ok = [g for g in range(1, 8) if np.linalg.norm(d4(g, A) - B) <= r]
    if not pa or not pb or not ok:
        return int(np.argmin([np.linalg.norm(d4(g, A) - B) for g in range(8)]))
    rng = np.random.default_rng(0)
    qa, qb = np.concatenate(pa), np.concatenate(pb)
    qa, qb = qa[rng.permutation(len(qa))[:2000]], qb[rng.permutation(len(qb))[:2000]]

    def chamfer(u, v):
        dd = np.linalg.norm(u[:, None] - v[None], axis=-1)
        return float(dd.min(1).mean() + dd.min(0).mean())
    return int(min(ok, key=lambda g: chamfer(d4(g, qa), qb)))


def plan_done(rank, col, mc, real):
    """(v7) Z_DIAGNOSIS Q7's done: an entry is done when it is among the first n_t of its thing, rank < the count of its
    column (mc: MadeCount's counts, made_counts); col -1 (a thing this player never made): never done. torch (B, N) or
    numpy, (N,) with mc (U,) or (B, N) with mc (B, U)."""
    if torch.is_tensor(rank):
        c = col.long()
        cnt = torch.where(c >= 0, mc.long().gather(1, c.clamp(min=0)), torch.zeros_like(c))
        return real.bool() & (rank.long() < cnt)
    c, m = np.asarray(col, np.int64), np.asarray(mc, np.int64)
    at = np.clip(c, 0, None)
    got = np.take_along_axis(m, at, -1) if m.ndim == 2 else m[at]
    return np.asarray(real, bool) & (np.asarray(rank, np.int64) < np.where(c >= 0, got, 0))


def done_from_counts(op, idx, rank, count) -> np.ndarray:
    """(v7, play) plan_done from MadeCount's counts by thing (count: (kind, index) -> n), the same rule as training's
    plan_done over the columns of the file's things."""
    op, idx, rank = np.asarray(op), np.asarray(idx), np.asarray(rank)
    out = np.zeros(len(op), bool)
    for e in np.nonzero(op > 0)[0]:
        out[e] = int(rank[e]) < count((2 if op[e] == 3 else 1, int(idx[e])))
    return out


def first_units(bo: torch.Tensor, n: int = N_AS) -> torch.Tensor:
    """(v7, z_rep alphastar) AlphaStar's build order from a plan's bo (B, N, 2): its first n units and buildings (kind 1) in
    order, upgrades left out ("the first 20 constructed buildings/units", alphastar.md:17), zero-padded -> (B, n, 2)."""
    B, N, _ = bo.shape
    is_u = bo[..., 0] == 1
    pos = torch.where(is_u, is_u.long().cumsum(1) - 1, torch.full_like(bo[..., 0], n).long()).clamp(max=n)
    out = torch.zeros(B, n + 1, 2, dtype=bo.dtype, device=bo.device)
    out.scatter_(1, pos[..., None].expand(B, N, 2), bo)
    return out[:, :n]


def first_units_np(bo: np.ndarray, n: int = N_AS) -> np.ndarray:
    """first_units of one plan, in numpy (the tests' reference)."""
    b = np.asarray(bo)
    u = b[b[:, 0] == 1][:n]
    out = np.zeros((n, 2), b.dtype)
    out[:len(u)] = u
    return out


def check_v7(args) -> None:
    """(v7) The flags each plan representation takes, before anything loads."""
    z_rep = getattr(args, "z_rep", "fixed")
    extra = {k: getattr(args, k, 0) or 0 for k in ("borrow_p", "done_jitter", "field_drop")}
    if z_rep not in Z_REPS:
        raise SystemExit(f"--z-rep {z_rep!r}: one of {Z_REPS}")
    if z_rep != "v2" and any(extra.values()):
        raise SystemExit(f"--borrow-p / --done-jitter / --field-drop are z_rep v2's training (Z_DIAGNOSIS 5): {extra}")
    if z_rep == "fixed":
        return
    if not (args.v3 and args.memory and args.stream):
        raise SystemExit(f"--z-rep {z_rep} needs --v3 --memory --stream (the v7 trainer)")
    if args.plan_rule != "net" or args.fixed_z:
        raise SystemExit(f"--z-rep {z_rep} reads the net plan with no pointer: --plan-rule net, without --fixed-z")
    if z_rep == "alphastar" and args.z_keep:
        raise SystemExit("--z-rep alphastar is AlphaStar's z: one joint drop (--z-drop 0.1, alphastar.md:17), not DI-star's --z-keep")
    if z_rep == "v2" and extra["borrow_p"] > 0 and not getattr(args, "plans_v7", ""):
        raise SystemExit("--borrow-p needs the v7 plan library: --plans-v7 <plans_v7.npz> (python -m bot.imitate plans-v7)")


_DEV_CONST = {}


def dev_const(name: str, values, device, dtype=torch.long) -> torch.Tensor:
    """(5 Nov, perf) A constant tensor made once per device and kept. torch.tensor(list, device="cuda") is a blocking copy
    from pageable memory (a host sync that drains the GPU queue); the training step made about 15 of them per micro-batch,
    and a CUDA graph cannot capture one at all. name keys the values: one name, one fixed set of values."""
    key = (name, str(device), dtype)
    t = _DEV_CONST.get(key)
    if t is None:
        t = _DEV_CONST[key] = torch.tensor(list(values), dtype=dtype, device=device)
    return t


def to_dev(x: torch.Tensor, device) -> torch.Tensor:
    """(5 Nov, perf) x on the device without a host sync: a CPU tensor goes over from pinned memory with non_blocking (the
    caching host allocator keeps the pinned block until the copy is done); anything else is x.to(device)."""
    device = torch.device(device)
    if device.type == "cuda" and x.device.type == "cpu":
        return x.pin_memory().to(device, non_blocking=True)
    return x.to(device)


def encoder_recompute(enc: nn.TransformerEncoder, src: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
    """(5 Nov, memory) enc(src, src_key_padding_mask=key_padding_mask) with each layer's activations recomputed in the backward
    (torch.utils.checkpoint, non-reentrant) instead of kept. The same arithmetic as nn.TransformerEncoder.forward on the training
    path (torch 2.11: the mask made float by F._canonical_mask, every layer called with src_mask None and is_causal False, then the
    final norm if any); the layers have no dropout (checked), so there is no RNG state to replay. Measured on the S1b micro-batch
    (80 rows, bf16): the step's activations at 512 entity rows 2273 -> 814 MB for +11% time, at 256 rows 1429 -> 699 MB for +3.5%,
    gradients equal; the location head's recompute saved nothing (kept as it is)."""
    from torch.utils.checkpoint import checkpoint
    if any(isinstance(m, nn.Dropout) and m.p > 0 for m in enc.modules()):
        raise ValueError("encoder_recompute: a dropout layer in the encoder would need its RNG state replayed")
    kpm = F._canonical_mask(mask=key_padding_mask, mask_name="src_key_padding_mask", other_type=None, other_name="mask",
                            target_type=src.dtype)
    out = src
    for mod in enc.layers:
        out = checkpoint(mod, out, None, kpm, False, use_reentrant=False, preserve_rng_state=False)
    if enc.norm is not None:
        out = enc.norm(out)
    return out


def mem_probe(device=None) -> dict:
    """(5 Nov, perf) Where this process's commit goes, in MB: private bytes (Windows commit charge), the CUDA caching allocator's
    segments by owner (the default stream's cache, each side stream's, each CUDA graph pool's), and the pinned host cache."""
    out = {}
    try:
        import psutil
        out["private"] = round(psutil.Process().memory_info().private / 2 ** 20)
    except Exception:
        pass
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        out["reserved"] = round(torch.cuda.memory_reserved(device) / 2 ** 20)
        out["allocated"] = round(torch.cuda.memory_allocated(device) / 2 ** 20)
        by = {}
        for s in torch.cuda.memory_snapshot():
            pid = tuple(s.get("segment_pool_id") or (0, 0))
            k = f"graph_pool{pid}" if pid != (0, 0) else f"stream{s.get('stream', 0)}"
            by[k] = by.get(k, 0) + int(s["total_size"])
        out["segments"] = {k: round(v / 2 ** 20) for k, v in sorted(by.items(), key=lambda kv: -kv[1])}
        try:
            out["pinned"] = round(torch.cuda.host_memory_stats().get("allocated_bytes.current", 0) / 2 ** 20)
        except Exception:
            pass
    return out


def type_table(name: str, types, device) -> torch.Tensor:
    """(5 Nov, perf) (T,) bool on the device: True at the order types in `types`. table[typ] is torch.isin(typ, types) for
    every order type, in one gather and with no host sync."""
    key = ("tbl:" + name, str(device), torch.bool)
    t = _DEV_CONST.get(key)
    if t is None:
        m = torch.zeros(T, dtype=torch.bool)
        m[sorted(types)] = True
        t = _DEV_CONST[key] = m.to(device)
    return t


def symlog(x):
    return torch.sign(x) * torch.log1p(x.abs())


# The encoder is pre-norm with no final norm, so a token's size is unbounded. An input the model never saw (a queue of 13+ of
# one template, an aircraft worker heading for the map edge) sends one token to 3-10x its usual size, and the point head
# (logits ~1e3 wide) turns that into hundreds of nats between two nets that agree everywhere else (31 Oct). A token's size is
# capped at the 99.9th percentile of 10000 top-player decisions (global token 51, entity token 71): it touches 0.2% of theirs
TOKEN_NORM_G, TOKEN_NORM_E = 52.0, 70.0


DELAY_MAX = 600             # delay_fine: frames 0..600 (10 s), one class each


def delay_class(net, frames: torch.Tensor) -> torch.Tensor:
    """The act-next target class for this net: the exact frame count (delay_fine) or the coarse bin."""
    if getattr(net, "delay_fine", False):
        return frames.clamp(0, DELAY_MAX).long()
    return delay_bin(frames)


def delay_frames(net, cls: int) -> int:
    """Frames to wait for a sampled act-next class."""
    return int(cls) if getattr(net, "delay_fine", False) else int(DELAY_BINS[cls])


def delay_bin(frames: torch.Tensor) -> torch.Tensor:
    return (torch.bucketize(frames.clamp(0, 600), DELAY_BINS.to(frames.device), right=True) - 1).clamp(0, len(DELAY_BINS) - 1)


# ---------------------------------------------------------------- data

def history_arrays(d, keep: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """History's features for a whole extracted game at once (vectorised; `python -m bot.imitate check-history`
    shows it equals the per-decision History loop). Returns, per entity row of every decision: frames since that
    object was last ordered (600 = never) and that order's type (T = none); and per decision the counts of each
    order type given before it.
    keep (3 Nov parity fix, HIST_KEPT): only these decisions are orders the History records, the label set training
    samples (keep_rows minus collapsed repeats). The bot's own History holds only its own orders that took effect, which
    are by construction label-set orders; with keep=None every pro click counts (refused, no-effect and repeated
    clicks too: 86% of kept rows had other counts than play, docs/PARITY_3NOV.md B2). Features are still given for
    every row."""
    fr = d["frame"].astype(np.int64)
    typ = d["type"].astype(np.int64)
    n_rows = d["ent_n"].astype(np.int64)
    off = np.concatenate([[0], np.cumsum(n_rows)])
    ids = d["ids"].astype(np.int64)
    n = len(typ)
    rec = np.ones(n, bool) if keep is None else np.asarray(keep, bool)
    # events: (decision j, object id) for every unit an order moved
    us = units_of(d)
    ev_dec, ev_id = [], []
    for j in range(n):
        if not rec[j]:
            continue
        u = us[j][(us[j] >= 0) & (us[j] < n_rows[j])]
        if len(u):
            ev_dec.append(np.full(len(u), j))
            ev_id.append(ids[off[j] + u])
    row_dec = np.repeat(np.arange(n), n_rows)
    since = np.full(len(ids), 600.0, np.float32)
    ltype = np.full(len(ids), T, np.uint8)
    if ev_dec:
        ev_dec, ev_id = np.concatenate(ev_dec), np.concatenate(ev_id)
        key = ev_id * (n + 1) + ev_dec                     # events sorted by object, then decision
        order = np.argsort(key, kind="stable")
        key, ev_dec_s = key[order], ev_dec[order]
        # the latest event for this object strictly before decision i (a later event in the same decision wins,
        # as History.record overwrites)
        q = ids * (n + 1) + row_dec - 1
        pos = np.searchsorted(key, q, side="right") - 1
        ok = (pos >= 0) & (ids > 0)
        ok[ok] &= (key[pos[ok]] // (n + 1)) == ids[ok]
        j = ev_dec_s[pos[ok]]
        since[ok] = np.minimum(600, fr[row_dec[ok]] - fr[j]).astype(np.float32)
        ltype[ok] = typ[j].astype(np.uint8)
    onehot = np.zeros((n, T), np.float32)
    onehot[np.arange(n), typ] = rec
    counts = np.concatenate([np.zeros((1, T), np.float32), np.cumsum(onehot, 0)[:-1]])
    return since, ltype, counts


def obs_env(model_path: str) -> dict:
    """The environment a trainer process needs to give this model the view it was trained on: models from before
    28 Oct never saw supply sources or fogged neutral buildings (their entity fields stop before 'supply')."""
    # (30 Oct) live play lists things the bot can make but can't pay for yet, so it can choose the unit it wants and
    # wait for the money (the order masks stay as in training; WarRoomObs.cpp listUnaffordable)
    play = {"WARROOM_LEGAL": "1"}       # (31 Oct) the engine adds its UI-legality block (WarRoomLegal.cpp); older exes ignore it
    _ = {}       # (30 Oct) WARROOM_BUILDABLE_UNAFFORDABLE reverted: the bot chose a $2,500 Strategy Center at $1,800, the
                    # game refused it, and it never got built (duct tape). Waiting has to be learned instead.
    try:
        cfg = torch.load(model_path, map_location="cpu", weights_only=False)["cfg"]
    except Exception:
        return play
    cont = cfg.get("cont") or CONT_V1
    if cfg.get("btn"):
        play["WARROOM_BUTTON_STATE"] = "1"     # (3 Nov) a --btn model reads the engine's button line (exe e1x; observation_batch)
    return {**play, **({"WARROOM_OBS_V1": "1"} if S.ENTITY.index("supply") not in cont else {})}


def held_out(gid: str) -> bool:
    """A fixed 5% of games, by id: the same games are held out however the data is chunked."""
    import zlib
    return zlib.crc32(gid.encode()) % 20 == 0


class History:
    """The player's own past orders, which the observation can't show (a rally point already set, a unit just
    sent): per object, how long since it was last ordered and with what; per game, how many orders of each type.
    Built the same way from a replay's decisions and from the bot's own live orders."""

    def __init__(self):
        self.last: dict[int, tuple[int, int]] = {}
        self.counts = np.zeros(T, np.float32)

    def features(self, ids, frame: int):
        got = [self.last.get(int(i)) for i in ids]
        since = np.array([min(600, frame - g[0]) if g else 600 for g in got], np.float32)
        ltype = np.array([g[1] if g else T for g in got], np.uint8)
        return since, ltype, self.counts.copy()

    def record(self, frame: int, typ: int, ids):
        """-> an undo token: an order the game then refused is not one of the player's orders (training's label set
        drops refused rows), so the caller takes it back with undo(token)."""
        tok = (int(typ), [(int(i), self.last.get(int(i))) for i in ids])
        for i in ids:
            self.last[int(i)] = (frame, typ)
        self.counts[typ] += 1
        return tok

    def undo(self, tok):
        typ, before = tok
        for i, g in reversed(before):
            if g is None:
                self.last.pop(i, None)
            else:
                self.last[i] = g
        self.counts[typ] -= 1


def arg_index(typ: np.ndarray, power: np.ndarray, guard: bool = False) -> np.ndarray:
    """The arg head's class for each order (-1 none): power, science or weapon slot, each in its own range; with guard (a
    guard_arg model's data, GUARD_ARG) also a guard's mode (ARG_GUARD + mode)."""
    typ, power = np.asarray(typ), np.asarray(power)
    out = np.full(typ.shape, -1, np.int64)
    groups = ((POWERS, ARG_POWER), (SCIENCE, ARG_SCIENCE), (WEAPON_SLOT, ARG_SLOT)) + (((GUARD, ARG_GUARD),) if guard else ())
    for group, base in groups:
        m = np.isin(typ, sorted(group)) & (power >= 0)
        if group is GUARD:
            m &= power < N_GUARD
        out[m] = base + power[m]
    return out


def arg_power(typ: int, arg: int) -> int:
    """arg_index's inverse for one order: the Order.power the arg class sends (-1 none)."""
    if arg < 0:
        return -1
    for group, base in ((POWERS, ARG_POWER), (SCIENCE, ARG_SCIENCE), (WEAPON_SLOT, ARG_SLOT), (GUARD, ARG_GUARD)):
        if typ in group:
            return arg - base
    return -1


def net_n_arg(net) -> int:
    """The arg head's classes: N_ARG, and the guard modes for a guard_arg model."""
    return N_ARG + (N_GUARD if getattr(net, "guard_arg", False) else 0)


def arg_types_of(net) -> set:
    """The order types whose argument the model draws."""
    return ARG_TYPES | GUARD if getattr(net, "guard_arg", False) else ARG_TYPES


_GUARD_ROWS = None


def guard_rows() -> dict:
    """{mode: template rows} of the limited guard modes (upgrade_rules.json "guard_buttons", bot/upgrade_rules.py: the objects
    whose command set holds that mode's button, read from the game's INI)."""
    global _GUARD_ROWS
    if _GUARD_ROWS is None:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "upgrade_rules.json"), encoding="utf-8") as f:
            gb = json.load(f).get("guard_buttons")
        if gb is None:
            raise RuntimeError("bot/upgrade_rules.json has no guard_buttons: python -m bot.upgrade_rules --guard-buttons")
        _GUARD_ROWS = {int(m): sorted(int(r) for r in v) for m, v in gb.items()}
    return _GUARD_ROWS


def batch_templates(b: dict) -> torch.Tensor:
    """(B, L) long: each entity row's template (the v3 etmpl, else the entity's template column)."""
    if "etmpl" in b:
        return b["etmpl"].long()
    return torch.round(b["ent"][..., E("template")].float()).long()


def guard_mode_rows(b: dict, mode: int) -> torch.Tensor:
    """(B, L) bool: the orderable rows that may take a guard of this mode: any (mode 0, the guard hotkey), else those whose
    template has the mode's button (guard_rows)."""
    um = b["umask"].bool()
    if mode == 0:
        return um
    rows = guard_rows().get(mode, [])
    if not rows:
        return torch.zeros_like(um)
    return um & torch.isin(batch_templates(b), dev_const(f"guard_rows_{mode}", rows, um.device))


def arg_allowed(b: dict, typ: torch.Tensor, n_arg: int = N_ARG) -> torch.Tensor:
    """What the arg head may pick for each order: powers the player owns, sciences they can buy now, any weapon slot; for a
    guard_arg model (n_arg > N_ARG) the normal guard always and a limited mode when some orderable row has its button (the
    mode is drawn before the units, as a human picks the button before the click: the units are then those rows)."""
    B = typ.shape[0]
    a = torch.zeros(B, n_arg, dtype=torch.bool, device=typ.device)
    is_p = torch.isin(typ, dev_const("POWERS", sorted(POWERS), typ.device))         # (5 Nov) dev_const: no host sync
    is_s = torch.isin(typ, dev_const("SCIENCE", sorted(SCIENCE), typ.device))
    is_w = torch.isin(typ, dev_const("WEAPON_SLOT", sorted(WEAPON_SLOT), typ.device))
    a[:, ARG_POWER:ARG_SCIENCE] = (b["powers"] >= 0) & is_p[:, None]
    a[:, ARG_SCIENCE:ARG_SLOT] = (b["sciences"] > 0) & is_s[:, None]
    a[:, ARG_SLOT:N_ARG] = is_w[:, None]
    if n_arg > N_ARG:
        is_g = torch.isin(typ, dev_const("GUARD", sorted(GUARD), typ.device))
        for mode in range(N_GUARD):
            a[:, ARG_GUARD + mode] = is_g & (guard_mode_rows(b, mode).any(1) if mode else True)
    return a


# entity-target orders whose dispatcher case takes a target row naming an object and nothing else of it (WarRoomActions.cpp)
TARGET_NEEDS_ID = {OT[t] for t in ("enter", "dock", "repair", "guard_object", "resume_construction", "get_repaired",
                                   "combat_drop_object")}
# orders a building ignores unless it can fire (stop, force-fire): the game carries them out for mobile units only
STRUCTURE_IGNORED = {OT[t] for t in ("move", "attack_move", "guard_position", "stop", "scatter", "waypoint",
                                     "force_attack_ground", "force_attack_object")}
# which rows each order's dispatcher takes (WarRoomActions.cpp, the unitsOf(me, slot, o, mobileOnly, armedOk) call of each
# case): a unit inside something never; a structure not when mobileOnly, unless armedOk and it can attack.  Orders
# missing here take no unit rows (powers, construct, queue_*: they have their own checks)
UNITS_OF = {OT[t]: (True, False) for t in ("move", "attack_move", "guard_position", "weapon_at_object",
                                           "combat_drop_object", "combat_drop_location")}
UNITS_OF |= {OT[t]: (True, True) for t in ("stop", "switch_weapon", "weapon_at_location", "mine_clearing", "waypoint",
                                           "enter", "dock", "guard_object", "resume_construction", "get_repaired",
                                           "force_attack_object", "create_formation", "internet_hack", "weapon")}
UNITS_OF |= {OT[t]: (False, True) for t in ("repair", "force_attack_ground", "overcharge", "attack_object", "scatter",
                                            "sell", "evacuate")}


def units_of(d) -> np.ndarray:
    """The order's unit rows. Files extracted before 30 Oct left an upgrade bought for the selection (no object in the
    message: a Scout Drone for three Humvees) with no units; its units are that selection (stored as `sel`), as the
    extractor now labels it (extract.label) and as the game applies it (AIGroup::queueUpgrade). The same for a power
    fired from the selection (source 0 in the message): with no units the bot could only fire the most ready source."""
    units = d["units"].astype(np.int64)
    if "sel" not in d.files:
        return units
    typ = d["type"]
    empty = np.isin(typ, [OT["queue_upgrade"], OT["power"], OT["power_at_object"], OT["power_at_location"]]) \
        & (units < 0).all(1) & (d["sel_n"] > 0)
    if empty.any():
        units = units.copy()
        so = np.concatenate([[0], np.cumsum(d["sel_n"])])
        for i in np.nonzero(empty)[0]:
            sel = d["sel"][so[i]:so[i + 1]][:S.MAX_UNITS]
            units[i, :len(sel)] = sel
    return units


def unit_mask_of(d) -> np.ndarray:
    """The entity rows that can take orders. Data extracted before 30 Oct left out unfinished buildings (the engine's
    mask asked for "finished"), so a rally point set on a building still going up, or a cancel, was impossible for the
    bot; the engine now includes them (WarRoomObs.cpp), and older files get the same rule here: own structures under
    construction (built < 1) are orderable. (A building sold while still going up is the one case this marks wrongly:
    the game makes sold buildings unselectable.)"""
    um = d["unit_mask"].astype(bool)
    ent = d["ent"]
    unfinished = (np.rint(ent[:, E("relation")].astype(np.float32)) == 0) & (ent[:, E("built")].astype(np.float32) < 1)         & (ent[:, E("structure")].astype(np.float32) > 0.5)
    return um | unfinished


# ---- (3 Nov) the player's view: one rule, one function each for a file (training) and a live observation (play)
def view_keep(ent) -> np.ndarray:
    """Per entity row: True for what a player's screen shows. The engine's observation also carries its own memory of mobile
    things it saw before they went under fog (WarRoomObs.cpp: g_memory rows, enemy units kept UNIT_MEMORY_FRAMES = 30 s;
    neutralFogged, which lists mobile neutrals too), but the game draws under fog only a snapshot of immobile things
    (PartitionManager.cpp 2304-2305 "we only snapshot things that are immobile"; 1676: an enemy unit is shrouded unless it is
    immobile and was seen; 1669-1671: a moving neutral is not drawn in fog). So a row that is a ghost and not a structure is
    not on the player's screen. Own rows are never ghosts and come first, so own row numbers never move."""
    e = np.asarray(ent)
    return ~((e[:, E("ghost")].astype(np.float32) > 0.5) & (e[:, E("structure")].astype(np.float32) < 0.5))


def _row_map(keep: np.ndarray, ent_n: np.ndarray):
    """Packed rows (decision after decision) and which to keep -> (rows kept per decision, each packed row's number among
    its decision's kept rows (-1: dropped), the decisions' offsets into the packed rows)."""
    ent_n = np.asarray(ent_n, np.int64)
    off = np.concatenate([[0], np.cumsum(ent_n)])
    cum = np.concatenate([[0], np.cumsum(np.asarray(keep, bool), dtype=np.int64)])
    new_n = cum[off[1:]] - cum[off[:-1]]
    dec = np.repeat(np.arange(len(ent_n)), ent_n)
    local = cum[1:] - 1 - cum[off[:-1]][dec]
    return new_n, np.where(keep, local, -1), off


def _remap(ptr, new: np.ndarray, off: np.ndarray, ent_n: np.ndarray) -> np.ndarray:
    """Row pointers per decision (first axis: the decision) -> the same rows' numbers after the view; a pointer at a dropped
    row -> -1; anything outside 0..ent_n-1 (padding, -1) stays as it was. Same dtype as given."""
    p = np.asarray(ptr)
    q = p.astype(np.int64)
    sh = (-1,) + (1,) * (q.ndim - 1)
    ok = (q >= 0) & (q < np.asarray(ent_n, np.int64).reshape(sh))
    if not ok.any():
        return p
    g = np.where(ok, q + off[:-1].reshape(sh), 0)
    return np.where(ok, new[g], q).astype(p.dtype)


class _Cached:
    """(5 Nov) np.load's NpzFile with each array read once: NpzFile decompresses the whole array on every d[k], and a file's parts
    read the same arrays many times (keep_rows, repeat_rows, plan_v7: 49% of the chunk loader's time in fineD_smoke4, the loader
    thread holding the GIL while the GPU idled at 21-39%). The arrays are read-only, so a caller that wrote into one fails loudly
    instead of changing what the next reader gets."""

    def __init__(self, npz):
        self._npz, self._got = npz, {}
        self.files = list(npz.files)

    def __getitem__(self, k):
        a = self._got.get(k)
        if a is None:
            a = self._npz[k]
            if isinstance(a, np.ndarray):
                a.setflags(write=False)
            self._got[k] = a
        return a

    def __contains__(self, k):
        return k in self.files


class _Viewed:
    """An extracted file with some arrays replaced (view_file); read like np.load's NpzFile (d[k], d.files, k in d)."""

    def __init__(self, base, over: dict):
        self._base, self._over = base, over
        self.files = list(base.files)

    def __getitem__(self, k):
        return self._over[k] if k in self._over else self._base[k]

    def __contains__(self, k):
        return k in self._over or k in self.files


def view_file(d):
    """An extracted file as the player saw it (view_keep): every per-row array cut to the kept rows, every row pointer
    (units, target, sel, buildable_by, the queue's producer row) renumbered, scalars' ghost count recounted over the kept
    rows (the engine counts its enemy memory rows: S_GHOSTS == count(ghost & relation 2) on every decision of 4 files).
    -> (the viewed file, per decision True where a label (the order's units or target) pointed at a dropped row: training
    leaves those decisions out and counts them). The same rule as view_observation, which play uses."""
    n = len(d["type"])
    keep = view_keep(d["ent"])
    if keep.all():
        return d, np.zeros(n, bool)
    ent_n = d["ent_n"].astype(np.int64)
    new_n, new, off = _row_map(keep, ent_n)
    over = {k: d[k][keep] for k in ("ent", "ids", "unit_mask", "ent_tmpl") if k in d.files}
    over["ent_n"] = new_n.astype(d["ent_n"].dtype)
    units0, target0 = units_of(d), d["target"].astype(np.int64)
    sh = ent_n[:, None]
    u_in = (units0 >= 0) & (units0 < sh)
    hit = (u_in & ~keep[np.where(u_in, units0 + off[:-1, None], 0)]).any(1)
    t_in = (target0 >= 0) & (target0 < ent_n)
    hit |= t_in & ~keep[np.where(t_in, target0 + off[:-1], 0)]
    u = _remap(d["units"], new, off, ent_n)
    lost = (u < 0) & (np.asarray(d["units"]) >= 0)
    if lost.any():                       # the kept units first, then the padding, as extraction writes them
        r = np.nonzero(lost.any(1))[0]
        u = u.copy()
        u[r] = np.take_along_axis(u[r], np.argsort(u[r] < 0, axis=1, kind="stable"), 1)
    over["units"] = u
    over["target"] = _remap(d["target"], new, off, ent_n)
    if "sel" in d.files:
        sel, sel_n = d["sel"], d["sel_n"].astype(np.int64)
        sdec = np.repeat(np.arange(n), sel_n)
        s = sel.astype(np.int64)
        ok = (s >= 0) & (s < ent_n[sdec])
        s2 = np.where(ok, new[np.where(ok, s + off[:-1][sdec], 0)], s)
        stay = ~ok | (s2 >= 0)
        over["sel"] = s2[stay].astype(sel.dtype)
        over["sel_n"] = np.bincount(sdec[stay], minlength=n).astype(d["sel_n"].dtype)
    if "buildable_by" in d.files:
        over["buildable_by"] = _remap(d["buildable_by"], new, off, ent_n)
    if "queue" in d.files:
        q = np.array(d["queue"])
        live = q[..., 0] > 0
        p = np.where(live, np.rint(q[..., 2]), -1)
        q[..., 2] = np.where(live, _remap(p, new, off, ent_n), q[..., 2])
        over["queue"] = q
    sc = np.array(d["scalars"])
    sc[:, S.SCALAR.index("ghosts")] = _ghosts_kept(over["ent"], new_n)
    over["scalars"] = sc
    return _Viewed(d, over), hit


def _ghosts_kept(ent: np.ndarray, ent_n: np.ndarray) -> np.ndarray:
    """Per decision: the enemy rows remembered under fog (ghost, relation 2) among the given rows, the engine's S_GHOSTS rule."""
    e = np.asarray(ent)
    g = ((e[:, E("ghost")].astype(np.float32) > 0.5) & (np.rint(e[:, E("relation")].astype(np.float32)) == 2)).astype(np.int64)
    return np.bincount(np.repeat(np.arange(len(ent_n)), ent_n), weights=g, minlength=len(ent_n)).astype(np.float32)


def view_observation(obs):
    """A live observation as the player sees it (view_keep, the rule view_file applies to training files) -> (the viewed
    observation, the raw row of each viewed row; None when nothing was dropped). Rows and every row pointer are renumbered:
    entities, ids, unit_mask, legal_obj, legal_tgt, buildable_by, the queue's producer row, the pair block's actor rows and
    target bits; scalars' ghost count as in view_file. An order chosen on the viewed rows goes back through the second value."""
    import dataclasses
    keep = view_keep(obs.entities)
    if keep.all():
        return obs, None
    n = len(keep)
    rows = np.nonzero(keep)[0]
    new = np.full(n, -1, np.int64)
    new[rows] = np.arange(len(rows))

    def ptr(a):                         # one decision's row pointers: kept rows renumbered, dropped -> -1, others as they were
        q = np.asarray(a).astype(np.int64)
        ok = (q >= 0) & (q < n)
        return np.where(ok, new[np.where(ok, q, 0)], q)
    ch = {"entities": obs.entities[keep], "ids": obs.ids[keep], "unit_mask": obs.unit_mask[keep],
          "header": {**obs.header, "n_entities": int(len(rows))}}
    for k in ("legal_obj", "legal_tgt"):
        v = getattr(obs, k, None)
        if v is not None:                # (n,) from the bridge; anything shorter is padded with "nothing legal"
            v = np.asarray(v)
            if len(v) != n:
                v = np.concatenate([v[:n], np.zeros(max(0, n - len(v)), v.dtype)])
            ch[k] = v[keep]
    if obs.buildable_by is not None:
        ch["buildable_by"] = ptr(obs.buildable_by).astype(np.asarray(obs.buildable_by).dtype)
    if getattr(obs, "queue", None) is not None:
        q = np.array(obs.queue)
        live = q[:, 0] > 0
        q[:, 2] = np.where(live, ptr(np.where(live, np.rint(q[:, 2]), -1)), q[:, 2])
        ch["queue"] = q
    if getattr(obs, "pair_rows", None) is not None:
        pr = np.asarray(obs.pair_rows).astype(np.int64)
        p2 = np.where(pr < n, new[np.minimum(pr, n - 1)], -1)
        ch["pair_rows"] = np.where(p2 >= 0, p2, 0xFFFF).astype(np.asarray(obs.pair_rows).dtype)
    if getattr(obs, "pair_bits", None) is not None:
        pb = np.ascontiguousarray(obs.pair_bits)
        bits = np.unpackbits(pb.view(np.uint8), axis=-1, bitorder="little")         # (K, A, 512): bit t = target row t
        out = np.zeros_like(bits)
        out[..., :len(rows)] = bits[..., rows]
        ch["pair_bits"] = np.packbits(out, axis=-1, bitorder="little").view(pb.dtype).reshape(pb.shape)
    sc = np.array(obs.scalars)
    sc[S.SCALAR.index("ghosts")] = _ghosts_kept(ch["entities"], np.array([len(rows)]))[0]
    ch["scalars"] = sc
    return dataclasses.replace(obs, **ch), rows


def button_codes(row: dict, n_tmpl: int, n_upg: int) -> np.ndarray:
    """One decision's button arrays (bot.buttons.encode: an npz's btn_* row in training, the live line's items in play) ->
    (n_tmpl + n_upg,) uint8: the engine's state code (buttons.STATES) per template, then per upgrade. The one path both
    sides take into the net (Net.btn_in). Vocabulary indices past the model's own vocabulary are left out."""
    idx = np.array(row["btn_idx"], np.int64)
    kind = np.asarray(row["btn_kind"])
    idx[(kind == 0) & (idx >= n_tmpl)] = -1
    idx[(kind != 0) & (idx >= n_upg)] = -1
    t, u = buttons.dense({"btn_idx": idx, "btn_kind": kind, "btn_state": row["btn_state"]}, n_tmpl, n_upg)
    return np.concatenate([t, u]).astype(np.uint8)


_UPG_PLAYER = None


def _upgrade_is_player() -> np.ndarray:
    """Per upgrade vocabulary index: a player upgrade (one per player, bot/upgrade_rules.json "player"), else per object."""
    global _UPG_PLAYER
    if _UPG_PLAYER is None:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "upgrade_rules.json"), encoding="utf-8") as f:
            ups = json.load(f)["upgrades"]
        _UPG_PLAYER = np.array([bool(r.get("player")) for r in ups] + [False] * S.MAX_UPGRADES, bool)
    return _UPG_PLAYER


def refused_upgrade_rows(d, typ: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """(3 Nov, DATA_AUDIT 1.5: keep_rows judged queue_unit but never queue_upgrade) Kept upgrade clicks the game refused
    because the upgrade was already there: a player upgrade being researched or done at the click (the row's upgrades
    1/2, read before the click acts: 798 of 808 first clicks show 0), or an object upgrade every clicked object already
    has or is researching (an earlier kept click of it on that object, no cancel since; the observation has no per-object
    upgrades, so these are the books Policy.up_has keeps in play). An object upgrade bought for another object (a drone for
    a second Humvee, rods for a second reactor) is a new purchase and stays: 183 of 261 clicks on an object upgrade the
    player already had somewhere (x_uvu, every 2nd file) were on an object that had never clicked it."""
    n = len(typ)
    out = np.zeros(n, bool)
    if "upgrades" not in d.files:
        return out
    player = _upgrade_is_player()
    up = d["upgrades"]
    tm = d["tmpl"].astype(np.int64)
    us = units_of(d)
    ids = d["ids"]
    ent_n = d["ent_n"].astype(np.int64)
    off = np.concatenate([[0], np.cumsum(ent_n)])
    has = set()
    for r in np.nonzero(keep & np.isin(typ, [OT["queue_upgrade"], OT["cancel_upgrade"]]) & (tm >= 0))[0]:
        t = int(tm[r])
        u = us[r][(us[r] >= 0) & (us[r] < ent_n[r])]
        objs = {int(ids[off[r] + x]) for x in u}
        if typ[r] == OT["cancel_upgrade"]:
            has -= {(o, t) for o in objs}
            continue
        if player[t]:
            out[r] = t < up.shape[1] and int(up[r, t]) > 0
        else:
            out[r] = bool(objs) and all((o, t) in has for o in objs)
        if not out[r]:
            has |= {(o, t) for o in objs}
    return out


def keep_rows(d, typ: np.ndarray, reasons: bool = False, upgrades: bool | None = None):
    """Which of a file's decisions to learn from. Left out, and counted: clicks that did nothing in the game (checked
    28 Oct on 150 games: a science already bought, a building already sold or cancelled, a unit with no money for
    it, a transport already dead, a key pressed with nothing selected), which the bot's own masks rightly refuse.
    upgrades (3 Nov): also upgrade clicks the game refused (refused_upgrade_rows); None = REFUSED_UPGRADES."""
    n = len(typ)
    keep = np.ones(n, bool)
    why = {}
    reason = np.full(n, "", object)
    om = d["order_mask"]
    ok = om[np.arange(n), typ].astype(bool) if om.shape[1] > int(typ.max()) else np.ones(n, bool)
    ok |= typ == OT["noop"]                 # the first-look "wait" row (extract.FIRST_LOOK): noop is its label
    why["order not possible then"] = int((~ok).sum())
    reason[~ok & (reason == "")] = "order not possible then"
    keep &= ok
    if "applied" in d.files:
        # (30 Oct) the game applied the order to nobody (extract.use_game_groups: its own record of the group): a click
        # that changed nothing, like selling a building already being sold. Orders that name their unit inside the
        # message (a power's source, a rally point's building) don't go by the group and are not judged here.
        nobody = (d["applied"] == 0) & np.isin(typ, sorted(NEEDS_UNITS - {OT["rally_point"], OT["queue_upgrade"]}))
        why["the game applied it to nobody"] = int((nobody & keep).sum())
        reason[nobody & (reason == "")] = "the game applied it to nobody"
        keep &= ~nobody
    off = np.concatenate([[0], np.cumsum(d["ent_n"])])
    um = unit_mask_of(d)
    units = units_of(d)
    has = np.zeros(n, bool)
    any_row = typ == OT["rally_point"]       # a rally point's building may still be going up (it can't take orders)
    for i in range(n):
        u = units[i][units[i] >= 0]
        u = u[u < d["ent_n"][i]]
        has[i] = (len(u) > 0) if any_row[i] else (bool(um[off[i] + u].any()) if len(u) else False)
    no_units = np.isin(typ, sorted(NEEDS_UNITS)) & ~has
    why["no units able to act"] = int((no_units & keep).sum())
    reason[no_units & (reason == "")] = "no units able to act"
    keep &= ~no_units
    if "power" in d.files:
        pw = d["power"].astype(np.int64)
        rows = np.arange(n)
        is_p = np.isin(typ, sorted(POWERS))
        owned = np.zeros(n, bool)
        owned[is_p & (pw >= 0)] = d["powers"][rows[is_p & (pw >= 0)], pw[is_p & (pw >= 0)]] >= 0
        bad_p = is_p & ~owned
        is_s = np.isin(typ, sorted(SCIENCE))
        buy = np.zeros(n, bool)
        buy[is_s & (pw >= 0)] = d["sciences"][rows[is_s & (pw >= 0)], pw[is_s & (pw >= 0)]] > 0
        bad_s = is_s & ~buy
        why["power not owned"] = int((bad_p & keep).sum())
        why["science not buyable"] = int((bad_s & keep).sum())
        reason[bad_p & (reason == "")] = "power not owned"
        reason[bad_s & (reason == "")] = "science not buyable"
        keep &= ~bad_p & ~bad_s
    # (30 Oct: drop only what makes no observable difference) a train order for a unit the player could not
    # make then (not affordable or not unlocked: the game refuses it and nothing changes), and a move-type order whose
    # every unit is a building that can neither move nor fire (a war factory told to stop): the game ignores both.
    # Kept: rally points and cancels on unfinished buildings, re-issued orders, anything the game carries out.
    rows = np.arange(n)
    is_q = typ == OT["queue_unit"]
    bl = d["buildable"]
    tm = d["tmpl"].astype(np.int64)
    can = np.zeros(n, bool)
    can[is_q] = (bl[rows[is_q]] == tm[is_q, None]).any(1)
    refused_q = is_q & (tm >= 0) & ~can
    why["train order the game refused (not makeable then)"] = int((refused_q & keep).sum())
    reason[refused_q & (reason == "")] = "train order the game refused (not makeable then)"
    keep &= ~refused_q
    if REFUSED_UPGRADES if upgrades is None else upgrades:
        refused_u = refused_upgrade_rows(d, typ, keep)
        why["upgrade the game refused (already there)"] = int(refused_u.sum())
        reason[refused_u & (reason == "")] = "upgrade the game refused (already there)"
        keep &= ~refused_u
    ent = d["ent"]
    still = np.zeros(n, bool)
    for i in np.nonzero(np.isin(typ, sorted(STRUCTURE_IGNORED)) & keep)[0]:
        u = units[i][(units[i] >= 0) & (units[i] < d["ent_n"][i])]
        if not len(u):
            continue
        e = ent[off[i] + u].astype(np.float32)
        structure = e[:, E("structure")] > 0.5
        # a building with units inside fires through them (a garrisoned civilian tower has no weapon of its own: the
        # interface proof's kept mode diverged in 3 of 20 games on force-attacks from WoodTowers, 30 Oct), as the
        # dispatcher's Object::isAbleToAttack says
        armed = (e[:, E("antimask")] > 0) | (e[:, E("contained")] > 0)
        able = ~structure | (armed if typ[i] in (OT["stop"], OT["force_attack_ground"], OT["force_attack_object"]) else False)
        still[i] = not able.any()
    why["move-type order to buildings that can't act"] = int(still.sum())
    reason[still & (reason == "")] = "move-type order to buildings that can't act"
    keep &= ~still
    return (keep, why, reason) if reasons else (keep, why)


def _file_parts(f: str, collapse: bool, pace: bool, keyframes: bool, hist_kept: bool = False, refused_upgrades: bool = False,
                plan_rule: str = "prefix", view_mask: bool = False, btn: bool = False, z_rep: str = "fixed", guard_arg: bool = False):
    """One file's training arrays (Data's per-file work), in a worker process (30 Oct night: in the training
    process it held the Python lock beside the training thread, 185 ms a step against 140 alone).
    view_mask (VIEW_MASK): the inputs and labels as the player saw them (view_file); which decisions are labels (keep_rows,
    repeat_rows) and the plan (plan_z) are judged on the file as extracted, then the decisions whose label pointed at a
    dropped row are left out. btn (BTN): the engine's button state per decision (button_codes), "btn"."""
    from collections import defaultdict
    parts, dropped = defaultdict(list), {}
    n_tmpl, n_upg = vocab_sizes()
    d0 = _Cached(np.load(f))          # (5 Nov) each array decompressed once (_Cached)
    d, hit = view_file(d0) if view_mask else (d0, None)
    n = len(d["type"])
    g = os.path.basename(f).split("_")[0]
    parts["ent"].append(np.nan_to_num(d["ent"].astype(np.float32), posinf=60.0).astype(np.float16))
    parts["umask"].append(unit_mask_of(d).astype(np.uint8))
    parts["planes"].append(pool_planes(d["planes"], n))
    parts["scalars"].append(d["scalars"].astype(np.float32))
    om_ = d["order_mask"].astype(bool).copy()
    om_[:, OT["noop"]] |= d["type"].astype(np.int64) == OT["noop"]    # "wait": the engine's bit (open on every row) or a wait label (noop_open)
    parts["omask"].append(om_)
    parts["buildable"].append(d["buildable"].astype(np.int32))
    parts["bkind"].append(buildable_kind(d["buildable_by"], d["ent"], d["ent_n"]))
    parts["angle"].append(d["angle"].astype(np.float32))
    for k in ("type", "target", "tmpl", "delay"):
        parts[k].append(d[k].astype(np.int64))
    parts["units"].append(units_of(d))
    parts["x"].append(clamp_points(d["x"]))                 # (4 Nov) extractions before the clamp in extract.label hold clicks past the edge
    parts["y"].append(clamp_points(d["y"]))
    prev = np.concatenate([[T], d["type"][:-1]]).astype(np.int64)
    fr = d["frame"].astype(np.int64)
    gap = np.concatenate([[min(int(fr[0]), 600)], np.minimum(np.diff(fr), 600)])
    parts["prev"].append(prev)
    parts["gap"].append(gap.astype(np.float32))
    parts["won"].append(np.full(n, int(d["won"]), np.int64))
    typ = d["type"].astype(np.int64)
    keep, why = keep_rows(d0, typ, upgrades=refused_upgrades)    # (passed in: a spawned worker has the module defaults)
    for k_, v_ in why.items():
        dropped[k_] = dropped.get(k_, 0) + v_
    if hit is not None:
        why_v = "label on a row the player could not see (view mask)"
        dropped[why_v] = dropped.get(why_v, 0) + int((keep & hit).sum())
        keep &= ~hit
    if collapse:
        rep = repeat_rows(d0, typ, keep)
        keep &= ~rep
        dropped["repeat of the previous order within 1 s"] = dropped.get("repeat of the previous order within 1 s", 0) + int(rep.sum())
    parts["keep"].append(keep)
    kw = np.ones(n, np.float32)
    if keyframes and os.path.isfile(f + ".kw.npy"):
        w_ = np.load(f + ".kw.npy")
        if len(w_) == n:
            kw = w_.astype(np.float32)
    parts["kw"].append(kw)
    # (30 Oct) "when do I act next" and "how long since my last order" over the orders that did something: the
    # extracted delay counted every click, the spam ones the game ignored included, so the model learned a
    # click rhythm (median 0.42 s) and the bot, whose every order takes effect, gave 329 orders a minute against
    # the pros' 72 (a Dozer re-ordered 356 times in 4 minutes never got anywhere). Every bot order is a kept one.
    if pace and keep.any():
        k_idx = np.nonzero(keep)[0]
        kf = fr[k_idx]
        nxt = np.append(kf[1:], kf[-1] + int(d["delay"][k_idx[-1]]))
        dl = d["delay"].astype(np.int64).copy()
        dl[k_idx] = np.minimum(600, nxt - kf)
        parts["delay"][-1] = dl
        g2, p2 = gap.astype(np.float32).copy(), prev.copy()
        g2[k_idx] = np.minimum(600, np.diff(np.concatenate([[max(0, int(kf[0]) - 600)], kf])))
        g2[k_idx[0]] = min(int(kf[0]), 600)
        p2[k_idx] = np.concatenate([[T], typ[k_idx][:-1]])
        parts["gap"][-1], parts["prev"][-1] = g2, p2
    # v3 fields (older files: an empty screen beyond v2, so v2 data still loads)
    if "ent_tmpl" in d.files:
        parts["etmpl"].append(d["ent_tmpl"].astype(np.int16))
    else:
        parts["etmpl"].append(np.rint(d["ent"][:, E("template")].astype(np.float32)).astype(np.int16))
    if "own_sciences" in d.files:
        parts["own_sci"].append(d["own_sciences"].astype(np.uint8))
        parts["enemy_sci"].append(d["enemy_sciences"].astype(np.uint8))
        parts["upgrades"].append(d["upgrades"].astype(np.uint8))
        parts["enemy_powers"].append(d["enemy_powers"].astype(np.float16))
        q = d["queue"]
        parts["q_kind"].append(q[..., 0].astype(np.int8))
        parts["q_idx"].append(q[..., 1].astype(np.int16))
        parts["q_prog"].append(q[..., 3].astype(np.float16))
    else:
        parts["own_sci"].append(np.zeros((n, S.MAX_SCIENCES), np.uint8))
        parts["enemy_sci"].append(np.zeros((n, S.MAX_SCIENCES), np.uint8))
        parts["upgrades"].append(np.zeros((n, S.MAX_UPGRADES), np.uint8))
        parts["enemy_powers"].append(np.full((n, S.MAX_POWERS), -1, np.float16))
        parts["q_kind"].append(np.zeros((n, S.MAX_QUEUE), np.int8))
        parts["q_idx"].append(np.zeros((n, S.MAX_QUEUE), np.int16))
        parts["q_prog"].append(np.zeros((n, S.MAX_QUEUE), np.float16))
    parts["events"].append(d["events"].astype(np.float16) if "events" in d.files
                           else np.zeros((n, S.MAX_EVENTS, S.EVENT_FIELDS), np.float16))
    # (v7) where the player started (spawn_of on the first decision), per file: z_rep's spawn input and the D4 map of a plan
    parts["zf_spawn"].append(file_spawn(d0))
    if z_rep == "v2":           # (v7) the per-entry plan: plan_v7, the function plans_v7.npz is built with (bo, cum = plan_z "net")
        pv = plan_v7(d0, n_tmpl, n_upg)
        if len(pv["now"]) != n:
            raise ValueError(f"{f}: the view has {n} decisions, the file {len(pv['now'])}")
        bo, cum = pv["bo"], pv["cum"]
        for k_ in ZV_KEYS:
            parts["zf_" + k_].append(pv[k_])
        parts["zf_things"].append(pv["things"])
        parts["zv_mc"].append(np.minimum(pv["mc"], 127).astype(np.int8))      # rank < N_BO <= 127, so plan_done is exact
        parts["zv_now"].append(pv["now"])
    elif plan_rule == "net":      # (3 Nov) the net library's function on the file itself, not on this pass's label set
        bo, cum, _ = plan_z(d0, "net", n_tmpl, n_upg)
    else:
        bo, cum = plan_of(typ, d["tmpl"].astype(np.int64), keep, n_tmpl, n_upg)
    # (30 Oct night) where the player is in its plan at each decision: the plan IS this game's own build order,
    # so before row i the first k entries are done, k = what it had made before i. Given 20 entries and no
    # position, the model picked the wrong building 34% of the time on the pro's own path
    made = keep & np.isin(typ, [OT["construct"], OT["queue_unit"], OT["queue_upgrade"]]) & (d["tmpl"] >= 0)
    parts["z_k"].append(np.minimum(np.concatenate([[0], np.cumsum(made)[:-1]]), N_BO).astype(np.int64))
    if "power" in d.files:
        parts["arg"].append(arg_index(typ, d["power"].astype(np.int64), guard=guard_arg))     # (v7) guard_arg: the guard's mode
        parts["powers"].append(d["powers"].astype(np.float16))
        parts["sciences"].append(d["sciences"].astype(np.uint8))
    else:
        parts["arg"].append(np.full(n, -1, np.int64))
        parts["powers"].append(np.full((n, S.MAX_POWERS), -1, np.float16))
        parts["sciences"].append(np.zeros((n, S.MAX_SCIENCES), np.uint8))
    ent_n_f = d["ent_n"].astype(np.int64)
    since, ltype, counts = history_arrays(d, keep if hist_kept else None)     # HIST_KEPT: over the label set, as play
    parts["since"].append(since.astype(np.float16))
    parts["ltype"].append(ltype)
    parts["counts"].append(counts)
    if btn:
        parts["btn"].append(file_button_codes(d0, f, n_tmpl, n_upg))
    return ({k: v[0] for k, v in parts.items()}, bo, cum, keep, dropped, ent_n_f, n, g)


def file_button_codes(d, f: str, n_tmpl: int, n_upg: int) -> np.ndarray:
    """(decisions, n_tmpl + n_upg) uint8: button_codes of every decision of an extracted file (npz btn_*, bot.buttons.encode's
    arrays). A file without them, or with no button on any decision, is refused: a model trained with --btn must never be
    shown an all-"absent" screen in place of missing data."""
    if "btn_idx" not in d.files or not (np.asarray(d["btn_idx"]) >= 0).any():
        raise ValueError(f"{f}: no button state (npz btn_*): extract with exe e1x and WARROOM_BUTTON_STATE=1, or train without --btn")
    rows = {k: np.asarray(d[k]) for k in ("btn_idx", "btn_kind", "btn_state")}
    out = np.zeros((len(rows["btn_idx"]), n_tmpl + n_upg), np.uint8)
    for i in range(len(out)):
        out[i] = button_codes({k: v[i] for k, v in rows.items()}, n_tmpl, n_upg)
    return out


_POOL = None
LOAD_STATS = {"decode": 0.0}     # (4 Nov) seconds in _load_files (the per-file work: inflate + decode, or a pack read), for train_stream's per-chunk profile line


def _load_files(files: list):
    t0_ = time.time()
    try:
        return _load_files_(files)
    finally:
        LOAD_STATS["decode"] += time.time() - t0_


def _load_files_(files: list):
    """Every file's arrays, in order, from LOAD_PROCS worker processes (0: in this process)."""
    global _POOL
    args = (COLLAPSE_REPEATS, PACE_KEPT, KEYFRAMES, HIST_KEPT, REFUSED_UPGRADES, PLAN_RULE, VIEW_MASK, BTN, Z_REP, GUARD_ARG)
    root = os.environ.get("WARROOM_LOAD_CACHE")      # (4 Nov) pre-decoded memory-mapped packs (bot/loadcache.py): no inflate, no decode loops
    if root:
        from bot import loadcache
        fn, extra = loadcache.cached_file_parts, (root, _file_parts, args, vocab_sizes())
        if LOAD_PROCS <= 0 or len(files) < 2:
            return [fn(f, root, _file_parts, args, extra[3]) for f in files]
        if _POOL is None:
            from concurrent.futures import ProcessPoolExecutor
            _POOL = ProcessPoolExecutor(LOAD_PROCS)
        return list(_POOL.map(fn, files, *[[x] * len(files) for x in extra[:3]], [extra[3]] * len(files), chunksize=4))
    if LOAD_PROCS <= 0 or len(files) < 2:
        return [_file_parts(f, *args) for f in files]
    if _POOL is None:
        from concurrent.futures import ProcessPoolExecutor
        _POOL = ProcessPoolExecutor(LOAD_PROCS)
    return list(_POOL.map(_file_parts, files, *[[x] * len(files) for x in args], chunksize=4))


LOAD_PROCS = int(os.environ.get("WARROOM_LOAD_PROCS", "3"))   # (30 Oct night) the PC: 12 threads, little free RAM


class Data:
    """Every example of a folder of extracted games, on one device."""

    def __init__(self, folder: str, device: str, val_frac: float = 0.05, seed: int = 0, files: list | None = None,
                 split: str | None = None, maps: list | None = None, players: list | None = None, style_book=None):
        """split None: a random val_frac of the folder's games is held out; "train" / "val": every given file is
        training / held-out data (the caller chose the files, see held_out)."""
        files = files if files is not None else sorted(glob.glob(os.path.join(folder, "*.npz")))
        parts = {k: [] for k in ("ent", "umask", "planes", "scalars", "omask", "buildable", "type", "units", "target",
                                 "x", "y", "tmpl", "delay", "prev", "gap", "won", "game", "since", "ltype", "counts", "bkind", "angle",
                                 "arg", "powers", "sciences", "keep",
                                 # v3: the rest of the screen, the map, the start money, which file (its plan)
                                 "etmpl", "own_sci", "enemy_sci", "upgrades", "enemy_powers", "q_kind", "q_idx", "q_prog",
                                 "fidx", "map", "cash", "events", "kw", "z_k", "pid")}
        ent_n = []
        n_tmpl, n_upg = vocab_sizes()
        map_id = {m: i + 1 for i, m in enumerate(maps if maps is not None else map_vocab())}     # 0 = unknown map
        pid_of = {p: i + 1 for i, p in enumerate(players or [])}                                  # 0 = anyone
        z_bo, z_cum, self.file_rows, base = [], [], [], 0
        self.dropped = {}
        games = sorted({os.path.basename(f).split("_")[0] for f in files})
        rng = np.random.default_rng(seed)
        val_games = set(rng.choice(games, max(1, int(len(games) * val_frac)), replace=False))
        view_mask, guard_arg = VIEW_MASK, GUARD_ARG  # as _load_files reads them now
        zf = {}                                      # (v7) per-file arrays (_file_parts "zf_*"): spawn, z_rep v2's entries
        self.files, self.meta = list(files), []
        for fi, (pp, bo, cum, keep, dr, en, n, g) in enumerate(_load_files(files)):
            for k_, v_ in dr.items():
                self.dropped[k_] = self.dropped.get(k_, 0) + v_
            for k_, v_ in pp.items():
                (zf if k_.startswith("zf_") else parts).setdefault(k_, []).append(v_)    # ("btn" only with BTN)
            gi = game_index().get(g, {})
            slot_ = os.path.basename(files[fi])[:-4].split("_")[-1]
            me_ = next((q for q in gi.get("players", []) if str(q.get("slot")) == slot_), {})
            self.meta.append({"gid": g, "slot": int(slot_) if slot_.isdigit() else -1, "map": gi.get("map", ""),
                              "general": me_.get("general", ""), "side": me_.get("side", ""), "player": me_.get("id")})
            parts["pid"].append(np.full(n, pid_of.get(me_.get("id"), 0), np.int64))
            parts["fidx"].append(np.full(n, fi, np.int64))
            parts["map"].append(np.full(n, map_id.get(gi.get("map"), 0), np.int64))
            parts["cash"].append(np.full(n, float(gi.get("cash") or 10000), np.float32))
            z_bo.append(bo)
            z_cum.append(cum)
            self.file_rows.append(torch.from_numpy(np.nonzero(keep)[0] + base))     # its decisions, in order
            base += n
            is_val = (g in val_games) if split is None else (split == "val")
            parts["game"].append(np.full(n, 1 if is_val else 0, np.int8))
            ent_n.append(en)
        self.style_tok = self.style_k = None
        if style_book is not None:          # (v8) each game: the logs of other games of its player (bot/style.py)
            from bot.style import K_MAX, TOKENS
            tok, kk, srng = np.zeros((len(files), K_MAX, TOKENS, 3), np.int16), np.zeros(len(files), np.int64), np.random.default_rng(seed)
            for fi, f in enumerate(files):
                tok[fi], kk[fi] = style_book.sample(os.path.basename(f), srng)
            self.style_tok, self.style_k = torch.from_numpy(tok).to(device), torch.from_numpy(kk).to(device)
        if parts.get("zv_mc"):      # (v7) MadeCount columns: one per thing of its file, padded to this load's widest file
            u_ = max(1, max(v.shape[1] for v in parts["zv_mc"]))
            parts["zv_mc"] = [np.pad(v, ((0, 0), (0, u_ - v.shape[1]))) for v in parts["zv_mc"]]
        self.things = zf.pop("zf_things", [])
        self.spawn_cpu = np.stack(zf["zf_spawn"]).astype(np.float32) if zf.get("zf_spawn") else None    # (5 Nov) PlanFeeder reads it with no sync
        self.zf = {k_[3:]: torch.from_numpy(np.stack(v_)).to(device) for k_, v_ in zf.items()}
        cat = {k: np.concatenate(v) for k, v in parts.items()}
        self.ent_n = torch.from_numpy(np.concatenate(ent_n)).to(device)
        self.off = torch.cumsum(self.ent_n, 0) - self.ent_n
        self.ent_n_cpu, self.off_cpu = self.ent_n.cpu(), self.off.cpu()
        # the bulk (map planes, 6 KB an example, and the entity rows, which grow late in a game) stays in pinned
        # main memory; each batch is gathered there and copied over, so whole games fit beside the model in 8 GB
        self.host = {}
        bulk = ("planes", "ent", "umask", "since", "ltype", "powers", "sciences", "etmpl", "own_sci", "enemy_sci",
                "upgrades", "enemy_powers", "q_kind", "q_idx", "q_prog", "events") + (("btn",) if "btn" in cat else ())
        # (4 Nov) a chunk's bulk is 0.2-1 GB: on the card it is gathered by one GPU index (no 80 ms CPU gather per micro-batch, no pinned copy in
        # commit). Over WARROOM_BULK_GPU_MB (default 1500) or on the CPU it stays in host memory as before.
        self.on_dev = device == "cuda" and os.environ.get("WARROOM_BULK_ON_GPU", "1") != "0" and             sum(cat[k].nbytes for k in bulk) / 2 ** 20 <= float(os.environ.get("WARROOM_BULK_GPU_MB", "1500"))
        for k in bulk:
            x = torch.from_numpy(cat.pop(k))
            if self.on_dev:
                self.host[k] = x.to(device)
                continue
            try:
                self.host[k] = x.pin_memory() if device == "cuda" else x
            except RuntimeError:
                self.host[k] = x         # (28 Oct: pinning failed when other programs held the memory; slower, not fatal)
        self.t = {k: torch.from_numpy(v).to(device) for k, v in cat.items() if k not in ("game", "keep")}
        is_val = torch.from_numpy(cat["game"]).bool()
        keep = torch.from_numpy(cat["keep"]).bool()
        self.train_idx = torch.nonzero(~is_val & keep).squeeze(1).to(device)
        self.val_idx = torch.nonzero(is_val & keep).squeeze(1).to(device)
        self.n = len(is_val)
        # (5 Nov, Wen et al. 2020 TCA, bot/wen_tca.py) each row's previous kept order, the order "prev" holds under PACE_KEPT (the
        # file's previous kept row): its type (T at a file's first kept row) and its item (0 none). The adversary's target a_{t-1};
        # kept apart from "prev" so a blanked input (hist_dropped) never changes the target
        from bot.wen_tca import prev_rows, action_item
        pr_ = prev_rows(self.file_rows, self.n).to(device)
        has_, prc_ = pr_ >= 0, pr_.clamp(min=0)
        typ_ = self.t["type"]
        self.t["prev_type_true"] = torch.where(has_, typ_[prc_], torch.full_like(typ_, T))
        self.t["gap_true"] = self.t["gap"]      # (it12b) the previous kept order's delay; batches copy it, a blanked gap never reaches it
        self.t["prev_item"] = torch.where(has_, action_item(typ_[prc_], self.t["tmpl"][prc_], self.t["arg"][prc_], n_tmpl, n_upg,
                                                            torch.tensor(sorted(TEMPLATE | {OT["cancel_unit"]})),
                                                            torch.tensor([OT["queue_upgrade"], OT["cancel_upgrade"]])),
                                          torch.zeros_like(typ_))
        self.games = len(games)
        self.device = device
        self.view_mask, self.btn = view_mask, "btn" in self.host     # what these arrays are (evaluate checks the model matches)
        self.guard_arg = guard_arg                                     # (v7) the guard rows' arg labels are their modes
        self.z_bo = torch.from_numpy(np.stack(z_bo)).to(device) if z_bo else None
        self.z_cum = torch.from_numpy(np.stack(z_cum)).to(device) if z_cum else None

    def batch(self, idx: torch.Tensor, L_pad: int | None = None) -> dict:
        """idx: row numbers, on the CPU or on the device. (4 Nov) The training loop hands the CPU tensor: with a device one,
        idx.cpu() waited for every kernel queued before it, so the host could never run ahead of the GPU.
        (5 Nov, perf) a CPU idx goes over from pinned memory without blocking (a pageable .to(cuda) is a host sync); L_pad: the
        entity rows padded to this many (>= the batch's own maximum; padding rows are invalid, as the rows past a decision's own
        entities always were), so a CUDA graph sees one shape per entity bucket (FastStep)."""
        dev = torch.device(self.device)
        ic = idx.cpu()
        idx = to_dev(idx, dev)
        L = int(self.ent_n_cpu[ic].max())
        if L_pad is not None:
            if L_pad < L:
                raise ValueError(f"L_pad {L_pad} < the batch's {L} entity rows")
            L = int(L_pad)
        if self.on_dev:         # the same arithmetic on the card; only L comes from the CPU copy (no GPU wait)
            n, ar, ic = self.ent_n[idx], torch.arange(L, device=dev), idx
            valid_c = ar[None] < n[:, None]
            pos = (self.off[idx, None] + ar[None]).clamp(max=self.host["ent"].shape[0] - 1)
            go = lambda x: x
        else:
            n = self.ent_n_cpu[ic]
            ar = torch.arange(L)
            valid_c = ar[None] < n[:, None]
            pos = (self.off_cpu[ic, None] + ar[None]).clamp(max=self.host["ent"].shape[0] - 1)
            go = lambda x: x.to(dev, non_blocking=True)
        valid = go(valid_c)
        b = {"ent": go(self.host["ent"][pos]).float() * valid[..., None], "valid": valid,
             "umask": (go(self.host["umask"][pos]) > 0) & valid,
             "since": go(self.host["since"][pos]).float(), "ltype": go(self.host["ltype"][pos]).long().masked_fill(~valid, T),
             "planes": go(self.host["planes"][ic]), "powers": go(self.host["powers"][ic]).float(),
             "sciences": go(self.host["sciences"][ic]),
             "etmpl": go(self.host["etmpl"][pos]).long(), "own_sci": go(self.host["own_sci"][ic]),
             "enemy_sci": go(self.host["enemy_sci"][ic]), "upgrades": go(self.host["upgrades"][ic]),
             "enemy_powers": go(self.host["enemy_powers"][ic]).float(), "q_kind": go(self.host["q_kind"][ic]).long(),
             "q_idx": go(self.host["q_idx"][ic]).long(), "q_prog": go(self.host["q_prog"][ic]).float(),
             "events": go(self.host["events"][ic]).float()}
        if "btn" in self.host:
            b["btn"] = go(self.host["btn"][ic])
        for k in ("scalars", "omask", "buildable", "type", "units", "target", "x", "y", "tmpl", "delay",
                  "prev", "gap", "won", "counts", "bkind", "angle", "arg", "fidx", "map", "cash", "kw", "z_k", "pid",
                  "prev_type_true", "prev_item", "gap_true"):
            b[k] = self.t[k][idx]
        b["z_bo"] = self.z_bo[b["fidx"]]
        b["z_cum"] = self.z_cum[b["fidx"]]
        b["z_done"] = torch.arange(b["z_bo"].shape[1], device=dev)[None, :] < b.pop("z_k")[:, None]
        if "spawn" in self.zf:
            b["spawn"] = self.zf["spawn"][b["fidx"]]
        if "zv_op" in self.zf:      # (v7, z_rep v2) the file's own plan, its done flags from MadeCount's counts (plan_done)
            for k in ZV_KEYS:
                b[k] = self.zf[k][b["fidx"]]
            b["zv_mc"], b["zv_now"] = self.t["zv_mc"][idx], self.t["zv_now"][idx]
            b["zv_done"] = plan_done(b["zv_rank"], b["zv_col"], b["zv_mc"], b["zv_op"] > 0)
        if self.style_tok is not None:
            u, inv = torch.unique(b["fidx"], return_inverse=True)
            b["style_tok_u"], b["style_k_u"], b["style_inv"], b["style_fidx_u"] = self.style_tok[u], self.style_k[u], inv, u
        return b


def resume_index(starts: list, chunk_next: int) -> int:
    """Index in a pass's chunk starts of the first chunk not yet trained (a mid-pass resume): no chunk is read twice."""
    return next((i for i, c in enumerate(starts) if c >= chunk_next), len(starts))


def weighted_order(w, rng) -> np.ndarray:
    """One pass's file order under game weights (bot/dataset.game_weights, mean 1): file i appears floor(w_i) times and
    once more with probability frac(w_i), so its expected visits are w_i with the least sampling noise. All weights 1:
    exactly rng.permutation(n) with the same draws, the unweighted order of before."""
    w = np.asarray(w, np.float64)
    if not len(w) or np.all(w == 1.0):
        return rng.permutation(len(w))
    base = np.floor(w).astype(np.int64)
    reps = base + (rng.random(len(w)) < (w - base))
    return rng.permutation(np.repeat(np.arange(len(w)), reps))


class Streams:
    """Whole games in order, as DI-star trains AlphaStar's memory: `n` slots each walk through one game's decisions,
    `t` at a time; the memory is carried from one step to the next and starts empty at each new game. A slot whose
    game ends mid-step pads the rest (weight 0). Each game draws once whether it is learned with its plan (Z_DROP).
    z_keep (bo, cum): instead, the build order and the cumulative statistic are kept independently with these
    probabilities (DI-star SL config beginning_order_prob 0.8, cumulative_stat_prob 0.5: docs/research/di_star.md:23, 38;
    ALPHASTAR_INTERFACE_DIFF row 4.5 cites the same values from AlphaStar's pseudocode, not checked here; the Nature paper
    says only "z zeroed 10% of the time", docs/research/alphastar.md:17); zon_cum is then the statistic's flag."""

    def __init__(self, file_rows: list, n: int, t: int, rng, z_drop: float = Z_DROP, z_keep: tuple | None = None):
        self.rows, self.n, self.t, self.rng, self.z_drop, self.z_keep = file_rows, n, t, rng, z_drop, z_keep
        self.queue = [int(i) for i in rng.permutation(len(file_rows)) if len(file_rows[i])]
        self.cur, self.pos = [None] * n, [0] * n
        self.zon = torch.ones(n)
        self.zon_cum = torch.ones(n)

    def next(self):
        idx = torch.zeros(self.n, self.t, dtype=torch.long)
        w = torch.zeros(self.n, self.t, dtype=torch.bool)
        reset = torch.zeros(self.n, dtype=torch.bool)
        for s in range(self.n):
            if self.cur[s] is None or self.pos[s] >= len(self.rows[self.cur[s]]):
                reset[s] = True
                self.cur[s], self.pos[s] = (self.queue.pop(), 0) if self.queue else (None, 0)
                if self.z_keep:
                    self.zon[s] = float(self.rng.random() < self.z_keep[0])
                    self.zon_cum[s] = float(self.rng.random() < self.z_keep[1])
                else:
                    self.zon[s] = float(self.rng.random() >= self.z_drop)
                    self.zon_cum[s] = self.zon[s]
            if self.cur[s] is None:
                continue
            r = self.rows[self.cur[s]][self.pos[s]:self.pos[s] + self.t]
            idx[s, :len(r)] = r
            idx[s, len(r):] = r[-1]
            w[s, :len(r)] = True
            self.pos[s] += self.t
        return idx, w, reset, self.zon.clone(), not bool(w.any())


class PlanLibraryV7:
    """(v7) The v7 plan library (plans_v7.npz, plan_library_v7) as training's donor table: its rows by (map, side, general),
    the train split's games only (train_names: file basenames <gid>_<slot>.npz), each with its entries (plan_v7's zv
    fields), statistic, start and its map's symmetry (g_map). The general is matched too: a Laser General's plan is other
    templates than a vanilla USA player's (pick_plan, 30 Oct)."""

    def __init__(self, path: str, train_names=None):
        z = np.load(path, allow_pickle=False)
        need = {"gid", "slot", "map", "side", "general", "cum", "spawn", "g_map", "rule"} | {k for k in ZV_KEYS if k != "zv_col"}
        miss = sorted(need - set(z.files))
        if miss:
            raise ValueError(f"{path} is not a v7 plan library (python -m bot.imitate plans-v7): no {miss}")
        if not (z["rule"] == "net").all():
            raise ValueError(f"{path}: every v7 plan is the net rule's (plan_v7)")
        self.path, self.a = path, {k: z[k] for k in need}
        names = np.array([f"{g}_{int(s)}.npz" for g, s in zip(z["gid"], z["slot"])])
        ok = np.ones(len(names), bool) if train_names is None else np.isin(names, sorted(train_names))
        self.by_key = {}
        for i in np.nonzero(ok)[0]:
            self.by_key.setdefault((str(z["map"][i]), str(z["side"][i]), str(z["general"][i])), []).append(int(i))
        self.n_rows, self.n_ok = len(names), int(ok.sum())

    def donors(self, map_: str, side: str, general: str, gid) -> list:
        return [i for i in self.by_key.get((str(map_), str(side), str(general)), []) if str(self.a["gid"][i]) != str(gid)]

    def summary(self) -> str:
        return (f"{self.n_ok} of {self.n_rows} library rows are train games, {len(self.by_key)} (map, side, general) groups "
                f"({self.path})")


def jitter_done(done: torch.Tensor, real: torch.Tensor, rng, p: float) -> torch.Tensor:
    """(v7, PlanFeeder) Z_DIAGNOSIS L158's done jitter: per decision with probability p, 1 or 2 done flags (equally often)
    flipped among the real entries from two before the pointer to one after it. The pointer is the first open entry, past
    the last entry when all are done. A plan's real entries are its first k (plan_v7)."""
    B, N = done.shape
    dev = done.device
    rows_np = rng.random(B) < p
    if not rows_np.any():          # (5 Nov, perf) decided on the host copy: bool(rows.any()) on the device was a host sync
        return done
    rows = to_dev(torch.from_numpy(rows_np), dev)          # the same draws in the same order; no blocking copies
    real = real.bool()
    open_ = real & ~done
    ptr = torch.where(open_.any(1), open_.float().argmax(1), real.sum(1))
    ar = torch.arange(N, device=dev)[None]
    near = real & (ar >= (ptr - 2)[:, None]) & (ar <= (ptr + 1)[:, None])
    k = to_dev(torch.from_numpy(1 + (rng.random(B) < 0.5).astype(np.int64)), dev)
    score = to_dev(torch.from_numpy(rng.random((B, N))), dev).masked_fill(~near, -1.0)
    rank = score.argsort(1, descending=True).argsort(1)
    return done ^ (near & (rank < k[:, None]) & rows[:, None])


class PlanFeeder:
    """(v7, z_rep v2) Z_DIAGNOSIS 5's training of the per-entry plan (L157-158, L183-185), per stream slot and game:
    - borrow_p: the game is learned with another train game's plan of the same map, side and general (lib: PlanLibraryV7),
      its places mapped to this start (d4_pick, the map's measured symmetry), its things to this file's MadeCount columns,
      so its done flags are this game's own counts through the same plan_done: done sets out of order and partial, and
      entries that never get made. Its statistic replaces the game's;
    - field_drop: per entry, its time, place and rotation each dropped independently (zv_has), so a plan works without them;
    - done_jitter: per decision, 1-2 done flags flipped near the pointer (jitter_done).
    Data.batch gives each row its own plan; step() overwrites the rows of a borrowed game and applies the drops. Held-out
    games are measured on their own plans with no feeder, as play hands a game its plan."""

    def __init__(self, data, n: int, t: int, rng, lib=None, borrow_p: float = 0.0, field_drop: float = 0.0,
                 done_jitter: float = 0.0):
        if "zv_op" not in data.zf:
            raise ValueError("PlanFeeder needs z_rep v2 data (Z_REP 'v2' when the Data was built)")
        self.data, self.n, self.t, self.rng, self.lib = data, n, t, rng, lib
        self.borrow_p, self.field_drop, self.done_jitter = float(borrow_p), float(field_drop), float(done_jitter)
        dev = data.device
        self.zv = {k: torch.zeros((n,) + tuple(data.zf[k].shape[1:]), dtype=data.zf[k].dtype, device=dev) for k in ZV_KEYS}
        self.cum = torch.zeros((n,) + tuple(data.z_cum.shape[1:]), dtype=data.z_cum.dtype, device=dev)
        if lib is not None and tuple(lib.a["cum"].shape[1:]) != tuple(data.z_cum.shape[1:]):
            raise ValueError(f"{lib.path}: statistic {lib.a['cum'].shape[1:]} against the data's {tuple(data.z_cum.shape[1:])}")
        self.borrowed = torch.zeros(n, dtype=torch.bool, device=dev)
        self.borrowed_cpu = np.zeros(n, bool)       # (5 Nov, perf) its host copy: step() asked the device (a host sync per micro-batch)
        self.drop = torch.zeros(n, N_BO, 3, dtype=torch.bool, device=dev)
        self.cols, self.n_games, self.n_borrowed = {}, 0, 0

    def _col_map(self, fi: int) -> dict:
        if fi not in self.cols:
            th = np.asarray(self.data.things[fi]).reshape(-1, 2)
            self.cols[fi] = {(int(k), int(i)): j for j, (k, i) in enumerate(th)}
        return self.cols[fi]

    def new_game(self, s: int, fi: int) -> None:
        self.n_games += 1
        d, own = self.data, True
        if self.lib is not None and self.borrow_p > 0 and self.rng.random() < self.borrow_p:
            m = d.meta[fi]
            rows = self.lib.donors(m["map"], m["side"], m["general"], m["gid"])
            if rows:
                self._borrow(s, fi, rows[int(self.rng.integers(len(rows)))])
                own = False
        if own:
            for k in ZV_KEYS:
                self.zv[k][s] = d.zf[k][fi]
            self.cum[s] = d.z_cum[fi]
        self.borrowed[s] = not own
        self.borrowed_cpu[s] = not own
        if self.field_drop > 0:
            self.drop[s] = to_dev(torch.from_numpy(self.rng.random((N_BO, 3)) < self.field_drop), self.drop.device)

    def _borrow(self, s: int, fi: int, i: int) -> None:
        a, dev = self.lib.a, self.data.device
        op, idx = a["zv_op"][i].astype(np.int64), a["zv_idx"][i].astype(np.int64)
        has = a["zv_has"][i].astype(bool)
        sp_cpu = getattr(self.data, "spawn_cpu", None)
        sp_me = sp_cpu[fi] if sp_cpu is not None else self.data.zf["spawn"][fi].float().cpu().numpy()
        g = d4_pick(a["spawn"][i], sp_me, int(a["g_map"][i])) if sp_me[2] > 0 and a["spawn"][i][2] > 0 else 0
        cm = self._col_map(fi)
        col = np.array([cm.get((2 if o == 3 else 1, int(x)), -1) if o > 0 else -1 for o, x in zip(op, idx)], np.int16)
        vals = {"zv_op": a["zv_op"][i], "zv_idx": a["zv_idx"][i], "zv_t": a["zv_t"][i], "zv_xy": d4_plan(a["zv_xy"][i], has[:, 1], g),
                "zv_ang": a["zv_ang"][i], "zv_cost": a["zv_cost"][i], "zv_rank": a["zv_rank"][i], "zv_has": has, "zv_col": col}
        for k in ZV_KEYS:
            self.zv[k][s] = to_dev(torch.as_tensor(np.asarray(vals[k])), dev).to(dtype=self.zv[k].dtype)
        self.cum[s] = to_dev(torch.as_tensor(a["cum"][i]), dev).to(dtype=self.cum.dtype)
        self.n_borrowed += 1

    def step(self, b: dict, cur: list, reset) -> None:
        """One training step's batch (rows slot-major: row r is slot r // t): new games drawn for the slots that reset, then
        the slots' plans, the drops and the done flags."""
        rs = reset.tolist() if torch.is_tensor(reset) else list(reset)
        for s in range(self.n):
            if rs[s] and cur[s] is not None:
                self.new_game(s, int(cur[s]))
            elif rs[s]:
                self.borrowed[s] = False        # an idle slot (the chunk's games are used up): weight 0, its own rows
                self.borrowed_cpu[s] = False
        B = b["zv_op"].shape[0]
        slot = torch.arange(B, device=b["zv_op"].device) // self.t
        if self.borrowed_cpu.any():
            bor = self.borrowed[slot]
            for k in ZV_KEYS:
                v = self.zv[k][slot]
                b[k] = torch.where(bor.view((-1,) + (1,) * (v.dim() - 1)), v, b[k])
            b["z_cum"] = torch.where(bor.view((-1,) + (1,) * (b["z_cum"].dim() - 1)), self.cum[slot], b["z_cum"])
        if self.field_drop > 0:
            has = b["zv_has"].clone()
            has[..., :3] &= ~self.drop[slot]
            b["zv_has"] = has
        b["zv_done"] = plan_done(b["zv_rank"], b["zv_col"], b["zv_mc"], b["zv_op"] > 0)
        if self.done_jitter > 0:
            b["zv_done"] = jitter_done(b["zv_done"], b["zv_op"] > 0, self.rng, self.done_jitter)


def buildable_kind(buildable_by: np.ndarray, ent: np.ndarray, ent_n: np.ndarray) -> np.ndarray:
    """For each buildable entry of each decision: 1 if a worker makes it (a building), 2 if a factory does (a unit
    or an upgrade-like item), 0 for empty slots. Build orders and train orders choose from their own kind only."""
    off = np.concatenate([[0], np.cumsum(ent_n)])[:-1]
    by = buildable_by.astype(np.int64)
    ok = (by >= 0) & (by < ent_n[:, None])
    if ent.shape[0] == 0:
        return np.zeros_like(by, dtype=np.int8)  # ok is all-False here anyway; ent[0,...] would still crash
    rows = np.where(ok, off[:, None] + by, 0)
    worker = ent[rows, E("worker")] > 0
    structure = ent[rows, E("structure")] > 0
    return np.where(ok, np.where(structure, 2, np.where(worker, 1, 2)), 0).astype(np.int8)


def live_button_codes(obs, n_tmpl: int, n_upg: int) -> np.ndarray:
    """A live observation's button input, made the way extraction made training's: the engine's line of the decision's own
    frame (extract: the sidecar line of that frame; none -> no button listed), buttons.encode, button_codes. Raises when the
    exe sends no button state at all (a --btn model must not be shown an all-"absent" screen in place of missing data)."""
    h = obs.header if isinstance(getattr(obs, "header", None), dict) else {}
    line = getattr(obs, "buttons_line", None)
    if line is None and h.get("reserved1") != S.BTN_TAG:
        raise RuntimeError("this model reads the engine's button state (cfg btn): run the trainer exe e1x with "
                           "WARROOM_BUTTON_STATE=1 (obs_env gives it); this observation carries none")
    items = None
    if line is not None:
        fr, d = buttons.parse_line(line)
        items = d.get("items") if fr == int(h.get("frame", fr)) else None
    return button_codes(buttons.encode(items), n_tmpl, n_upg)


def observation_batch(obs, prev_type: int, gap: float, device: str, hist: History | None = None, won: int = 1,
                      btn: tuple | None = None) -> dict:
    """One live observation (bot/bridge.py) in the training batch's shape. won (3 Nov parity, item 4): the outcome the
    model is conditioned on; training feeds each game's result, play the top value 1 (AlphaStar Unplugged's MMR
    conditioning: the true value in training, the highest at inference; return-conditioned BC). btn (n_tmpl, n_upg): a
    --btn model's button input (live_button_codes), "btn" as Data.batch gives it."""
    n = len(obs.entities)
    pl = obs.planes.reshape(S.PLANES, MAP_GRID, 2, MAP_GRID, 2).astype(np.float32).mean((2, 4)).astype(np.uint8)
    bl = np.full(S.MAX_BUILDABLE, -1, np.int32)
    bl[:len(obs.buildable)] = obs.buildable
    by = np.full(S.MAX_BUILDABLE, -1, np.int32)
    by[:len(obs.buildable_by)] = obs.buildable_by
    bk = buildable_kind(by[None], obs.entities, np.array([n]))[0]
    t = lambda a, dt=None: torch.as_tensor(np.asarray(a), device=device, dtype=dt)[None]
    return {"ent": t(obs.entities, torch.float32), "valid": torch.ones(1, n, dtype=torch.bool, device=device),
            "umask": t(obs.unit_mask, torch.bool), "planes": t(pl), "scalars": t(obs.scalars, torch.float32),
            "omask": t(obs.order_mask, torch.bool), "buildable": t(bl, torch.int64), "bkind": t(bk, torch.int64),
            "prev": t(prev_type, torch.int64), "gap": t(gap, torch.float32), "won": t(int(won), torch.int64),
            "powers": t(obs.powers, torch.float32), "sciences": t(obs.sciences.astype(np.uint8)),
            **(v3_fields(obs, t) if getattr(obs, "own_sciences", None) is not None else {}),
            **({"btn": t(live_button_codes(obs, *btn))} if btn is not None else {}),
            **dict(zip(("since", "ltype", "counts"), (t(a, dt) for a, dt in zip((hist or History()).features(obs.ids, obs.header["frame"]),
                                                                                  (torch.float32, torch.int64, torch.float32)))))}


def v3_fields(obs, t) -> dict:
    """The v3 screen of one live observation, as Data.batch gives it."""
    q = obs.queue
    return {"etmpl": t(obs.entities[:, E("template")].round(), torch.int64), "own_sci": t(obs.own_sciences),
            "enemy_sci": t(obs.enemy_sciences), "upgrades": t(obs.upgrades), "enemy_powers": t(obs.enemy_powers, torch.float32),
            "q_kind": t(q[:, 0], torch.int64), "q_idx": t(q[:, 1].round(), torch.int64), "q_prog": t(q[:, 3], torch.float32),
            "events": t(obs.events if getattr(obs, "events", None) is not None else np.zeros((S.MAX_EVENTS, S.EVENT_FIELDS)), torch.float32)}


# ---------------------------------------------------------------- the network

def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, o))


class StyleEncoder(nn.Module):
    """A few games' raw order logs (bot/style.py: per decision its order type, the thing it named, when) -> one style
    vector. Nothing about what a style is was written in: each log is read by a small transformer, the games are
    averaged, and the vector learns whatever about a player carries over from their other games to this one."""

    def __init__(self, n_things: int, d: int = 64, out: int = 32):
        super().__init__()
        from bot.style import TIME_BUCKETS, TOKENS
        self.type_emb = nn.Embedding(T + 2, d)
        self.thing_emb = nn.Embedding(n_things + 1, d)
        self.time_emb = nn.Embedding(TIME_BUCKETS, d)
        self.pos_emb = nn.Embedding(TOKENS, d)
        layer = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.0, batch_first=True, norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, out))

    def forward(self, tok: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        """tok (B, K, L, 3) long, k (B,) games given (0: none -> zeros)."""
        B, K, L, _ = tok.shape
        t = tok.reshape(B * K, L, 3)
        valid = t[..., 0] > 0
        x = (self.type_emb(t[..., 0].clamp(0, T + 1)) + self.thing_emb(t[..., 1].clamp(0, self.thing_emb.num_embeddings - 1))
             + self.time_emb(t[..., 2].clamp(0, self.time_emb.num_embeddings - 1)) + self.pos_emb.weight[None, :L])
        pad = ~valid
        pad[:, 0] = False                   # an empty log attends to its first slot (a fully masked row gives NaN)
        h = self.enc(x, src_key_padding_mask=pad)
        g = (h * valid[..., None]).sum(1) / valid.sum(1, keepdim=True).clamp(min=1)
        g = g.reshape(B, K, -1)
        use = (torch.arange(K, device=tok.device)[None] < k[:, None]) & valid.reshape(B, K, L).any(-1)
        st = (g * use[..., None]).sum(1) / use.sum(1, keepdim=True).clamp(min=1)
        return self.out(st) * (k > 0)[:, None].to(st.dtype)


# (3 Nov) cfg keys that record how a run was made and build nothing: train_stream writes them, Net(**cfg) accepts them.
# lr = the run's peak rate; type_w = the --recipe order weights (type_weights), which a stage-3 fine-tune keeps;
# noop = when play offers the wait (noop_open, noop_rule_of)
TRAIN_RECORD =("z_keep", "refused_upgrades", "manifest", "stage", "won_only", "init", "init_cfg_diff", "lr", "type_w", "noop",
               # (v7, 4 Nov) how the v7 runs were made: the type loss (TYPE_LOSSES), the per-player cap on the trained seat
               # (--player-cap, None = the manifest's weights), the joint plan drop, z_rep v2's training (PlanFeeder: borrowed
               # plans, done jitter, field drop, the library and its md5), the player table's rule, the kept passes
               "type_loss", "player_cap", "z_drop", "borrow_p", "done_jitter", "field_drop", "plans_v7", "plans_v7_md5",
               "players_rule", "keep_every", "warmup", "epochs",
               "units_loss",        # (v7) the units head's loss (UNITS_LOSSES), set by the type loss
               # (4 Nov) --seed (0b99773 wrote it and left it out here: every seeded or later checkpoint failed Net(**cfg))
               "seed",
               # (4 Nov, Q38) --top-cut: stage 3's player cut for this run (None = the manifest's) and skill.json's md5
               "top_cut", "top_cut_md5",
               # (5 Nov, fix D) --hist-drop: the share of training decisions whose history inputs were blanked
               "hist_drop",
               # (5 Nov, it09) --hist-drop-fields and --type-logit-adjust (training only)
               "hist_drop_fields", "type_adjust")
NOOP_RULES = ("first_look", "engine")


def noop_open(rule: str, engine_bit: bool, first_look: bool) -> bool:
    """(3 Nov) Whether play offers the wait (noop) now, by the rule a model's cfg records (noop_rule_of).
    "engine": the engine's noop bit, as training's mask has it (_file_parts: the order_mask or a noop label; the bit is open
    on every row, x_v5 and x_stage23_e1x alike) plus the first look. Since 3 Nov a purchase the engine showed unaffordable is
    a wait (extract.py, the rule: 1,793 mid-game waits in x_stage23_e1x, none in x_v5), so a model trained on them may
    wait in play too (AlphaStar: no_op is always among the available actions), and its History counts every wait, as
    training's does (keep_rows keeps them; hist "all": every row). "first_look": the wait at the first look only
    (extract.FIRST_LOOK), counted only by hist "kept" books: the rule the models before it were measured with."""
    if rule not in NOOP_RULES:
        raise ValueError(f"noop rule {rule!r}: one of {NOOP_RULES}")
    return bool(engine_bit or first_look) if rule == "engine" else bool(first_look)


def noop_rule_of(net) -> str:
    """The wait rule a model was trained with (cfg "noop", Net.record): "engine" from train/train_stream since 3 Nov; a model
    from before the key (or with it None): "first_look". Any other value fails."""
    rule = (getattr(net, "record", None) or {}).get("noop") or "first_look"
    if rule not in NOOP_RULES:
        raise ValueError(f"noop rule {rule!r}: one of {NOOP_RULES}")
    return rule


# (3 Nov) how a model's data defined its inputs and labels, as cfg records it, with the value of a model that predates each
# key: a warm start from a parent with other values says so (cfg init_cfg_diff); set_data_flags reads them back
INPUT_DEFS = (("hist", "all"), ("plan_rule", "prefix"), ("refused_upgrades", False), ("btn", 0), ("view_mask", False),
              ("z_rep", "fixed"), ("spawn", False),      # (v7) the plan's representation and the start input
              ("guard_arg", False))                      # (v7) a guard's mode as the arg label


def glob_layout(c) -> list:
    """glob_in's input, block by block in Net.encode's order: [(name, columns)], from a model's cfg (dict, Net's defaults for
    an absent key) or a Net. glob_in_from copies a parent's first layer with it."""
    if isinstance(c, dict):
        v3 = bool(c.get("v3", False))
        f = dict(history=bool(c.get("history", False)), v2=bool(c.get("v2", False)), v3=v3,
                 plan_next=bool(c.get("plan_next", False)) and v3, players=bool(c.get("players")) and v3,
                 style=bool(c.get("style", False)) and v3, events=bool(c.get("events", False)), btn=int(c.get("btn") or 0),
                 z_rep=(c.get("z_rep") or "fixed") if v3 else "fixed", spawn=bool(c.get("spawn", False)) and v3)
    else:
        f = dict(history=c.history, v2=c.v2, v3=c.v3, plan_next=c.plan_next, players=bool(c.players), style=c.style,
                 events=c.events, btn=c.btn, z_rep=c.z_rep, spawn=c.spawn)
    out = [("scalars", S.SCALARS), ("fac", 32), ("efac", 32), ("prev", 32), ("gap", 1), ("won", 16), ("map_down", 128)]
    out += [("counts", T)] if f["history"] else []
    out += [("pw", 64)] if f["v2"] else []
    if f["v3"]:
        out += [("p3", 64), ("queue", 64), ("map", 32), ("cash", 1)]
        if f["z_rep"] == "v2":          # (v7) the per-entry plan: pooled encoder, next-K window, statistic
            out += [("z_enc", 128), ("z_win", 64), ("z_cum", 64)]
        elif f["z_rep"] == "alphastar":   # (v7) AlphaStar's first 20 units and buildings, statistic
            out += [("z_as", 128), ("z_cum", 64)]
        else:
            out += [("z_bo", 128), ("z_cum", 64)]
            out += [("z_next", 64)] if f["plan_next"] else []
        out += [("spawn", 32)] if f["spawn"] else []
        out += [("player", 32)] if f["players"] else []
        out += [("style", 32)] if f["style"] else []
    out += [("events", 32)] if f["events"] else []
    out += [("btn", 64)] if f["btn"] else []
    return out


def glob_in_from(v: torch.Tensor, parent: list, child: list, like: torch.Tensor):
    """A parent's glob_in weight -> this net's (like's shape), block by block (glob_layout): a block both have is copied, a
    block the parent lacks starts at zero (a function-preserving widening, Net2Net, Chen et al. 2016: the new input changes
    nothing until it is trained), a block only the parent had is dropped. Returns (weight, new blocks, dropped blocks), or
    None when a layout does not add up to its weight (a cfg this code does not know) or the output sizes differ."""
    if (sum(w for _, w in parent) != v.shape[1] or sum(w for _, w in child) != like.shape[1]
            or v.shape[0] != like.shape[0]):
        return None
    at, src = 0, {}
    for n, w in parent:
        src[n], at = (at, w), at + w
    out, at, added = torch.zeros_like(like), 0, []
    for n, w in child:
        if n in src and src[n][1] == w:
            out[:, at:at + w] = v[:, src[n][0]:src[n][0] + w].to(out.dtype)
        else:
            added.append(n)
        at += w
    kept = {n for n, _ in child}
    return out, added, [n for n, _ in parent if n not in kept]


def warm_start(net, sd: dict, parent_cfg: dict) -> tuple[list, list]:
    """(30 Oct) A parent's state into a new net (train --init): every tensor of the same shape is copied. The first layer
    (glob_in), whose input is a list of blocks (glob_layout), is copied block by block (glob_in_from): a block the parent
    lacks (the player or style vector, 30 Oct; the button state, 3 Nov) starts at zero, so the new net starts as exactly the
    old one and only learns what the block adds; a block the parent had and this net has not is dropped (3 Nov --fixed-z from
    a plan-pointer parent, pass_18: its z_next block; re-initialised, this layer put pass_18's loss on 64 rows from 17.3 to
    47.5; --style from a player-table net: the player vector, whose place the style takes).
    -> (this net's tensors not from the parent, the parent's tensors not taken as they are: dropped, or glob_in widened or
    cut). A stage-3 fine-tune must start as exactly its parent: both empty."""
    own, new = net.state_dict(), []
    for k in own:
        v = sd.get(k)
        if v is not None and k == "glob_in.weight":
            got = glob_in_from(v, glob_layout(parent_cfg), glob_layout(net), own[k])
            if got is None:
                print(f"  NOTE the parent's cfg does not add up to its glob_in ({v.shape[1]} columns): "
                      f"{'copied as it is (same shape)' if v.shape == own[k].shape else 're-initialised'}", flush=True)
                if v.shape == own[k].shape:
                    own[k] = v
                else:
                    new.append(k)
                continue
            own[k], added, gone = got
            if added or gone:
                print(f"  glob_in from the parent block by block: new (zero) {added}, dropped {gone}", flush=True)
        elif v is not None and v.shape == own[k].shape:
            own[k] = v
        else:
            new.append(k)
    for k in [k for k in own if k.startswith("blank_trunk.")]:       # (split2) the trunk copy starts as the parent's trunk
        src = own[k[len("blank_trunk."):].replace("__", ".")]
        if k not in sd and src.shape == own[k].shape:
            own[k] = src
            if k in new:
                new.remove(k)
    for k in [k for k in own if k not in sd and k.split(".")[0] in ("type_head_b", "tmpl_head_b", "upg_head_b")]:
        src = sd.get(k.replace("_head_b.", "_head."))       # (it10 split) the production side starts as the parent's heads
        if src is not None and src.shape == own[k].shape:
            own[k] = src
            new.remove(k)
    net.load_state_dict(own)
    unused = sorted(set(sd) - set(own)) + [k for k in own if k in sd and sd[k].shape != own[k].shape]
    return new, unused


class Net(nn.Module):
    def __init__(self, n_tmpl: int, n_upg: int, d: int = 256, layers: int = 4, heads: int = 8, history: bool = False,
                 cont: list | None = None, pointer: bool = False, angle_bins: int = 0, v2: bool = False,
                 loc_margin: float = 0.0, v3: bool = False, memory: bool = False, n_maps: int = 0, maps: list | None = None,
                 events: bool = False, delay_fine: bool = False, coord: bool = False, offset: bool = False,
                 plan_next: bool = False, n_bo: int = 20, players: list | None = None, style: bool = False,
                 hist: str = "all", plan_rule: str = "prefix", btn: int = 0, view_mask: bool = False,
                 angle_loc: bool = False, z_rep: str = "fixed", spawn: bool = False, guard_arg: bool = False,
                 hist_split: bool = False, hist_split_enc: bool = False, seen: int = 0, **record):
        """v2 (28 Oct): every order type players use. The view adds special power readiness and buyable sciences; an
        arg head picks the power, science or weapon slot; a click is a cell and a place in it (LOC_SUB x LOC_SUB).
        record (3 Nov): cfg's TRAIN_RECORD keys (how the run was made: stage, z_keep, ...), kept and unused, so every
        Net(**ck["cfg"]) loads a model trained since 70a6862; any other unknown key still fails."""
        bad = sorted(set(record) - set(TRAIN_RECORD))
        if bad:
            raise TypeError(f"Net() got unexpected keyword arguments {bad}")
        super().__init__()
        self.record = record
        # (3 Nov parity fix) how the training data defined two inputs, so play keeps the same books: hist "all" (every pro
        # click counted) or "kept" (the label set, HIST_KEPT); plan_rule "prefix" (z_done = arange < z_k, cancels never
        # reopen) - no layer depends on them
        self.hist, self.plan_rule = hist, plan_rule
        self.v2 = v2
        self.v3, self.memory, self.n_maps, self.events = v3, memory, n_maps, events
        self.loc_margin = loc_margin
        self.n_tmpl, self.n_upg, self.d, self.history = n_tmpl, n_upg, d, history
        # (it10 split, 5 Nov) hist_split: the production choice (the type logits of PRODUCTION_TYPES, the template and the upgrade
        # head) is read from a second pass through the same, frozen trunk with the four timing inputs blanked (prev, ltype, gap,
        # since: blank_hist_fields "all"; counts, the queue and the rest stay); every other output is the parent's, bit for bit
        # (the trunk and its heads are frozen). Hierarchical: P(type) of every non-production type and the total production
        # mass are the parent's, only the allocation WITHIN production comes from the blanked pass (docs/BASE_MODEL_AUDIT.md
        # section 6: blanking history from the whole model removes the move/attack chains, 0/178/2 on Hard; the shortcut only
        # hurts the choice at production buildings). encode() returns (B, 2d): the real c and the blanked pass's c.
        self.hist_split = bool(hist_split) and history
        self.hist_split_enc = bool(hist_split_enc) and self.hist_split
        self.pointer, self.angle_bins = pointer, angle_bins
        self.cont = list(cont) if cont is not None else CONT_V1          # the entity fields this model reads
        self.tmpl_emb = nn.Embedding(n_tmpl + 1, 64)            # index 0 = unknown
        self.rel_emb = nn.Embedding(4, 16)
        self.freq = nn.Parameter(torch.pi * 2.0 ** torch.arange(8).float(), requires_grad=False)
        if history:
            self.ltype_emb = nn.Embedding(T + 1, 8)
        self.ent_in = nn.Linear(64 + 16 + len(self.cont) + 8 + 1 + 32 + (9 if history else 0), d)
        self.fac_emb = nn.Embedding(40, 32)
        self.prev_emb = nn.Embedding(T + 1, 32)
        self.won_emb = nn.Embedding(2, 16)
        # (30 Oct, review G-8) coord: two planes with the cell's own x and y (CoordConv, Liu et al. 2018). The map convs
        # were translation-equivariant: under fog, where no unit marks a place, only terrain told cells apart, so a point
        # like "the enemy's start" (a Spy Drone into the fog) was the one the overfit test could not memorise
        self.coord = coord
        self.plan_next = plan_next and v3
        self.n_bo = n_bo
        # (30 Oct) WHO to play like (the blueprint's player code): one learned vector per top player with enough
        # games (index player ids), index 0 = anyone. Training hides it in 20% of games so "anyone" works too
        self.players = list(players or []) if v3 else []
        # (30 Oct, v8) or HOW a player plays, learned from a few of their games' raw order logs (bot/style.py)
        self.style = bool(style) and v3
        # (v7, 4 Nov) z_rep: the plan's representation (Z_REPS, the two arms); spawn: where the player started, in
        # glob_in (Fourier features, as the entities' places) and on the map stem (its cell and every cell's offset from it)
        if z_rep not in Z_REPS:
            raise ValueError(f"z_rep {z_rep!r}: one of {Z_REPS}")
        if z_rep != "fixed" and (not v3 or plan_next):
            raise ValueError(f"z_rep {z_rep!r} needs v3 and no plan_next (its plan has no prefix pointer)")
        self.z_rep, self.spawn = (z_rep, bool(spawn)) if v3 else ("fixed", False)
        if self.z_rep == "alphastar" and n_bo != N_AS:
            raise ValueError(f"z_rep alphastar reads the first {N_AS} units and buildings: n_bo {N_AS}, not {n_bo}")
        self.map_stem = nn.Sequential(nn.Conv2d(S.PLANES + (2 if coord else 0) + (SPAWN_CH if self.spawn else 0)
                                                + (PLAN_MAP_CH if self.z_rep == "v2" else 0), 64, 3, padding=1), nn.GELU(),
                                      nn.Conv2d(64, 64, 3, padding=1), nn.GELU())
        self.map_down = nn.Sequential(nn.Conv2d(64, 96, 3, 2, 1), nn.GELU(), nn.Conv2d(96, 128, 3, 2, 1), nn.GELU(),
                                      nn.AdaptiveAvgPool2d(1), nn.Flatten())
        # (v7, 4 Nov) guard_arg: the arg head also picks a guard's mode (ARG_GUARD + GuardMode), as the UI's three guard buttons
        self.guard_arg = bool(guard_arg) and v2
        self.n_arg = net_n_arg(self)
        if v2:
            self.pw_in = nn.Linear(2 * S.MAX_POWERS + S.MAX_SCIENCES, 64)
            self.arg_head = mlp(d, d, self.n_arg)
            self.arg_emb = nn.Embedding(self.n_arg + 1, d)          # index 0 = none
        if v3:
            self.upgq_emb = nn.Embedding(n_upg + 1, 64)              # index 0 = none
            self.p3_in = nn.Linear(2 * S.MAX_SCIENCES + 2 * S.MAX_UPGRADES + 2 * S.MAX_POWERS, 64)
            self.queue_in = nn.Linear(64 + 2, 64)
            self.map_emb = nn.Embedding(n_maps + 1, 32)
            if self.z_rep != "v2":
                self.z_bo_in = nn.Linear(n_bo * 64, 128)            # in order: a build order is a sequence
            else:
                # (v7) z v2 (docs/Z_DIAGNOSIS_4NOV.md L171-185): a token per plan entry (what, its place in the plan, its
                # numbers ZV_FIELDS, its rotation bin), a 2-layer transformer (d 64) as the style encoder's, pooled into
                # glob_in; the next ZV_K open entries and the next open construct as an explicit window; a cross-attention
                # read from the core to the entries (content-based: an entry that never gets made does not block the ones
                # behind it); the next open constructs scattered onto the map stem (AlphaStar's scatter connection)
                self.zv_pos = nn.Embedding(N_BO, 64)
                self.zv_in = nn.Linear(ZV_FIELDS, 64)
                self.zv_ang = nn.Embedding(ANGLE_BINS + 1, 64)           # index 0 = no rotation
                zl = nn.TransformerEncoderLayer(64, 4, 128, dropout=0.0, batch_first=True, norm_first=True, activation="gelu")
                self.zv_enc = nn.TransformerEncoder(zl, 2, enable_nested_tensor=False)
                self.zv_out = nn.Linear(64, 128)
                self.zv_win = nn.Linear((ZV_K + 1) * 64, 64)
                self.zv_map = nn.Linear(64, PLAN_MAP_CH - 5)
                self.zv_q = nn.Linear(d, 64)
                self.zv_att = nn.MultiheadAttention(64, 4, batch_first=True)
                self.zwin_res, self.zatt_res = nn.Linear(64, d), nn.Linear(64, d)
                for lin in (self.zwin_res, self.zatt_res):          # zero: the plan's direct path into the core starts shut
                    nn.init.zeros_(lin.weight)
                    nn.init.zeros_(lin.bias)
            self.z_cum_in = nn.Linear(n_tmpl + n_upg, 64)
            if self.plan_next:
                self.z_next_in = nn.Linear(64, 64)                  # the plan's next entry (30 Oct night)
            if self.players:
                self.player_emb = nn.Embedding(len(self.players) + 1, 32)
            if self.style:
                self.style_enc = StyleEncoder(n_tmpl + n_upg)
        if events:
            # v4: what the player was told lately (announcer lines, radar blips): kind, where, how long ago, whose
            self.ev_emb = nn.Embedding(len(S.EVENTS) + 1, 16)
            self.ev_in = nn.Linear(16 + 4, 32)
        # (3 Nov) btn: the engine's button state (bot/buttons.py, button_codes), one of buttons.STATES per template and
        # upgrade, one-hot, a linear layer into glob_in, as AlphaStar's scalar encoder embeds available_actions (Vinyals et
        # al. 2019; DI-star scalar_encoder). btn = how many states (len(STATES)), 0 = none. view_mask: the data's view
        # (VIEW_MASK, view_file); no layer depends on it, and Policy views the live observation the same way
        self.btn, self.view_mask = int(btn), bool(view_mask)
        if self.btn:
            self.btn_in = nn.Linear((n_tmpl + n_upg) * self.btn, 64)
        # (v7) glob_in's width is its layout's (glob_layout, the one list warm_start copies by): the same sum as before for
        # every earlier model, and the v7 blocks counted in one place
        self.glob_in = nn.Linear(sum(w_ for _, w_ in glob_layout(self)), d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, layers)
        self.ckpt_encoder = False       # (5 Nov, memory) FastStep: the encoder's activations recomputed in the backward (encoder_recompute)
        self.core = mlp(2 * d, 2 * d, d)
        if memory:
            self.lstm = nn.LSTM(d, d, batch_first=True)          # the memory core: what it is in the middle of
        self.type_emb = nn.Embedding(T, d)
        self.type_head = mlp(d, d, T)
        # (30 Oct) delay_fine: "act next" as ONE CLASS PER FRAME (0..DELAY_MAX), as AlphaStar's delay head (one class per
        # game step). The 24 coarse bins were played at their lower edge: the overfit test drifted 10-47 frames early
        # within 8 orders (pro gaps 55/46/12/102/144 -> 45/45/12/90/120), into situations the pro never saw
        self.delay_fine = delay_fine
        self.delay_head = mlp(d, d, DELAY_MAX + 1 if delay_fine else len(DELAY_BINS))
        self.tmpl_head = mlp(d, d, n_tmpl)
        self.upg_head = mlp(d, d, n_upg)
        self.ctx_tmpl = nn.Linear(64, d)
        self.unit_q, self.unit_k = nn.Linear(d, d), nn.Linear(d, d)
        if pointer:
            # units one at a time, in row order, then "end": one exact sequence per set of units, so an order can be
            # "this one Dozer" (the per-unit yes/no head could not say "exactly one of these identical Dozers")
            self.end_key = nn.Parameter(torch.zeros(d))
            self.ptr_in = nn.Linear(d, d)
        # offset (29 Oct, the decision on the grid problem): the cell and sub-cell stay classes (where), and a
        # continuous offset inside the chosen sub-cell (+-1/2 of it) and inside the chosen rotation bin (+-1/2 bin)
        # makes the point and the angle exact. Without it a click is 2.2 world units off (median) and rotations 2.6
        # degrees: every grid-mode proof game diverged at its first building.
        self.offset = offset and v2
        if angle_bins:
            self.angle_head = mlp(d, d, angle_bins * (2 if self.offset else 1))
        self.sel_in = nn.Linear(d, d)
        self.tgt_q, self.tgt_k = nn.Linear(d, d), nn.Linear(d, d)
        self.ent_to_map = nn.Linear(d, 32)
        self.ctx_to_map = nn.Linear(d, 64)
        self.loc = nn.Sequential(nn.Conv2d(64 + 32 + 64, 96, 3, padding=1), nn.GELU(),
                                 nn.ConvTranspose2d(96, 48, 2, 2), nn.GELU(), nn.Conv2d(48, 1 + (LOC_SUB ** 2 * (3 if self.offset else 1) if v2 else 0), 3, padding=1))
        # (5 Nov, memory) the location head's convolutions recomputed in the backward (torch.utils.checkpoint, the same values):
        # bot/impala.py --recompute 1 sets this and ckpt_encoder, so --mb 3 fits its --gpu-cap-gb
        self.ckpt_loc = False
        # (4 Nov) angle_loc: a construct's rotation is drawn AFTER its click and reads where the click is: the AlphaStar order,
        # where every head gets the embedding of the choices drawn before it added to its context (Vinyals et al. 2019,
        # "autoregressive embedding"). Before, the rotation came from the template's context alone and the click never told
        # it which base it was in: its rotated mass was the same in both bases (-90: 0.37, 0: 0.13, 90: 0.11) where the pros'
        # differs (left base 0.08 at 113-203 deg, right base 0.59 at 90-180), and live War Factories faced away from the
        # enemy. The point's embedding is the location head's own inputs at that point (point_features: the map features
        # and the entities of its cell) and the point itself (the encoder's Fourier features); its last layer starts at
        # zero, so a model warm-started from one without it draws the same rotations until it is trained. False: as before.
        self.angle_loc = bool(angle_loc)
        if self.angle_loc:
            if not (angle_bins and v2):
                raise ValueError("angle_loc needs angle_bins and v2 (the click's sub-cell and offset)")
            self.angle_loc_in = mlp(32 + 64 + 32, d, d)
            nn.init.zeros_(self.angle_loc_in[2].weight)
            nn.init.zeros_(self.angle_loc_in[2].bias)
        if self.hist_split:
            # trainable: the production side. Warm start copies the parent's heads into the *_b ones (warm_start); adapt starts shut
            self.adapt = mlp(d, d, d)
            nn.init.zeros_(self.adapt[2].weight)
            nn.init.zeros_(self.adapt[2].bias)
            self.type_head_b = mlp(d, d, T)
            self.tmpl_head_b = mlp(d, d, n_tmpl)
            self.upg_head_b = mlp(d, d, n_upg)
            self.register_buffer("prod_idx", torch.tensor([OT[t] for t in PRODUCTION_TYPES], dtype=torch.long), persistent=False)
            if self.hist_split_enc:      # (split2) the blanked pass's own trunk copy (warm_start fills it from the parent's trunk)
                self.blank_trunk = nn.ParameterDict({n_.replace(".", "__"): nn.Parameter(p_.detach().clone())
                                                     for n_, p_ in self.named_parameters() if n_.split(".")[0] in TRUNK_MODULES})
            for n_, p_ in self.named_parameters():
                p_.requires_grad_(n_.split(".")[0] in SPLIT_TRAIN + ("blank_trunk",))
        # (12 Nov, memory-1011, the design review 4.7) seen: the record of what the player has seen of the enemy (bot/seen_mem.py), WIDTH
        # floats into the core. Built LAST, so every other parameter keeps its place (and an optimizer's state its order); 0 = none (cfg
        # without the key: every older model, bit for bit)
        self.seen = 0
        if seen:
            self.add_seen(seen)

    def add_seen(self, width: int) -> bool:
        """(memory-1011) The record's input layer, c += seen_in(x) * x[..., -1] (the flag): Linear(width, d), GELU, Linear(d, d) with the
        last layer at ZERO, so the net's outputs are bit-identical to the net without it (OpenAI Five's surgery, Berner et al. 2019). Its
        first layer is drawn from its own seeded generator (the global torch RNG is untouched). Also the surgery on a built net (the
        learner's --seen-mem, an actor's hot swap): False when the net already has it (of this width)."""
        from bot import seen_mem as SM
        width = int(width)
        if width != SM.WIDTH:
            raise ValueError(f"seen {width}: bot/seen_mem.py's record is {SM.WIDTH} wide")
        if getattr(self, "seen", 0):
            if self.seen != width:
                raise ValueError(f"this net reads a record of {self.seen}, not {width}")
            return False
        p0 = next(self.parameters())
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(SM.SEED)
            m = mlp(width, self.d, self.d)
        nn.init.zeros_(m[2].weight)
        nn.init.zeros_(m[2].bias)
        self.seen_in = m.to(device=p0.device, dtype=p0.dtype)
        self.seen = width
        return True

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        """(memory-1011) nn.Module's, plus one case: a net with the record input given a state without it (an older checkpoint; an actor
        whose LATEST went back to weights without it) gets every other weight strictly and the record layer at its start (built again:
        the last layer zero), so it plays exactly the older net. Every other missing or unexpected key still fails."""
        if strict and getattr(self, "seen", 0) and not any(str(k).startswith("seen_in.") for k in state_dict):
            w = self.seen
            del self.seen_in
            self.seen = 0
            self.add_seen(w)
            r = super().load_state_dict(state_dict, strict=False, assign=assign)
            bad = [k for k in r.missing_keys if not k.startswith("seen_in.")] + list(r.unexpected_keys)
            if bad:
                raise RuntimeError(f"Net.load_state_dict: missing or unexpected keys {bad[:6]}")
            return r
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    # -- the shared trunk
    def encode(self, b: dict):
        """(c, ents, m, xy). hist_split: c is (B, 2d) = [c of the real inputs | c of the same trunk with the timing inputs
        blanked]; both passes run without gradient (the trunk is frozen), ents, m, xy are the real pass's."""
        if not self.hist_split:
            return self._encode(b)
        with torch.no_grad():
            c, ents, m, xy = self._encode(b)
            if not self.hist_split_enc:
                cb = self._encode(blank_hist_fields(dict(b), "all"))[0]
        if self.hist_split_enc:      # the trainable copy: grad flows to net.blank_trunk only (the originals are frozen)
            cb = self._encode_blank(blank_hist_fields(dict(b), "all"))
        return torch.cat([c, cb], -1), ents, m, xy

    def _encode_blank(self, b: dict):
        """c of the blanked inputs through the trunk copy blank_trunk: Net._encode run with those parameters swapped in."""
        net = self

        class _Enc(nn.Module):
            def __init__(s):
                super().__init__()
                s.net = net

            def forward(s, bb):
                return s.net._encode(bb)[0]
        over = {"net." + k.replace("__", "."): v for k, v in self.blank_trunk.items()}
        return torch.func.functional_call(_Enc(), over, (b,))

    def real(self, c):
        """The real-input part of an encode() / remember() vector (c itself for a net without hist_split)."""
        return c[..., :self.d] if self.hist_split else c

    def _encode(self, b: dict):
        ent = b["ent"]
        valid = b["valid"]
        tm = ((b["etmpl"] if self.v3 and "etmpl" in b else ent[..., E("template")].long()) + 1).clamp(0, self.n_tmpl)
        rel = ent[..., E("relation")].long().clamp(0, 3)
        anti = ent[..., E("antimask")].long()
        bits = ((anti[..., None] >> torch.arange(8, device=ent.device)) & 1).float()
        # (5 Nov, perf) x and y are neighbours: a slice; the fields by a kept device index (a Python list index is a host sync)
        xy = ent[..., E("x"):E("x") + 2].clamp(-0.1, 1.1)
        cont = dev_const("cont:" + ",".join(map(str, self.cont)), self.cont, ent.device)
        four = torch.cat([torch.sin(xy[..., :, None] * self.freq), torch.cos(xy[..., :, None] * self.freq)], -1).flatten(-2)
        feats = [self.tmpl_emb(tm), self.rel_emb(rel), symlog(ent.index_select(-1, cont)), bits, b["umask"][..., None].float(), four]
        if self.history:
            feats += [(b["since"] / 600.0)[..., None], self.ltype_emb(b["ltype"])]
        feats = torch.cat(feats, -1)
        x = self.ent_in(feats)
        sc = b["scalars"]
        fac = self.fac_emb(sc[:, S.SCALAR.index("faction")].long().clamp(0, 39))
        efac = self.fac_emb(sc[:, S.SCALAR.index("enemy_faction")].long().clamp(0, 39))
        pl = b["planes"].float() / 255.0
        if self.coord:
            B_, _, H_, W_ = pl.shape
            ys = torch.linspace(-1, 1, H_, device=pl.device).view(1, 1, H_, 1).expand(B_, 1, H_, W_)
            xs = torch.linspace(-1, 1, W_, device=pl.device).view(1, 1, 1, W_).expand(B_, 1, H_, W_)
            pl = torch.cat([pl, xs.to(pl.dtype), ys.to(pl.dtype)], 1)
        zv = self.plan_v2(b) if self.z_rep == "v2" else None        # (v7) (pooled, window, map channels, entries, real)
        if self.spawn:
            pl = torch.cat([pl, self.spawn_map(b["spawn"].float(), pl.shape[-2], pl.shape[-1]).to(pl.dtype)], 1)
        if zv is not None:
            pl = torch.cat([pl, zv[2].to(pl.dtype)], 1)
        m = self.map_stem(pl)
        g = [symlog(sc), fac, efac, self.prev_emb(b["prev"]), torch.log1p(b["gap"])[:, None], self.won_emb(b["won"]), self.map_down(m)]
        if self.history:
            g.append(torch.log1p(b["counts"]))
        if self.v2:
            pw = b["powers"].float()
            g.append(self.pw_in(torch.cat([pw.clamp(-1, 1), (pw >= 0).float(), b["sciences"].float()], -1)))
        if self.v3:
            g += self.encode_v3(b, zv)
        if self.btn:
            g.append(self.btn_in(F.one_hot(b["btn"].long().clamp(0, self.btn - 1), self.btn).flatten(1).float()))
        g = self.glob_in(torch.cat(g, -1))
        tokens = torch.cat([g[:, None], x], 1)
        pad = torch.cat([torch.zeros_like(valid[:, :1]), ~valid], 1)
        if self.ckpt_encoder and torch.is_grad_enabled():
            h = encoder_recompute(self.encoder, tokens, pad)
        else:
            h = self.encoder(tokens, src_key_padding_mask=pad)
        h = torch.nan_to_num(h)
        lim = torch.full_like(h[..., :1], TOKEN_NORM_E, dtype=torch.float32)
        lim[:, 0] = TOKEN_NORM_G
        h = h * (lim / h.float().norm(dim=-1, keepdim=True).clamp(min=1e-6)).clamp(max=1.0).to(h.dtype)
        ents = h[:, 1:] * valid[..., None]
        mean = ents.sum(1) / valid.sum(1, keepdim=True).clamp(min=1)
        c = self.core(torch.cat([h[:, 0], mean], -1))
        if self.seen and "seen" in b:       # (memory-1011) the record (bot/seen_mem.py), gated by its flag: a tape without it reads zeros
            sx = b["seen"].to(c.dtype)
            c = c + self.seen_in(sx) * sx[:, -1:]
        if zv is not None:
            c = c + self.plan_read(c, zv)
        return c, ents, m, xy

    # -- (v7) the plan's representations and the start
    def spawn_map(self, sp: torch.Tensor, H: int, W: int) -> torch.Tensor:
        """(B, SPAWN_CH, H, W): the start's cell (1 there), and each cell's offset from the start (x, y), all 0 without a
        start (has 0). Planes are rows y, columns x, as the coord planes; cell centres (j + 0.5) / W."""
        B = sp.shape[0]
        hs = sp[:, 2:3]
        cx = (sp[:, 0] * W).floor().long().clamp(0, W - 1)
        cy = (sp[:, 1] * H).floor().long().clamp(0, H - 1)
        one = torch.zeros(B, H * W, device=sp.device, dtype=sp.dtype)
        one.scatter_(1, (cy * W + cx)[:, None], 1.0)
        xs = (torch.arange(W, device=sp.device, dtype=sp.dtype) + 0.5) / W
        ys = (torch.arange(H, device=sp.device, dtype=sp.dtype) + 0.5) / H
        dx = (xs[None, None, :] - sp[:, 0, None, None]).expand(B, H, W)
        dy = (ys[None, :, None] - sp[:, 1, None, None]).expand(B, H, W)
        return torch.stack([one.view(B, H, W), dx, dy], 1) * hs[:, :, None, None]

    def plan_v2(self, b: dict):
        """(v7, z_rep v2) The plan's entries -> (pooled (B, 128), window (B, 64), map channels (B, PLAN_MAP_CH, MAP_GRID,
        MAP_GRID), entries (B, N, 64), real (B, N)). An entry is real when it is in the plan and the plan is on (z_on);
        its fields are as Z_DIAGNOSIS 5.1 (ZV_FIELDS, in plan_v7's units: seconds, map fractions, radians), each multiplied
        by whether the plan has it (zv_has: time, place, rotation, cost; training drops them, PlanFeeder)."""
        op, idx = b["zv_op"].long(), b["zv_idx"].long()
        B, N = op.shape
        on = b["z_on"].float() if "z_on" in b else torch.ones(B, device=op.device)
        real = (op > 0) & (on[:, None] > 0.5)
        done = b["zv_done"].bool() & real
        has = b["zv_has"].float()
        h_t, h_xy, h_a, h_c = has[..., 0], has[..., 1], has[..., 2], has[..., 3]
        t, now = b["zv_t"].float(), b["zv_now"].float()[:, None]
        x, y = b["zv_xy"][..., 0].float(), b["zv_xy"][..., 1].float()
        ang = b["zv_ang"].float()
        sp = b["spawn"].float() if self.spawn else torch.zeros(B, 3, device=op.device)     # the offsets need the start input
        sx, sy, hs = sp[:, 0:1], sp[:, 1:2], sp[:, 2:3]
        fields = torch.stack([symlog((t - now) / 30.0) * h_t, torch.log1p(t.clamp(min=0) / 60.0) * h_t, h_t,
                              x * h_xy, y * h_xy, (x - sx) * h_xy * hs, (y - sy) * h_xy * hs, h_xy,
                              torch.sin(ang) * h_a, torch.cos(ang) * h_a, h_a,
                              torch.log1p(b["zv_cost"].float().clamp(min=0) / 100.0) * h_c, h_c,
                              torch.log1p(b["zv_rank"].float()), done.float(), (op == 1).float(), (op == 3).float(),
                              real.float()], -1)
        what = torch.where((op == 3)[..., None], self.upgq_emb((idx + 1).clamp(0, self.n_upg)),
                           self.tmpl_emb((idx + 1).clamp(0, self.n_tmpl)))
        abin = torch.where(h_a > 0, angle_bin(ang) + 1, torch.zeros_like(op))
        tok = what + self.zv_pos(torch.arange(N, device=op.device))[None] + self.zv_in(fields.to(what.dtype)) + self.zv_ang(abin)
        tok = tok * real[..., None].to(tok.dtype)
        pad = ~real
        pad[:, 0] = False                       # a plan with no entry (z off): one blank token, never an all-masked row
        h = torch.nan_to_num(self.zv_enc(tok, src_key_padding_mask=pad)) * real[..., None].to(tok.dtype)
        n_real = real.sum(1, keepdim=True)
        anyr = (n_real > 0).to(h.dtype)
        pooled = self.zv_out(h.sum(1) / n_real.clamp(min=1).to(h.dtype)) * anyr
        # the window: the first ZV_K open entries in plan order, then the first open construct
        open_ = real & ~done
        k_open = open_.long().cumsum(1) - 1
        sel = open_ & (k_open < ZV_K)
        slot = torch.where(sel, k_open, torch.full_like(k_open, ZV_K))
        win = torch.zeros(B, ZV_K + 1, h.shape[-1], device=h.device, dtype=h.dtype)
        win.scatter_add_(1, slot[..., None].expand(B, N, h.shape[-1]), h * sel[..., None].to(h.dtype))
        oc = open_ & (op == 1)
        first_c = oc.long().argmax(1)
        nxt = h[torch.arange(B, device=h.device), first_c] * oc.any(1)[:, None].to(h.dtype)
        window = self.zv_win(torch.cat([win[:, :ZV_K].flatten(1), nxt], -1)) * anyr
        # the map: the next ZV_K open constructs with a place, weighted (K - i) / K, at their cell
        ocp = oc & (h_xy > 0)
        k_c = ocp.long().cumsum(1) - 1
        selm = ocp & (k_c < ZV_K)
        wgt = ((ZV_K - k_c).clamp(min=0).to(h.dtype) / ZV_K) * selm.to(h.dtype)
        G = MAP_GRID
        fx, fy = (x.clamp(0, 1 - 1e-6) * G), (y.clamp(0, 1 - 1e-6) * G)
        cell = fy.floor().long() * G + fx.floor().long()
        vals = torch.cat([torch.stack([wgt, torch.sin(ang) * h_a * wgt, torch.cos(ang) * h_a * wgt,
                                       (fx - fx.floor()) * wgt, (fy - fy.floor()) * wgt], -1).to(h.dtype),
                          self.zv_map(h) * wgt[..., None]], -1)
        pm = torch.zeros(B, G * G, PLAN_MAP_CH, device=h.device, dtype=h.dtype)
        pm.scatter_add_(1, torch.where(selm, cell, torch.zeros_like(cell))[..., None].expand(B, N, PLAN_MAP_CH), vals)
        return pooled, window, pm.permute(0, 2, 1).reshape(B, PLAN_MAP_CH, G, G), h, real

    def plan_read(self, c: torch.Tensor, zv) -> torch.Tensor:
        """(v7, z_rep v2) The plan's direct path into the core vector: its window, and a cross-attention read from c to the
        entries (Z_DIAGNOSIS 5.2: "cross-attention from the core c to the entries, or the next-K window"; both, since a
        window of the first K open entries stops moving once K entries are never made). Both layers start at zero."""
        _, window, _, h, real = zv
        pad = ~real
        pad[:, 0] = False
        q = self.zv_q(c)[:, None].to(h.dtype)
        att, _ = self.zv_att(q, h, h, key_padding_mask=pad, need_weights=False)
        att = torch.nan_to_num(att[:, 0]) * real.any(1)[:, None].to(att.dtype)
        return self.zwin_res(window.to(c.dtype)) + self.zatt_res(att.to(c.dtype))

    def encode_v3(self, b: dict, zv=None) -> list:
        """The rest of the screen (sciences, upgrades, the enemy's timers, the production queue), the map, the start
        money, and the plan."""
        ep, up = b["enemy_powers"].float(), b["upgrades"]
        # the enemy's sciences stay blank (29 Oct: a player never sees them; the "purchased" messages in our
        # films are the observer view). Of the enemy's general, a player sees the public timers (enemy_powers)
        p3 = self.p3_in(torch.cat([b["own_sci"].float(), torch.zeros_like(b["enemy_sci"], dtype=torch.float32), (up == 1).float(), (up == 2).float(),
                                   ep.clamp(-1, 1), (ep >= 0).float()], -1))
        qk, qi = b["q_kind"], b["q_idx"]
        qe = torch.where((qk == 1)[..., None], self.tmpl_emb((qi + 1).clamp(0, self.n_tmpl)), self.upgq_emb((qi + 1).clamp(0, self.n_upg)))
        qf = self.queue_in(torch.cat([qe, b["q_prog"].float()[..., None], (qk == 2).float()[..., None]], -1)) * (qk > 0)[..., None]
        zn = zw = None
        if self.z_rep == "v2":
            zb, zw = zv[0], zv[1]               # (v7) pooled entries and the window; plan_v2 zeroes them with z off (real)
        else:
            # "fixed": the first n_bo things; (v7) "alphastar": the first N_AS units and buildings of the whole plan
            bo = first_units(b["z_bo"]) if self.z_rep == "alphastar" else b["z_bo"][:, :self.n_bo]
            zk, zi = bo[..., 0], bo[..., 1]
            ze = torch.where((zk == 1)[..., None], self.tmpl_emb((zi + 1).clamp(0, self.n_tmpl)),
                             self.upgq_emb((zi + 1).clamp(0, self.n_upg))) * (zk > 0)[..., None]
            if self.plan_next:
                # what is left of the plan (entries already made blanked) and its next entry, explicitly (30 Oct night)
                left = (zk > 0) & ~b["z_done"][:, :self.n_bo]
                ze = ze * left[..., None]
                first = left.float().argmax(1)
                zn = self.z_next_in(ze[torch.arange(ze.shape[0], device=ze.device), first]) * left.any(1)[:, None]
            zb = self.z_bo_in(ze.flatten(1))
        zc = self.z_cum_in(b["z_cum"].float())
        if "z_on" in b:
            on = b["z_on"][:, None]
            oc = b["z_on_cum"][:, None] if "z_on_cum" in b else on      # (3 Nov) independent drop of the statistic (Streams z_keep)
            zb, zc = zb * on.to(zb.dtype), zc * oc.to(zc.dtype)
            zn = zn * on.to(zn.dtype) if zn is not None else None
            zw = zw * on.to(zw.dtype) if zw is not None else None
        out = [p3, qf.sum(1), self.map_emb(b["map"].clamp(0, self.n_maps)), torch.log1p(b["cash"] / 1000.0)[:, None], zb]
        if zw is not None:
            out.append(zw)
        out.append(zc)
        if zn is not None:
            out.append(zn)
        if self.spawn:
            # (v7) the start, as the entities' places are read (Fourier features of x and y); 0 without one
            sp = b["spawn"].float()
            sxy = sp[:, :2].clamp(-0.1, 1.1)
            four = torch.cat([torch.sin(sxy[..., None] * self.freq), torch.cos(sxy[..., None] * self.freq)], -1).flatten(1)
            out.append((four * sp[:, 2:3]).to(zb.dtype))
        if self.players:
            pid = b["pid"] if "pid" in b else torch.zeros(zb.shape[0], dtype=torch.long, device=zb.device)
            out.append(self.player_emb(pid.clamp(0, len(self.players))))
        if self.style:
            if "style_tok_u" in b:     # one vector per distinct game in the batch, then to its rows
                out.append(self.style_enc(b["style_tok_u"].long(), b["style_k_u"])[b["style_inv"]].to(zb.dtype))
            else:
                out.append(torch.zeros(zb.shape[0], 32, device=zb.device, dtype=zb.dtype))
        if self.events:
            ev = b["events"].float()
            kind = ev[..., 0].round().long().clamp(0, len(S.EVENTS))
            f = self.ev_in(torch.cat([self.ev_emb(kind), ev[..., 1:3], (ev[..., 3:4] / 10.0), ev[..., 4:5]], -1))
            out.append((f * (kind > 0)[..., None]).sum(1))
        return out

    def remember(self, c, B: int, T: int, state=None):
        """The memory core over B games x T decisions in order (state: the LSTM's, carried in from the previous T)."""
        if self.hist_split:            # the memory core is the real pass's; the blanked pass has no memory (no history channel)
            cr, cb = c[..., :self.d], c[..., self.d:]
            with torch.no_grad(), torch.autocast("cuda", enabled=False):
                y, state = self.lstm(cr.float().reshape(B, T, -1), state)
            return torch.cat([cr + y.reshape(B * T, -1).to(cr.dtype), cb], -1), state
        with torch.autocast("cuda", enabled=False):
            y, state = self.lstm(c.float().reshape(B, T, -1), state)
        return c + y.reshape(B * T, -1).to(c.dtype), state

    def type_logits(self, c, omask=None):
        """The type head's logits for an encode() / remember() vector. hist_split: non-production logits are the parent's; the
        production ones are the parent's mass over the ALLOWED production types (logsumexp; omask: the rows' order mask, None = all
        allowed) times the allocation of the blanked pass over the same types, so the mask changes nothing outside production."""
        if not self.hist_split:
            return self.type_head(c)
        cr, cb = c[..., :self.d], c[..., self.d:]
        with torch.no_grad():
            lr = self.type_head(cr).float()
        lb = self.type_head_b(cb + self.adapt(cb)).float()
        P = self.prod_idx
        ok = torch.ones_like(lr[:, P], dtype=torch.bool) if omask is None else omask[:, P].bool()
        use = ok | ~ok.any(1, keepdim=True)       # no production type allowed: finite placeholders (the where below keeps the parent's)
        mass = torch.logsumexp(lr[:, P].masked_fill(~use, float("-inf")), 1, keepdim=True)
        alloc = torch.log_softmax(lb[:, P].masked_fill(~use, float("-inf")), 1)
        out = lr.clone()
        out[:, P] = torch.where(ok, mass + alloc, lr[:, P])
        return out

    def scatter_entities(self, ents, xy, valid):
        B, L, _ = ents.shape
        cell = ((xy[..., 1] * MAP_GRID).long().clamp(0, MAP_GRID - 1) * MAP_GRID + (xy[..., 0] * MAP_GRID).long().clamp(0, MAP_GRID - 1))
        f = self.ent_to_map(ents) * valid[..., None]
        grid = torch.zeros(B, MAP_GRID * MAP_GRID, f.shape[-1], device=ents.device, dtype=f.dtype)
        grid.scatter_add_(1, cell[..., None].expand_as(f), f)
        return grid.transpose(1, 2).reshape(B, -1, MAP_GRID, MAP_GRID)

    # -- the unit pointer
    def unit_step_logits(self, ctx, ents, um, prefix_sum, count, last, taken=None, end_bias: float = 0.0):
        """Logits over rows + END for one or more steps. prefix_sum/count: the units chosen so far (sum of their
        embeddings, how many); last: the last chosen row (-1 none). A row is allowed if it can take orders and comes
        after the last chosen row; END needs at least one unit chosen.
        taken (5 Nov, UNIT_ORDERS "any"): (B, K, L) the rows chosen before each step; given, a row is allowed if it can take
        orders and is not taken yet, in any order (`last` is then not read). The query reads the mean of the chosen rows
        (a set), so the logits are the same under both rules; only the mask differs (docs/V7_REGRESSION.md cause 2).
        end_bias (5 Nov, round 2): nats added to the END logit (> 0 stops sooner); 0 leaves the logits untouched."""
        B, L, d = ents.shape
        keys = torch.cat([self.unit_k(ents), self.end_key.to(ents.dtype).expand(B, 1, d)], 1)          # (B, L+1, d)
        prefix = prefix_sum / count.clamp(min=1).unsqueeze(-1).to(prefix_sum.dtype)
        q = self.unit_q(ctx.unsqueeze(1) + self.ptr_in(prefix))                                         # (B, K, d)
        logits = torch.matmul(q, keys.transpose(1, 2)) / math.sqrt(self.d)                            # (B, K, L+1)
        if end_bias:
            logits = torch.cat([logits[..., :L], logits[..., L:] + float(end_bias)], -1)
        if taken is not None:
            row_ok = um.unsqueeze(1) & ~taken
        else:
            rows = torch.arange(L, device=ents.device)
            row_ok = um.unsqueeze(1) & (rows.view(1, 1, L) > last.unsqueeze(-1))
        end_ok = (count >= 1).unsqueeze(-1)
        return logits, torch.cat([row_ok, end_ok], -1)

    def unit_teacher(self, ctx, ents, um, seq, forbid=None, order: str = "asc", end_bias: float = 0.0):
        """All steps at once for known sequences seq (B, K) of rows, -1 padded: logits and masks for steps 0..K (step k
        chooses the k-th unit or END). order (UNIT_ORDERS): "asc" (training, and play before 5 Nov) the rows in ascending
        order, each step only rows after the last; "any" (5 Nov) the rows in the order they were drawn, each step any row
        not chosen before it, as unit_decode(order="any") draws them. forbid (31 Oct, one sequence only): chosen rows -> the
        one row that may not be chosen next, or None; the same veto unit_decode applies when it draws."""
        if order not in UNIT_ORDERS:
            raise ValueError(f"units order {order!r}: one of {UNIT_ORDERS}")
        B, L, d = ents.shape
        K = seq.shape[1]
        e_pad = torch.cat([ents, torch.zeros(B, 1, d, device=ents.device, dtype=ents.dtype)], 1)
        idx = torch.where(seq >= 0, seq, L)
        chosen = e_pad.gather(1, idx.unsqueeze(-1).expand(B, K, d))
        prefix_sum = torch.cat([torch.zeros(B, 1, d, device=ents.device, dtype=ents.dtype), chosen.cumsum(1)], 1)
        count = (seq >= 0).long().cumsum(1)
        count = torch.cat([torch.zeros(B, 1, dtype=torch.long, device=ents.device), count], 1)
        last = torch.cat([torch.full((B, 1), -1, dtype=torch.long, device=ents.device), seq], 1)
        taken = None
        if order == "any":
            hot = torch.zeros(B, K + 1, L + 1, dtype=torch.bool, device=ents.device)
            hot[:, 1:].scatter_(2, idx.unsqueeze(-1), True)
            taken = (hot.long().cumsum(1) > 0)[..., :L]          # step k: the rows of seq[:, :k]
        logits, mask = self.unit_step_logits(ctx, ents, um, prefix_sum, count, last, taken, end_bias)
        if forbid is not None:
            for j in range(mask.shape[1]):
                f = forbid([int(x) for x in seq[0, :j] if x >= 0])
                if f is not None and f < mask.shape[2] - 1:
                    mask[0, j, f] = False
        return logits, mask

    def unit_decode(self, ctx, ents, um, gen=None, temp: float = 1.0, greedy: bool = False, max_units: int = 32, forbid=None,
                    order: str = "asc", end_bias: float = 0.0):
        """Choose units step by step (sampled, or greedy). Returns seq (B, max_units) -1 padded and its log-prob.
        order (UNIT_ORDERS): "asc" each step only rows after the last pick; "any" (5 Nov) any row not picked yet, so a
        first pick above a group's lowest row no longer cuts the rows below it (docs/V7_REGRESSION.md cause 2).
        end_bias (5 Nov, round 2): nats added to the END logit at every step (unit_step_logits); 0 = before."""
        if order not in UNIT_ORDERS:
            raise ValueError(f"units order {order!r}: one of {UNIT_ORDERS}")
        B, L, d = ents.shape
        dev = ents.device
        seq = torch.full((B, max_units), -1, dtype=torch.long, device=dev)
        prefix_sum = torch.zeros(B, 1, d, device=dev, dtype=ents.dtype)
        count = torch.zeros(B, 1, dtype=torch.long, device=dev)
        last = torch.full((B, 1), -1, dtype=torch.long, device=dev)
        taken = torch.zeros(B, 1, L, dtype=torch.bool, device=dev) if order == "any" else None
        done = ~um.any(1)
        lp = torch.zeros(B, device=dev)
        for k in range(max_units):
            logits, mask = self.unit_step_logits(ctx, ents, um, prefix_sum, count, last, taken, end_bias)
            if forbid is not None:
                f = forbid([int(x) for x in seq[0, :k] if x >= 0])
                if f is not None and f < L:
                    mask[:, 0, f] = False
            lg = logits[:, 0].float().masked_fill(~mask[:, 0], -1e9)
            if greedy:
                ch = lg.argmax(-1)
            else:
                ch = torch.multinomial(torch.softmax(lg / temp, -1), 1, generator=gen).squeeze(-1)
            lp = lp + torch.where(done, torch.zeros_like(lp), torch.log_softmax(lg, -1).gather(1, ch[:, None]).squeeze(1))
            stop = done | (ch == L)
            pick = ~stop
            seq[:, k] = torch.where(pick, ch, seq[:, k])
            e = ents.gather(1, ch.clamp(max=L - 1).view(B, 1, 1).expand(B, 1, d))
            prefix_sum = prefix_sum + e * pick.view(B, 1, 1).to(e.dtype)
            count = count + pick.view(B, 1).long()
            last = torch.where(pick.view(B, 1), ch.view(B, 1), last)
            if taken is not None:
                taken = taken | (F.one_hot(ch.clamp(max=L - 1), L).bool() & pick.view(B, 1)).view(B, 1, L)
            done = stop
            if bool(done.all()):
                break
        return seq, lp

    # -- the heads, given (true or sampled) earlier choices
    def heads(self, c, ents, m, xy, valid, typ, tmpl, units_hot, arg=None, need_loc: bool = True, point=None):
        """point (4 Nov, angle_loc models only): the click (B, 2) map fractions the rotation is read at (training: the label's;
        play draws the click first and calls angle_at itself). Without a point an angle_loc model gives no "angle"."""
        cb = None
        if self.hist_split:            # (it10 split) c = [real | blanked pass]: every head but the template and upgrade ones reads the real part
            c, cb = c[..., :self.d], c[..., self.d:]
        ctx = c + self.type_emb(typ)
        out = {"delay": self.delay_head(ctx), "tmpl": self.tmpl_head(ctx), "upg": self.upg_head(ctx)}
        if cb is not None:
            ctxb = cb + self.adapt(cb) + self.type_emb(typ)
            out["tmpl"], out["upg"] = self.tmpl_head_b(ctxb), self.upg_head_b(ctxb)
        if self.v2:
            out["arg"] = self.arg_head(ctx)
            if arg is not None:
                ctx = ctx + self.arg_emb((arg + 1).clamp(0, self.n_arg))
        has_t = (tmpl >= 0) & torch.isin(typ, dev_const("TEMPLATE+cancel_unit", sorted(TEMPLATE | {OT["cancel_unit"]}), typ.device))
        ctx = ctx + self.ctx_tmpl(self.tmpl_emb((tmpl + 1).clamp(0, self.n_tmpl))) * has_t[:, None]
        out["ctx_units"] = ctx
        if self.angle_bins and self.angle_loc:
            out["ctx_angle"] = ctx
            if point is not None:
                out["angle"], ao = self.angle_at(ctx, m, ents, xy, valid, point)
                if ao is not None:
                    out["angle_off"] = ao
        elif self.angle_bins:
            a = self.angle_head(ctx)
            out["angle"] = a[:, :self.angle_bins]
            if self.offset:
                out["angle_off"] = 0.5 * torch.tanh(a[:, self.angle_bins:])     # (B, bins): +-1/2 bin around each
        if not self.pointer:
            out["units"] = (self.unit_q(ctx)[:, None] * self.unit_k(ents)).sum(-1) / math.sqrt(self.d)
        sel = (ents * units_hot[..., None]).sum(1) / units_hot.sum(1, keepdim=True).clamp(min=1)
        ctx = ctx + self.sel_in(sel)
        out["target"] = (self.tgt_q(ctx)[:, None] * self.tgt_k(ents)).sum(-1) / math.sqrt(self.d)
        if not need_loc:          # (31 Oct) play's earlier calls read no point: the location conv was 2/3 of a decision
            return out
        B = c.shape[0]
        mp = torch.cat([m, self.scatter_entities(ents, xy, valid), self.ctx_to_map(ctx)[..., None, None].expand(B, 64, MAP_GRID, MAP_GRID)], 1)
        if self.ckpt_loc and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint
            full = checkpoint(self.loc, mp, use_reentrant=False, preserve_rng_state=False)
        else:
            full = self.loc(mp)
        out["loc"] = full[:, 0].flatten(1)
        out["loc_feat"] = full[:, 1:].flatten(2)                    # (B, 192, cells): read at one cell by sub_at
        return out

    def sub_at(self, feat: torch.Tensor, cells: torch.Tensor):
        """The sub-cell logits (n, LOC_SUB^2) and offsets (n, 2, LOC_SUB^2) at one cell per row. (30 Oct night: computing
        these channels only at that cell was measured SLOWER on the 3060 Ti, 554 vs 756 decisions/s; the full conv stays)"""
        n, S2 = feat.shape[0], LOC_SUB ** 2
        res = feat.gather(2, cells.view(-1, 1, 1).expand(-1, feat.shape[1], 1)).squeeze(2)
        off = 0.5 * torch.tanh(res[:, S2:].reshape(n, 2, S2)) if self.offset else None
        return res[:, :S2], off

    def point_features(self, m, ents, xy, valid, point):
        """(4 Nov, angle_loc) What the net has at a point (B, 2 map fractions): the point itself (the Fourier features the
        encoder gives every entity's position), the map features of its MAP_GRID cell (map_stem, the location head's input
        there) and the entities in that cell (ent_to_map summed, as scatter_entities gives the location head). (B, 128)."""
        p = point.float().clamp(-0.1, 1.1)
        four = torch.cat([torch.sin(p[..., :, None] * self.freq), torch.cos(p[..., :, None] * self.freq)], -1).flatten(-2)
        cx = (p[:, 0] * MAP_GRID).long().clamp(0, MAP_GRID - 1)
        cy = (p[:, 1] * MAP_GRID).long().clamp(0, MAP_GRID - 1)
        mf = m[torch.arange(p.shape[0], device=m.device), :, cy, cx]
        ecell = (xy[..., 1] * MAP_GRID).long().clamp(0, MAP_GRID - 1) * MAP_GRID + (xy[..., 0] * MAP_GRID).long().clamp(0, MAP_GRID - 1)
        here = (ecell == (cy * MAP_GRID + cx)[:, None]) & valid.bool()
        ef = (self.ent_to_map(ents) * here[..., None].to(ents.dtype)).sum(1)
        return torch.cat([four, mf.float(), ef.float()], -1)

    def angle_from(self, ctx, pf):
        """The rotation logits (B, bins) and offsets (B, bins, or None) from the context and point_features."""
        a = self.angle_head(ctx + self.angle_loc_in(pf).to(ctx.dtype))
        return a[:, :self.angle_bins], (0.5 * torch.tanh(a[:, self.angle_bins:]) if self.offset else None)

    def angle_at(self, ctx, m, ents, xy, valid, point):
        """(4 Nov, angle_loc) The rotation at a click: ctx = heads()' "ctx_angle", point (B, 2) map fractions."""
        return self.angle_from(ctx, self.point_features(m, ents, xy, valid, point))

    def angle_at_points(self, ctx, m, ents, xy, valid, points):
        """(4 Nov, angle_loc) angle_at for ONE state (batch 1) at n points (n, 2): the rotation logits (n, bins) and offsets.
        The features are point_features' (tests/test_angle_loc.py checks the two agree), with the entities' map features
        computed once and summed per cell by a matmul (point_features on n expanded copies would hold n x entities x 32)."""
        p = points.float().clamp(-0.1, 1.1)
        four = torch.cat([torch.sin(p[..., :, None] * self.freq), torch.cos(p[..., :, None] * self.freq)], -1).flatten(-2)
        cx = (p[:, 0] * MAP_GRID).long().clamp(0, MAP_GRID - 1)
        cy = (p[:, 1] * MAP_GRID).long().clamp(0, MAP_GRID - 1)
        mf = m[0][:, cy, cx].T
        ecell = (xy[0, :, 1] * MAP_GRID).long().clamp(0, MAP_GRID - 1) * MAP_GRID + (xy[0, :, 0] * MAP_GRID).long().clamp(0, MAP_GRID - 1)
        here = (ecell[None, :] == (cy * MAP_GRID + cx)[:, None]) & valid[0].bool()[None, :]
        e = self.ent_to_map(ents)[0]
        ef = here.to(e.dtype) @ e
        return self.angle_from(ctx, torch.cat([four, mf.float(), ef.float()], -1))


# ---------------------------------------------------------------- shared by training, play and practice

def unit_sequence(units: torch.Tensor, um: torch.Tensor, max_units: int = 32) -> torch.Tensor:
    """The order's units as the pointer chooses them: rows that can take orders, unique, ascending, -1 padded."""
    B, L = um.shape
    hot = torch.zeros(B, L + 1, dtype=torch.bool, device=units.device)
    hot.scatter_(1, torch.where((units >= 0) & (units < L), units, L), True)
    hot = hot[:, :L] & um
    rows = torch.arange(L, device=units.device).expand(B, L)
    key = torch.where(hot, rows, L + rows)                       # chosen rows first, in row order
    order = key.argsort(1)[:, :max_units]
    taken = hot.gather(1, order)
    return torch.where(taken, order, torch.full_like(order, -1))


def template_allowed(net: "Net", b: dict, typ: torch.Tensor) -> torch.Tensor:
    """What an order may make: a build order the buildings a worker can make, a train order what a factory can.
    (The old mask let a build order pick a Dozer: the game refused it, "can't make".)"""
    B_ = typ.shape[0]
    if "bkind" not in b:
        allowed = torch.zeros(B_, net.n_tmpl + 1, dtype=torch.bool, device=typ.device)
        allowed.scatter_(1, (b["buildable"] + 1).clamp(0, net.n_tmpl), True)
        return allowed[:, 1:]
    want = torch.where(typ == OT["construct"], 1, 2).unsqueeze(1)
    ok = (b["bkind"] == want) & (b["buildable"] >= 0)
    allowed = torch.zeros(B_, net.n_tmpl + 1, dtype=torch.bool, device=typ.device)
    allowed.scatter_(1, torch.where(ok, b["buildable"] + 1, 0).clamp(0, net.n_tmpl), ok)
    allowed[:, 0] = False
    return allowed[:, 1:]


def angle_bin(angle: torch.Tensor) -> torch.Tensor:
    step = 2 * math.pi / ANGLE_BINS
    return torch.round(angle / step).long() % ANGLE_BINS


def bin_angle(k: int, off: float = 0.0) -> float:
    """The angle of rotation bin k, plus off (in bins, +-1/2: the offset head) inside it."""
    a = (k + off) * 2 * math.pi / ANGLE_BINS
    return a - 2 * math.pi if a > math.pi else a


def angle_residual(angle: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Where an angle lies inside its bin k, in bins (-1/2..1/2)."""
    step = 2 * math.pi / ANGLE_BINS
    d = torch.remainder(angle - k.float() * step + math.pi, 2 * math.pi) - math.pi
    return (d / step).clamp(-0.5, 0.5)


def label_point(net, b: dict):
    """(4 Nov, angle_loc) The point the rotation reads in training and evaluation: the label's click (teacher forcing, as the
    sub-cell reads the label's cell). None for a model without angle_loc."""
    if not getattr(net, "angle_loc", False) or "x" not in b:
        return None
    return torch.stack([b["x"], b["y"]], 1).float()


def angle_rows(net, b: dict, typ: torch.Tensor) -> torch.Tensor:
    """The rows with a rotation label: constructs of a known template (an angle_loc model: with their click, too)."""
    is_c = (typ == OT["construct"]) & (b["tmpl"] >= 0)
    if getattr(net, "angle_loc", False):
        is_c = is_c & has_point(b["x"])
    return is_c


# ---------------------------------------------------------------- training

def seq_losses(net: Net, b: dict, B: int, T: int, state, w: torch.Tensor, tca=None):
    """losses over B games x T decisions in order, through the memory core; padded steps (w False) carry no loss.
    Returns the loss, its parts, and the memory state to carry into the next T (detached).
    tca (5 Nov, bot/wen_tca.WenTCA): Wen et al. 2020's target-conditioned adversary on the memory core's output; its encoder
    term (-alpha w_type CE_D, D fixed) is added to the loss, and D's own loss waits in tca.pending for tca.backward_d."""
    c, ents, m, xy = net.encode(b)
    c, state = net.remember(c, B, T, state)
    k = torch.nonzero(w.flatten()).squeeze(1)
    n = w.numel()
    sub = {key: (v[k] if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == n else v) for key, v in b.items()}
    loss, logs = losses(net, sub, enc=(c[k], ents[k], m[k], xy[k]))
    if tca is not None:
        l_ef, t_logs = tca.terms(c[k], sub)
        loss, logs = loss + l_ef, {**logs, **t_logs}
    return loss, logs, (state[0].detach(), state[1].detach())


def reset_state(state, reset: torch.Tensor):
    """The memory of slots starting a new game is emptied."""
    if state is None:
        return None
    keep = to_dev(~reset, state[0].device).to(state[0].dtype)[None, :, None]      # (5 Nov) no blocking copy
    return state[0] * keep, state[1] * keep


def _sel_ratio(num: torch.Tensor, den: torch.Tensor, sel: torch.Tensor, kw: torch.Tensor, masked: bool) -> torch.Tensor:
    """sum(num * kw) / sum(den * kw) over the rows sel. masked (5 Nov, perf): the same sums as masks over every row, with no
    boolean index (a host sync and a data-dependent shape); num is 0 outside sel, so a non-finite value there cannot leak."""
    if not masked:
        hw = kw[sel]
        return (num[sel].float() * hw).sum() / (den[sel].float() * hw).sum().clamp(min=1e-6)
    hw = kw * sel
    return (torch.where(sel, num.float(), torch.zeros((), device=num.device)) * hw).sum() / (den.float() * hw).sum().clamp(min=1e-6)


def pointer_loss(lg: torch.Tensor, tgt: torch.Tensor, m: torch.Tensor, sel: torch.Tensor, kw: torch.Tensor,
                 mode: str, masked: bool = False) -> torch.Tensor:
    """The units pointer's loss on teacher-forced steps (losses). lg (B, K+1, L+1) the masked logits of each step (index L =
    END), tgt (B, K+1) each step's pick (L at the order's END, -100 past it), m (B,) the units chosen, sel (B,) the rows that
    choose units, kw (B,) the rows' weights. mode: "mean" (no --recipe) each order's step CE averaged, orders weighted by kw;
    "end_x2" (v6 --recipe) the same with the END step's CE doubled; "stop" (v7, UNITS_LOSSES) each step's CE plus its
    stop/continue Bernoulli NLL (log p(END), log(1 - p(END)) from the same logits; none past END), summed over the steps
    and divided by the steps (kw-weighted) of the batch. masked (5 Nov, perf): the reduction as masks (_sel_ratio)."""
    B, K1, L1 = lg.shape
    L = L1 - 1
    ce = F.cross_entropy(lg.reshape(-1, L1), tgt.reshape(-1), ignore_index=-100, reduction="none").view(B, K1)
    if mode == "stop":
        lse = torch.logsumexp(lg, -1)
        stop = torch.where(tgt == L, lse - lg[..., L], lse - torch.logsumexp(lg[..., :L], -1))
        ce = ce + torch.where(tgt != -100, stop, torch.zeros_like(stop))
        return _sel_ratio(ce.sum(1), m + 1, sel, kw, masked)
    if mode == "end_x2":                        # how many units: DI-star weighs it twice the choice of each unit (8 and 4)
        ce = ce * (1.0 + (tgt == L).float())
    elif mode != "mean":
        raise ValueError(f"units loss {mode!r}: one of mean, {', '.join(UNITS_LOSSES)}")
    per = ce.sum(1) / (m + 1).float()
    return _sel_ratio(per, torch.ones_like(per), sel, kw, masked)


def shuffled_rows(seq: torch.Tensor) -> torch.Tensor:
    """(5 Nov, units loss "set") seq (B, K) the label rows, -1 padded at the end -> the same rows of each order in a uniformly
    random order (independent per order; the padding stays at the end)."""
    key = torch.rand(seq.shape, device=seq.device)
    key = torch.where(seq >= 0, key, torch.full_like(key, 2.0))
    return seq.gather(1, key.argsort(1))


def set_pointer_loss(lg: torch.Tensor, seq: torch.Tensor, m: torch.Tensor, sel: torch.Tensor, kw: torch.Tensor,
                     masked: bool = False) -> torch.Tensor:
    """(5 Nov, UNITS_LOSSES "set") Welleck et al. 2018's multiset loss for the units pointer. lg (B, K+1, L+1): the masked logits
    of unit_teacher(order="any") over seq (B, K), a random order of each order's label rows (shuffled_rows), -1 padded; m (B,)
    the set sizes; sel (B,) the rows that choose units; kw (B,) the rows' weights.
      step k < m: -(1/|R_k|) sum_{r in R_k} log p_k(r), R_k = the label rows not in seq[:, :k] (CE to the uniform target over
                  the free rows = KL(uniform || p_k) + log|R_k|), plus -log(1 - p_k(END)) (continue);
      step m:     -log p_m(END) twice: the END choice and the stop outcome of "stop"'s stop/continue NLL;
      past m:     nothing.
    Summed over the steps and divided by the kw-weighted steps of the batch, as "stop". With m = 1 it is "stop" exactly."""
    B, K1, L1 = lg.shape
    L = L1 - 1
    logp = torch.log_softmax(lg, -1)
    idx = torch.where(seq >= 0, seq, L)
    hot = torch.zeros(B, L1, dtype=torch.bool, device=lg.device)
    hot.scatter_(1, idx, True)
    step_hot = torch.zeros(B, K1, L1, dtype=torch.bool, device=lg.device)
    step_hot[:, 1:].scatter_(2, idx.unsqueeze(-1), True)
    taken = (step_hot.long().cumsum(1) > 0)[..., :L]                     # step k: the rows of seq[:, :k]
    remain = hot[:, None, :L] & ~taken                                    # (B, K+1, L) the free label rows
    steps = torch.arange(K1, device=lg.device).unsqueeze(0)
    choose = steps < m.unsqueeze(1)
    end = steps == m.unsqueeze(1)
    rem = remain.to(logp.dtype)
    ce_unit = -(logp[..., :L] * rem).sum(-1) / rem.sum(-1).clamp(min=1.0)
    ce = torch.where(choose, ce_unit, torch.where(end, -logp[..., L], torch.zeros_like(ce_unit)))
    lse = torch.logsumexp(lg, -1)
    stop = torch.where(end, lse - lg[..., L], lse - torch.logsumexp(lg[..., :L], -1))
    ce = ce + torch.where(choose | end, stop, torch.zeros_like(stop))
    return _sel_ratio(ce.sum(1), m + 1, sel, kw, masked)        # (5 Nov) masked: the same ratio as masks


def parse_type_adjust(spec):
    """(it09) --type-logit-adjust 'move=1.39,guard_position=0.5' -> {type: float}; None or '' -> None. Unknown types raise."""
    if not spec:
        return None
    out = {}
    for part in str(spec).split(","):
        k, _, v = part.strip().partition("=")
        if k not in S.ORDERS:
            raise SystemExit(f"--type-logit-adjust: unknown order type {k!r} (S.ORDERS)")
        out[k] = float(v)
    return out


def blank_hist_fields(b: dict, fields: str, drop=None) -> dict:
    """The one place the history inputs are blanked, for training (hist_dropped) and play (Policy blank_hist), so both feed the
    net the same features. fields: all (prev, gap, since, ltype), order (prev, ltype), order+gap (prev, ltype, gap). drop: a bool
    tensor per decision (None = every decision). prev, ltype -> T; gap, since -> 600."""
    if "prev" not in b:
        return b
    if drop is None:
        drop = torch.ones(b["prev"].shape[0], dtype=torch.bool, device=b["prev"].device)
    b["prev"] = torch.where(drop, torch.full_like(b["prev"], T), b["prev"])
    if fields in ("all", "order+gap"):
        b["gap"] = torch.where(drop, torch.full_like(b["gap"], 600.0), b["gap"])
    if "since" in b:
        if fields == "all":
            b["since"] = torch.where(drop[:, None], torch.full_like(b["since"], 600.0), b["since"])
        b["ltype"] = torch.where(drop[:, None], torch.full_like(b["ltype"], T), b["ltype"])
    return b


def hist_dropped(b: dict, p: float) -> dict:
    """(5 Nov, HIST_DROP) training only: each decision's history inputs blanked with probability p, independently per decision
    (blank_hist_fields). p 0 returns b untouched."""
    if not p or "prev" not in b:
        return b
    return blank_hist_fields(b, HIST_DROP_FIELDS, torch.rand(b["prev"].shape[0], device=b["prev"].device) < p)


def losses(net: Net, b: dict, enc=None) -> tuple[torch.Tensor, dict]:
    c, ents, m, xy = enc if enc is not None else net.encode(b)
    valid = b["valid"]
    typ = b["type"]
    B, L = valid.shape
    u = b["units"]
    hot = torch.zeros(B, L + 1, device=u.device)
    hot.scatter_(1, torch.where((u >= 0) & (u < L), u, L), 1.0)
    hot = hot[:, :L] * b["umask"]
    out = net.heads(c, ents, m, xy, valid, typ, b["tmpl"], hot, b.get("arg"), point=label_point(net, b))
    logs = {}
    kw = b.get("kw")
    if kw is None:
        kw = torch.ones(B, device=typ.device)
    kw = kw.float()
    if TYPE_W is not None:                      # importance weights go on every head (TStarBot-X: unbiased estimate)
        kw = kw * TYPE_W.to(typ.device)[typ]
    share = {}

    def wmean(per, sel=None):
        """mean of per-row losses weighted by the keyframe weights (all 1 when KEYFRAMES is off); the act-next head
        stays unweighted (review item G-3: a keyframe one frame off is not a timing error)"""
        w = kw if sel is None else kw[sel]
        return (per.float() * w).sum() / w.sum().clamp(min=1e-6)
    tl = net.type_logits(c, b["omask"])
    if net.v2:
        tl = tl.masked_fill(~b["omask"], -1e4)              # (kept rows are always possible: keep_rows)
    lt = F.cross_entropy(tl if TYPE_ADJ is None else tl + TYPE_ADJ.to(tl), typ, reduction="none")   # (it09) logit adjustment
    logs["type"] = wmean(lt)
    logs["delay"] = F.cross_entropy(out["delay"], delay_class(net, b["delay"]))
    if TYPE_W is not None:
        logs["delay"] = wmean(F.cross_entropy(out["delay"], delay_class(net, b["delay"]), reduction="none"))
    is_t = torch.isin(typ, torch.tensor(sorted(TEMPLATE | {OT["cancel_unit"]}), device=typ.device)) & (b["tmpl"] >= 0)
    if is_t.any():
        allowed = template_allowed(net, b, typ)
        allowed[torch.arange(B, device=typ.device), b["tmpl"].clamp(min=0)] = True     # a queue-full click is still the choice
        lg = out["tmpl"].masked_fill(~allowed, -1e4)
        logs["tmpl"] = wmean(F.cross_entropy(lg[is_t], b["tmpl"][is_t], reduction="none"), is_t)
        share["tmpl"] = kw[is_t].sum() / kw.sum().clamp(min=1e-6)
    if net.v2:
        is_a = b["arg"] >= 0
        if is_a.any():
            allowed = arg_allowed(b, typ, net.n_arg)
            allowed[torch.arange(B, device=typ.device), b["arg"].clamp(min=0)] = True
            logs["arg"] = wmean(F.cross_entropy(out["arg"].float().masked_fill(~allowed, -1e4)[is_a], b["arg"][is_a], reduction="none"), is_a)
            share["arg"] = kw[is_a].sum() / kw.sum().clamp(min=1e-6)
    if net.angle_bins and "angle" in b and "angle" in out:
        is_c = angle_rows(net, b, typ)
        if is_c.any():
            k = angle_bin(b["angle"][is_c])
            logs["angle"] = 0.5 * wmean(F.cross_entropy(out["angle"][is_c], k, reduction="none"), is_c)
            if net.offset:
                pred = out["angle_off"][is_c].float().gather(1, k[:, None]).squeeze(1)
                logs["angle_off"] = wmean(2 * (pred - angle_residual(b["angle"][is_c], k)).abs(), is_c)
    is_u = ((typ == OT["queue_upgrade"]) | (typ == OT["cancel_upgrade"])) & (b["tmpl"] >= 0)
    if is_u.any():
        logs["upg"] = 0.5 * wmean(F.cross_entropy(out["upg"][is_u], b["tmpl"][is_u], reduction="none"), is_u)
        share["upg"] = kw[is_u].sum() / kw.sum().clamp(min=1e-6)
    has_units = hot.sum(1) > 0
    if net.pointer and has_units.any():
        seq = unit_sequence(b["units"], b["umask"])
        m = (seq >= 0).sum(1)
        K = int(m.max())                       # units chosen at most; steps 0..K (the last can be END)
        seq = seq[:, :K]
        if RECIPE and UNITS_LOSS == "set":      # (5 Nov, fix D) the label set in a random order, scored with the "any" rule
            seq = shuffled_rows(seq)
            logits, mask = net.unit_teacher(out["ctx_units"], ents, b["umask"], seq, order="any")
            lg = logits.float().masked_fill(~mask, -1e4)
            logs["units"] = set_pointer_loss(lg, seq, m, has_units, kw)
        else:
            logits, mask = net.unit_teacher(out["ctx_units"], ents, b["umask"], seq)
            steps = torch.arange(K + 1, device=seq.device).unsqueeze(0)
            tgt = torch.cat([seq, torch.full_like(seq[:, :1], -1)], 1)
            tgt = torch.where(steps < m.unsqueeze(1), tgt, torch.where(steps == m.unsqueeze(1), L, -100))
            lg = logits.float().masked_fill(~mask, -1e4)
            logs["units"] = pointer_loss(lg, tgt, m, has_units, kw, UNITS_LOSS if RECIPE else "mean")
    elif has_units.any():
        um = b["umask"][has_units]
        # few of the own rows are in any one order: weigh the chosen ones up, or the head learns "nobody"
        bce = F.binary_cross_entropy_with_logits(out["units"][has_units], hot[has_units], reduction="none",
                                                 pos_weight=torch.tensor(4.0, device=um.device))
        logs["units"] = (bce * um).sum() / um.sum().clamp(min=1) * 4.0
    is_tg = torch.isin(typ, torch.tensor(sorted(ENTITY_TARGET), device=typ.device)) & (b["target"] >= 0) & (b["target"] < L)
    if is_tg.any():
        lg = out["target"].masked_fill(~valid, -1e4)
        logs["target"] = wmean(F.cross_entropy(lg[is_tg], b["target"][is_tg], reduction="none"), is_tg)
    is_p = torch.isin(typ, torch.tensor(sorted(POINT), device=typ.device)) & has_point(b["x"])
    if is_p.any():
        gx, gy = to_grid(b["x"], net.loc_margin) * LOC_GRID, to_grid(b["y"], net.loc_margin) * LOC_GRID
        cx = gx.long().clamp(0, LOC_GRID - 1)
        cy = gy.long().clamp(0, LOC_GRID - 1)
        cell = cy * LOC_GRID + cx
        logs["loc"] = wmean(F.cross_entropy(out["loc"][is_p], cell[is_p], reduction="none"), is_p)
        if net.v2:
            sx = ((gx - cx) * LOC_SUB).long().clamp(0, LOC_SUB - 1)
            sy = ((gy - cy) * LOC_SUB).long().clamp(0, LOC_SUB - 1)
            at, so = net.sub_at(out["loc_feat"][is_p], cell[is_p])
            logs["sub"] = 0.5 * wmean(F.cross_entropy(at.float(), (sy * LOC_SUB + sx)[is_p], reduction="none"), is_p)
            if net.offset:
                # where in the true sub-cell (+-1/2 of it), at the true cell and sub-cell (teacher forcing, as sub)
                ix = (sy * LOC_SUB + sx)[is_p]
                pred = so.float().gather(2, ix.view(-1, 1, 1).expand(-1, 2, 1)).squeeze(2)
                tgt = torch.stack([((gx - cx) * LOC_SUB - sx - 0.5), ((gy - cy) * LOC_SUB - sy - 0.5)], 1)[is_p]
                logs["sub_off"] = wmean(2 * (pred - tgt.clamp(-0.5, 0.5)).abs().mean(1), is_p)
    if RECIPE:
        return sum(RECIPE_W.get(k, 1.0) * share.get(k, 1.0) * v for k, v in logs.items()) / RECIPE_SUM, logs
    return sum(logs.values()), logs


# (5 Nov, perf) losses()' terms in its order, and the optional ones by the row set that switches them on there (`if rows.any()`)
LOSS_TERMS = ("type", "delay", "tmpl", "arg", "angle", "angle_off", "upg", "units", "target", "loc", "sub", "sub_off")
LOSS_GROUPS = (("tmpl", ("tmpl",)), ("arg", ("arg",)), ("angle", ("angle", "angle_off")), ("upg", ("upg",)),
               ("units", ("units",)), ("target", ("target",)), ("loc", ("loc", "sub", "sub_off")))


def losses_masked(net: Net, b: dict, w: torch.Tensor, enc, L_real) -> tuple[torch.Tensor, dict, dict]:
    """(5 Nov, perf) losses() over EVERY row of b, rows weighted by w (B,) 0/1, as masked sums: no host sync and no
    data-dependent shape (losses()' boolean indexing, `if rows.any()` and int(m.max()) each waited for the GPU, about 70 waits a
    micro-batch), so the host runs ahead of the GPU and a micro-batch can be a CUDA graph (FastStep). Its loss and gradients are
    losses()' on the rows w keeps (tests/test_fast_step.py); a term with no rows is 0 here where losses() leaves it out (FastStep
    gives AdamW the same None gradients). Units: K = all of unit_sequence's steps (min(L, 32)), not the batch's longest order.
    L_real: the batch's own entity count (int or 0-d tensor) when b is padded past it (Data.batch L_pad), for losses()' target
    rule (target < L, its unpadded L). net.pointer only. Returns (loss, logs: every term of this net, rows: {group: row count})."""
    if not net.pointer:
        raise ValueError("losses_masked: the pointer units head only (the legacy per-unit head trains with losses())")
    c, ents, m, xy = enc
    valid = b["valid"]
    typ = b["type"]
    B, L = valid.shape
    dev = typ.device
    wf = w.reshape(-1).float()
    wb = wf > 0
    zero = torch.zeros((), device=dev)
    ar = torch.arange(B, device=dev)
    u = b["units"]
    hot = torch.zeros(B, L + 1, device=u.device)
    hot.scatter_(1, torch.where((u >= 0) & (u < L), u, L), 1.0)
    hot = hot[:, :L] * b["umask"]
    out = net.heads(c, ents, m, xy, valid, typ, b["tmpl"], hot, b.get("arg"), point=label_point(net, b))
    logs, rows, share = {}, {}, {}
    kw = b.get("kw")
    if kw is None:
        kw = torch.ones(B, device=dev)
    kw = kw.float() * wf
    if TYPE_W is not None:
        kw = kw * TYPE_W.to(dev)[typ]

    def wmean(per, sel):
        k_ = kw * sel
        return (torch.where(sel, per.float(), zero) * k_).sum() / k_.sum().clamp(min=1e-6)

    def share_of(sel):
        return (kw * sel).sum() / kw.sum().clamp(min=1e-6)
    tl = net.type_logits(c, b["omask"])
    if net.v2:
        tl = tl.masked_fill(~b["omask"], -1e4)
    lt = F.cross_entropy(tl if TYPE_ADJ is None else tl + TYPE_ADJ.to(tl), typ, reduction="none")
    logs["type"] = wmean(lt, wb)
    ce_d = F.cross_entropy(out["delay"], delay_class(net, b["delay"]), reduction="none")
    logs["delay"] = wmean(ce_d, wb) if TYPE_W is not None else (torch.where(wb, ce_d.float(), zero) * wf).sum() / wf.sum().clamp(min=1.0)
    tmpl = b["tmpl"]
    is_t = type_table("TEMPLATE+cancel_unit", TEMPLATE | {OT["cancel_unit"]}, dev)[typ] & (tmpl >= 0) & wb
    # a queue-full click is still the choice. (scatter, not allowed[ar, i] = True: an index_put of a Python scalar copies a CPU
    # value tensor over, which a CUDA graph cannot capture; the same True at the same places)
    allowed = template_allowed(net, b, typ).scatter(1, tmpl.clamp(min=0)[:, None], True)
    lg = out["tmpl"].masked_fill(~allowed, -1e4)
    logs["tmpl"] = wmean(F.cross_entropy(lg, torch.where(is_t, tmpl, 0), reduction="none"), is_t)
    share["tmpl"], rows["tmpl"] = share_of(is_t), is_t.sum()
    if net.v2:
        is_a = (b["arg"] >= 0) & wb
        allowed = arg_allowed(b, typ, net.n_arg).scatter(1, b["arg"].clamp(min=0)[:, None], True)
        logs["arg"] = wmean(F.cross_entropy(out["arg"].float().masked_fill(~allowed, -1e4), torch.where(is_a, b["arg"], 0),
                                            reduction="none"), is_a)
        share["arg"], rows["arg"] = share_of(is_a), is_a.sum()
    if net.angle_bins and "angle" in b and "angle" in out:
        is_c = angle_rows(net, b, typ) & wb
        ang = torch.where(is_c, b["angle"], torch.zeros_like(b["angle"]))     # (a non-construct row's angle never reaches a class)
        k = angle_bin(ang)
        logs["angle"] = 0.5 * wmean(F.cross_entropy(out["angle"], k, reduction="none"), is_c)
        if net.offset:
            pred = out["angle_off"].float().gather(1, k[:, None]).squeeze(1)
            logs["angle_off"] = wmean(2 * (pred - angle_residual(ang, k)).abs(), is_c)
        rows["angle"] = is_c.sum()
    is_u = ((typ == OT["queue_upgrade"]) | (typ == OT["cancel_upgrade"])) & (tmpl >= 0) & wb
    logs["upg"] = 0.5 * wmean(F.cross_entropy(out["upg"], torch.where(is_u, tmpl, 0), reduction="none"), is_u)
    share["upg"], rows["upg"] = share_of(is_u), is_u.sum()
    has_units = (hot.sum(1) > 0) & wb
    seq = unit_sequence(b["units"], b["umask"])
    m_ = (seq >= 0).sum(1)
    if RECIPE and UNITS_LOSS == "set":      # (5 Nov, fix D) the label set in a random order, scored with the "any" rule
        seq = shuffled_rows(seq)
        logits, mask = net.unit_teacher(out["ctx_units"], ents, b["umask"], seq, order="any")
        logs["units"] = set_pointer_loss(logits.float().masked_fill(~mask, -1e4), seq, m_, has_units, kw, masked=True)
    else:
        logits, mask = net.unit_teacher(out["ctx_units"], ents, b["umask"], seq)
        steps = torch.arange(seq.shape[1] + 1, device=dev).unsqueeze(0)
        tgt = torch.cat([seq, torch.full_like(seq[:, :1], -1)], 1)
        tgt = torch.where(steps < m_.unsqueeze(1), tgt, torch.where(steps == m_.unsqueeze(1), L, -100))
        logs["units"] = pointer_loss(logits.float().masked_fill(~mask, -1e4), tgt, m_, has_units, kw,
                                     UNITS_LOSS if RECIPE else "mean", masked=True)
    rows["units"] = has_units.sum()
    tg = b["target"]
    is_tg = type_table("ENTITY_TARGET", ENTITY_TARGET, dev)[typ] & (tg >= 0) & (tg < L_real) & wb
    lg = out["target"].masked_fill(~valid, -1e4)
    logs["target"] = wmean(F.cross_entropy(lg, torch.where(is_tg, tg, 0), reduction="none"), is_tg)
    rows["target"] = is_tg.sum()
    is_p = type_table("POINT", POINT, dev)[typ] & has_point(b["x"]) & wb
    gx, gy = to_grid(b["x"], net.loc_margin) * LOC_GRID, to_grid(b["y"], net.loc_margin) * LOC_GRID
    cx = gx.long().clamp(0, LOC_GRID - 1)
    cy = gy.long().clamp(0, LOC_GRID - 1)
    cell = cy * LOC_GRID + cx
    logs["loc"] = wmean(F.cross_entropy(out["loc"], cell, reduction="none"), is_p)
    if net.v2:
        sx = ((gx - cx) * LOC_SUB).long().clamp(0, LOC_SUB - 1)
        sy = ((gy - cy) * LOC_SUB).long().clamp(0, LOC_SUB - 1)
        at, so = net.sub_at(out["loc_feat"], cell)
        logs["sub"] = 0.5 * wmean(F.cross_entropy(at.float(), sy * LOC_SUB + sx, reduction="none"), is_p)
        if net.offset:
            ix = sy * LOC_SUB + sx
            pred = so.float().gather(2, ix.view(-1, 1, 1).expand(-1, 2, 1)).squeeze(2)
            tgt = torch.stack([((gx - cx) * LOC_SUB - sx - 0.5), ((gy - cy) * LOC_SUB - sy - 0.5)], 1)
            logs["sub_off"] = wmean(2 * (pred - tgt.clamp(-0.5, 0.5)).abs().mean(1), is_p)
    rows["loc"] = is_p.sum()
    if RECIPE:
        return sum(RECIPE_W.get(k, 1.0) * share.get(k, 1.0) * v for k, v in logs.items()) / RECIPE_SUM, logs, rows
    return sum(logs.values()), logs, rows


def seq_losses_masked(net: Net, b: dict, B: int, T: int, state, w: torch.Tensor, L_real):
    """(5 Nov, perf) seq_losses with losses_masked: every row through the heads, the padded steps (w 0) weighted out instead of
    left out (no torch.nonzero). Returns (loss, logs, rows, the memory state detached)."""
    c, ents, m, xy = net.encode(b)
    c, state = net.remember(c, B, T, state)
    loss, logs, rows = losses_masked(net, b, w, (c, ents, m, xy), L_real)
    return loss, logs, rows, (state[0].detach(), state[1].detach())


def tail_cut(logits: torch.Tensor, temp: float = 1.0, min_p: float = 0.0, top_p: float = 1.0) -> torch.Tensor:
    """(v7, 4 Nov, DESIGN_NOTES 4 Nov (C)) Play's sampling cut, as a mask on the logits (the entries it removes at -1e4, the
    value every play mask uses, so a draw's distribution is the masked softmax). min_p (Nguyen et al. 2024, arXiv
    2407.01082): an entry under min_p x the favourite's probability at `temp` is cut; top_p (Holtzman et al. 2020, ICLR,
    nucleus sampling): the smallest set of the most likely entries holding top_p of the mass is kept, i.e. an entry is cut
    when the entries above it already hold top_p. The favourite is never cut. Off (min_p 0, top_p 1, the decided default,
    Policy): the logits as they are. (..., n) logits; the probabilities at `temp`."""
    if min_p <= 0 and top_p >= 1:
        return logits
    lg = logits.float()
    p = torch.softmax(lg / temp, -1)
    cut = torch.zeros_like(p, dtype=torch.bool)
    if min_p > 0:
        cut |= p < min_p * p.amax(-1, keepdim=True)
    if top_p < 1:
        sp, si = p.sort(-1, descending=True)
        cut |= torch.zeros_like(cut).scatter(-1, si, (sp.cumsum(-1) - sp) >= top_p)
    return lg.masked_fill(cut, -1e4)


# (v7) the held-out share of the players' own picks a tail cut would remove (_evaluate "tail_<head>_<cut>"), at play's
# temperature: a grid search (4 Nov, DESIGN_NOTES (C)), measured per model so a cut is judged on it
TAIL_GRID = tuple(("minp", m) for m in (0.01, 0.02, 0.05, 0.1, 0.2)) + tuple(("topp", q) for q in (0.9, 0.95, 0.98, 0.99))
TAIL_TEMP = 0.8         # Policy's default temperature


def tail_removed(lg: torch.Tensor, lab: torch.Tensor, temp: float = TAIL_TEMP) -> dict:
    """For each TAIL_GRID cut: how many of these rows' labels (lab) tail_cut would remove from the masked logits lg (rows,
    n). Ties aside, the same rule as tail_cut (tests/test_tail_cut_4nov.py)."""
    p = torch.softmax(lg.float() / temp, -1)
    pl = p.gather(1, lab[:, None]).squeeze(1)
    above = (p * (p > pl[:, None])).sum(1)
    top = p.amax(1)
    return {f"{kind}{v:g}": int(((pl < v * top) if kind == "minp" else (above >= v)).sum()) for kind, v in TAIL_GRID}


def eval_batches(net: Net, data: Data, bs: int = 512, streams: int = 32, t: int = 16, z_drop: float = 0.0):
    """Held-out decisions in batches (b, None); with a memory core, whole games in order through it (b, encoded).
    z_drop (4 Nov, bot/angle_tune.py): 1.0 = every game without its plan, as a no-plan game plays (Policy plan=None: z_on 0)."""
    if not getattr(net, "memory", False):
        rng = np.random.default_rng(0)
        for i in range(0, len(data.val_idx), bs):
            b = data.batch(data.val_idx[i:i + bs])
            if z_drop:
                b["z_on"] = torch.as_tensor(rng.random(b["type"].shape[0]) >= z_drop, dtype=torch.float32, device=data.device)
            yield b, None
        return
    st, state = Streams(data.file_rows, streams, t, np.random.default_rng(0), z_drop=z_drop), None
    while True:
        idx, w, reset, zon, done = st.next()
        if done:
            return
        b = data.batch(idx.flatten().to(data.device))
        b["z_on"] = zon.repeat_interleave(t).to(data.device)
        state = reset_state(state, reset)
        with torch.autocast("cuda", torch.bfloat16, enabled=data.device == "cuda"):
            c, ents, m, xy = net.encode(b)
            c, state = net.remember(c, streams, t, state)
        k = torch.nonzero(w.flatten().to(data.device)).squeeze(1)
        n = w.numel()
        yield ({key: (v[k] if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == n else v) for key, v in b.items()},
               (c[k], ents[k], m[k], xy[k]))


@torch.no_grad()
def check_data_for(net, data) -> None:
    """(3 Nov) a model is measured on data made its own way: its view (view_mask: which rows exist, which labels stay) and
    its button input (btn). Data takes them from the module flags (set_data_flags(cfg) before building it). Raises on a
    mismatch: a view-masked model on unmasked rows (or the reverse) is scored on rows it never saw, and a --btn model on
    Data without the input would fail in encode."""
    vd, vn = bool(getattr(data, "view_mask", False)), bool(getattr(net, "view_mask", False))
    bd, bn = bool(getattr(data, "btn", False)), bool(getattr(net, "btn", 0))
    # (v7) guard_arg: a model without the guard classes cannot take ARG_GUARD labels, and one with them on data without
    # them would never be scored on a guard's mode
    gd, gn = bool(getattr(data, "guard_arg", False)), bool(getattr(net, "guard_arg", False))
    if vd != vn or (bn and not bd) or gd != gn:
        raise ValueError(f"data and model differ: view_mask data {vd}, model {vn}; button input data {bd}, model {bn}; "
                         f"guard_arg data {gd}, model {gn} (call set_data_flags(model cfg) before building Data)")


def evaluate(net: Net, data: Data, bs: int = 512, streams: int = 32, t: int = 16, raw: bool = False) -> dict:
    """Held-out games: how often each head picks what the player did. (3 Nov) inference_mode: no autograd graph kept
    (it was missing: the graph of every batch stayed alive until the end of the pass). raw: the [sum, count] pairs, to be
    added up over chunks of files (evaluate_chunked)."""
    with torch.inference_mode():
        return _evaluate(net, data, bs, streams, t, raw)


def evaluate_chunked(net: Net, make_data, files: list, chunk: int, streams: int = 32, t: int = 16) -> dict:
    """The same numbers as evaluate on all files at once, with only `chunk` files on the device at a time (as in
    training). make_data(files) builds the Data. Each game is whole inside one chunk, so the rows are the same."""
    tot = {}
    for i in range(0, len(files), chunk):
        d = make_data(files[i:i + chunk])
        for k, v in evaluate(net, d, streams=streams, t=t, raw=True).items():
            a = tot.setdefault(k, [0.0 if isinstance(v[0], float) else 0, 0])
            a[0] += v[0]; a[1] += v[1]
        del d
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return {k: v[0] / max(1, v[1]) for k, v in tot.items()}


def _evaluate(net: Net, data: Data, bs: int, streams: int, t: int, raw: bool) -> dict:
    check_data_for(net, data)
    net.eval()
    hits = {k: [0, 0] for k in ("type", "type_top3", "delay_within1", "tmpl", "units_exact", "units_f1", "target", "loc_within2")}

    def add(k, s, n):
        a = hits.setdefault(k, [0.0 if isinstance(s, float) else 0, 0])
        a[0] += s; a[1] += n

    def nll(k, lg, lab):
        """(v7) the unweighted NLL of the players' picks under training's masks: models trained with other losses compare"""
        add("nll_" + k, float(F.cross_entropy(lg.float(), lab, reduction="sum")), int(lab.numel()))

    def tails(k, lg, lab):
        for kk, v in tail_removed(lg, lab).items():
            add(f"tail_{k}_{kk}", v, int(lab.numel()))
    rate_p, rate_n, n_rows = None, None, 0      # (v7) per order type: the model's mean probability, the players' count
    for b, enc in eval_batches(net, data, bs, streams, t):
        with torch.autocast("cuda", torch.bfloat16, enabled=data.device == "cuda"):
            c, ents, m, xy = enc if enc is not None else net.encode(b)
            typ = b["type"]
            B, L = b["valid"].shape
            u = b["units"]
            hot = torch.zeros(B, L + 1, device=u.device)
            hot.scatter_(1, torch.where((u >= 0) & (u < L), u, L), 1.0)
            hot = hot[:, :L] * b["umask"]
            out = net.heads(c, ents, m, xy, b["valid"], typ, b["tmpl"], hot, b.get("arg"), point=label_point(net, b))
            tl = net.type_logits(c, b["omask"]).float().masked_fill(~b["omask"], -1e4)
        hits["type"][0] += int((tl.argmax(1) == typ).sum()); hits["type"][1] += B
        hits["type_top3"][0] += int((tl.topk(3, 1).indices == typ[:, None]).any(1).sum()); hits["type_top3"][1] += B
        nll("type", tl, typ)
        tails("type", tl, typ)
        pt = torch.softmax(tl, -1).sum(0).double().cpu()
        cnt = torch.bincount(typ, minlength=pt.shape[0]).double().cpu()
        rate_p, rate_n, n_rows = (pt, cnt, B) if rate_p is None else (rate_p + pt, rate_n + cnt, n_rows + B)
        db = delay_class(net, b["delay"])
        hits["delay_within1"][0] += int(((out["delay"].argmax(1) - db).abs() <= 1).sum()); hits["delay_within1"][1] += B
        nll("delay", out["delay"], db)
        is_t = torch.isin(typ, torch.tensor(sorted(TEMPLATE), device=typ.device)) & (b["tmpl"] >= 0)
        is_t2 = torch.isin(typ, torch.tensor(sorted(TEMPLATE | {OT["cancel_unit"]}), device=typ.device)) & (b["tmpl"] >= 0)
        if is_t2.any():     # (v7) training's rows and mask (losses: the label always allowed)
            al = template_allowed(net, b, typ)
            al[torch.arange(B, device=typ.device), b["tmpl"].clamp(min=0)] = True
            lgt = out["tmpl"].float().masked_fill(~al, -1e4)
            nll("tmpl", lgt[is_t2], b["tmpl"][is_t2])
            tails("tmpl", lgt[is_t2], b["tmpl"][is_t2])
        is_u = ((typ == OT["queue_upgrade"]) | (typ == OT["cancel_upgrade"])) & (b["tmpl"] >= 0)
        if is_u.any():
            nll("upg", out["upg"][is_u], b["tmpl"][is_u])
        if is_t.any():
            pred = out["tmpl"].float().masked_fill(~template_allowed(net, b, typ), -1e4).argmax(1)
            hits["tmpl"][0] += int((pred == b["tmpl"])[is_t].sum()); hits["tmpl"][1] += int(is_t.sum())
        if net.angle_bins and "angle" in b and "angle" in out:
            is_c = angle_rows(net, b, typ)
            if is_c.any():
                hits.setdefault("angle", [0, 0])
                hits["angle"][0] += int((out["angle"].float().argmax(1) == angle_bin(b["angle"]))[is_c].sum())
                hits["angle"][1] += int(is_c.sum())
                nll("angle", out["angle"][is_c], angle_bin(b["angle"][is_c]))
                if net.offset:
                    k = angle_bin(b["angle"])
                    err = (out["angle_off"].float().gather(1, k[:, None]).squeeze(1) - angle_residual(b["angle"], k)).abs()
                    hits.setdefault("angle_off_mae", [0.0, 0])      # in bins (0.25 = guessing the bin centre)
                    hits["angle_off_mae"][0] += float(err[is_c].sum()); hits["angle_off_mae"][1] += int(is_c.sum())
        has = hot.sum(1) > 0
        if has.any() and net.pointer:
            with torch.autocast("cuda", torch.bfloat16, enabled=data.device == "cuda"):
                seq, _ = net.unit_decode(out["ctx_units"], ents, b["umask"], greedy=True)
            pu = torch.zeros(B, L + 1, dtype=torch.bool, device=seq.device)
            pu.scatter_(1, torch.where(seq >= 0, seq, L), True)
            pu = pu[:, :L]
        elif has.any():
            pu = (out["units"].float() > 0) & b["umask"]
        if has.any():
            tp = (pu & (hot > 0)).sum(1).float()
            f1 = 2 * tp / (pu.sum(1) + (hot > 0).sum(1)).clamp(min=1)
            hits["units_exact"][0] += int(((pu == (hot > 0)) | ~b["umask"]).all(1)[has].sum()); hits["units_exact"][1] += int(has.sum())
            hits["units_f1"][0] += float(f1[has].sum()); hits["units_f1"][1] += int(has.sum())
        if has.any() and net.pointer:
            # (v7) the pointer teacher-forced as in training (losses), per step: the NLL of each pick and of END, the
            # stop/continue NLL, and the stop rate the model gives (rate_pred_END) v the players' (rate_label_END); equal
            # under a proper loss (UNITS_LOSSES "stop"), above it under v6's "end_x2"
            sq = unit_sequence(b["units"], b["umask"])
            mm = (sq >= 0).sum(1)
            K = int(mm.max())
            sq = sq[:, :K]
            with torch.autocast("cuda", torch.bfloat16, enabled=data.device == "cuda"):
                lgu, mku = net.unit_teacher(out["ctx_units"], ents, b["umask"], sq)
            steps = torch.arange(K + 1, device=sq.device)[None]
            tg = torch.cat([sq, torch.full_like(sq[:, :1], -1)], 1)
            tg = torch.where(steps < mm[:, None], tg, torch.where(steps == mm[:, None], L, -100))
            tg = torch.where(has[:, None], tg, torch.full_like(tg, -100))
            lgu = lgu.float().masked_fill(~mku, -1e4)
            okk = tg != -100
            lse = torch.logsumexp(lgu, -1)
            stp = torch.where(tg == L, lse - lgu[..., L], lse - torch.logsumexp(lgu[..., :L], -1))
            nll("units", lgu[okk], tg[okk])
            add("nll_stop", float(stp[okk].sum()), int(okk.sum()))
            add("rate_pred_END", float(torch.exp(lgu[..., L] - lse)[okk].sum()), int(okk.sum()))
            add("rate_label_END", int((tg == L).sum()), int(okk.sum()))
        is_tg = torch.isin(typ, torch.tensor(sorted(ENTITY_TARGET), device=typ.device)) & (b["target"] >= 0) & (b["target"] < L)
        if is_tg.any():
            lgg = out["target"].float().masked_fill(~b["valid"], -1e4)
            pred = lgg.argmax(1)
            hits["target"][0] += int((pred == b["target"])[is_tg].sum()); hits["target"][1] += int(is_tg.sum())
            nll("target", lgg[is_tg], b["target"][is_tg])
        is_p = torch.isin(typ, torch.tensor(sorted(POINT), device=typ.device)) & has_point(b["x"])
        if is_p.any():
            k = out["loc"].float().argmax(1)
            px, py = k % LOC_GRID, k // LOC_GRID
            gx, gy = to_grid(b["x"], net.loc_margin) * LOC_GRID, to_grid(b["y"], net.loc_margin) * LOC_GRID
            cx = gx.long().clamp(0, LOC_GRID - 1)
            cy = gy.long().clamp(0, LOC_GRID - 1)
            ok = ((px - cx).abs() <= 2) & ((py - cy).abs() <= 2)
            hits["loc_within2"][0] += int(ok[is_p].sum()); hits["loc_within2"][1] += int(is_p.sum())
            cell = cy * LOC_GRID + cx
            nll("loc", out["loc"][is_p], cell[is_p])
            tails("loc", out["loc"][is_p], cell[is_p])
            if net.v2:
                sub_l, so_at = net.sub_at(out["loc_feat"], cell)
                at = sub_l.float().argmax(1)
                sx = ((gx - cx) * LOC_SUB).long().clamp(0, LOC_SUB - 1)
                sy = ((gy - cy) * LOC_SUB).long().clamp(0, LOC_SUB - 1)
                okk = ((at % LOC_SUB - sx).abs() <= 1) & ((at // LOC_SUB - sy).abs() <= 1)
                hits.setdefault("sub_within1", [0, 0])
                hits["sub_within1"][0] += int(okk[is_p].sum()); hits["sub_within1"][1] += int(is_p.sum())
                nll("sub", sub_l[is_p], (sy * LOC_SUB + sx)[is_p])
                if net.offset:
                    # mean error of the offset at the true cell and sub-cell, in sub-cells (0.25 = guessing the centre)
                    ix = sy * LOC_SUB + sx
                    pred = so_at.float().gather(2, ix.view(-1, 1, 1).expand(-1, 2, 1)).squeeze(2)
                    tgt = torch.stack([(gx - cx) * LOC_SUB - sx - 0.5, (gy - cy) * LOC_SUB - sy - 0.5], 1).clamp(-0.5, 0.5)
                    hits.setdefault("sub_off_mae", [0.0, 0])
                    hits["sub_off_mae"][0] += float((pred - tgt).abs().mean(1)[is_p].sum()); hits["sub_off_mae"][1] += int(is_p.sum())
        if net.v2:
            is_a = b["arg"] >= 0
            if is_a.any():
                ala = arg_allowed(b, typ, net.n_arg)
                pred = out["arg"].float().masked_fill(~ala, -1e4).argmax(1)
                hits.setdefault("arg", [0, 0])
                hits["arg"][0] += int((pred == b["arg"])[is_a].sum()); hits["arg"][1] += int(is_a.sum())
                ala[torch.arange(B, device=typ.device), b["arg"].clamp(min=0)] = True
                nll("arg", out["arg"].float().masked_fill(~ala, -1e4)[is_a], b["arg"][is_a])
    if rate_p is not None:
        names = {v: k for k, v in OT.items()}
        for i in range(len(rate_p)):
            nm = names.get(i, str(i))
            add(f"rate_pred_{nm}", float(rate_p[i]), n_rows)
            add(f"rate_label_{nm}", int(rate_n[i]), n_rows)
    net.train()
    if raw:
        return hits
    return {k: v[0] / max(1, v[1]) for k, v in hits.items()}


def _vocab_json(name: str):
    """A vocabulary file the trainer rewrites as it starts: a half-written read (games starting side by side) waits."""
    for attempt in range(20):
        try:
            with open(os.path.join(TRAINER_DATA, name), encoding="utf-8") as f:
                return json.load(f)
        except json.JSONDecodeError:
            if attempt == 19:
                raise
            time.sleep(0.5)


def vocab_sizes() -> tuple[int, int]:
    return len(_vocab_json("templates.json")), len(_vocab_json("upgrades.json"))


LR_SCRATCH = 6e-4       # train --lr when none is given: the from-scratch peak (stages 1 and 2, every run before the stages)


def check_stage(args) -> None:
    """(3 Nov) what --stage needs before anything loads. The DATA_MANIFEST is read by the streamed trainer
    only. Stage 3 is a short fine-tune of the stage-2 model at a low rate, wins and losses both in, the manifest's
    per-player weight cap on: AlphaStar Unplugged FT-BC ("a secondary training phase after running behavior cloning on
    the whole dataset. In this phase, we reduced the learning rate and filter the data to top-tier games", arXiv
    2308.03526 Sec. 4.3; A.3.2: initialised from BC, cosine from 1e-5, ramp-in 10^8 of 10^9 frames) and SCC (1e-5 after
    1e-3, docs/research/scc.md:8). So stage 3 needs --init, a parent trained as stage 2 when it records its stage, and a
    rate given on purpose (none given = the from-scratch rate: refused). Any other run without --lr gets LR_SCRATCH."""
    if getattr(args, "stage", None) is not None and not args.stream:
        raise SystemExit("--stage reads the DATA_MANIFEST, which only the streamed trainer applies: add --stream")
    if getattr(args, "top_cut", None) is not None:
        if getattr(args, "stage", None) != 3:
            raise SystemExit("--top-cut re-cuts stage 3's players: add --stage 3")
        if os.environ.get("WARROOM_NO_MANIFEST"):
            raise SystemExit("--top-cut re-cuts the DATA_MANIFEST's stage 3: it needs the manifest (WARROOM_NO_MANIFEST is set)")
    if getattr(args, "stage", None) == 3:
        if not args.init:
            raise SystemExit("--stage 3 is a short fine-tune after stage 2: --init <the stage-2 model>")
        if args.lr is None:
            raise SystemExit(f"--stage 3 is a low-rate fine-tune: give its --lr (the published fine-tune rate is 1e-5: "
                             f"AlphaStar Unplugged FT-BC, SCC); {LR_SCRATCH:g} is the from-scratch rate")
        parent = (torch.load(args.init, map_location="cpu", weights_only=False).get("cfg") or {}).get("stage")
        if parent not in ((None, 2, 3) if getattr(args, "won_only", False) else (None, 2)):
            raise SystemExit(f"--stage 3 fine-tunes the stage-2 model (--won-only: or the stage-3 model); "
                             f"{args.init} was trained as stage {parent}")
        if parent is None:
            print(f"NOTE {args.init} records no stage (trained before the stages): fine-tuned as the stage-2 model", flush=True)
    if args.lr is None:
        args.lr = LR_SCRATCH


class _KeyLog(dict):
    """A batch dict that records which keys the step reads (FastStep: the graph's static inputs are exactly those)."""

    def __init__(self, d):
        super().__init__(d)
        self.used = set()

    def __getitem__(self, k):
        self.used.add(k)
        return super().__getitem__(k)

    def get(self, k, default=None):
        self.used.add(k)
        return super().get(k, default)

    def __contains__(self, k):
        self.used.add(k)
        return super().__contains__(k)


class FastStep:
    """(5 Nov, perf) The streamed trainer's micro-batch without host syncs (5 Nov: the GPU sat at 10-50%; the
    trainer was 97% Python/launch, about 70 host syncs and thousands of small kernels per 80-decision micro-batch).
    seq_losses_masked has static shapes: entity rows padded to a bucket (bucket_of), the units pointer at all its steps, losses
    as masked sums. On the GPU each bucket's forward + backward is a CUDA graph (torch.cuda.CUDAGraph: no Triton), captured
    the first time the bucket comes and replayed after; graphs=False runs the same function eagerly (CPU, or WARROOM_GRAPHS=0).
    Gradients accumulate into persistent .grad buffers. pre_step() makes the step's one host sync (the old step synced on
    float(clip_grad_norm_)): parameters that only optional terms reach get grad None when no micro-batch of the step had rows for
    them, as losses() gives AdamW (no update, no weight decay); post_step() puts the buffers back and zeroes them in place."""

    def __init__(self, net: Net, streams: int, seq: int, accum: int, amp: bool, device, graphs: bool = True,
                 bucket: int = 64, log=None):
        self.net, self.B, self.T, self.accum, self.amp = net, int(streams), int(seq), int(accum), bool(amp)
        self.dev = torch.device(device)
        self.graphs_on = bool(graphs) and self.dev.type == "cuda"
        self.step_l = int(bucket)
        self.log = log or (lambda s: print(s, flush=True))
        self.h = torch.zeros(1, self.B, net.d, device=self.dev)
        self.c = torch.zeros(1, self.B, net.d, device=self.dev)
        self.params = [p for p in net.parameters() if p.requires_grad]
        self.keys = self.terms = self.optional = None
        self.grads, self.gbuf, self.off = [], {}, []
        self.graphs, self.pool, self.failed = {}, None, None
        self.acc = None                     # chunk sums of [loss, terms...] (float64)
        self.step_rows = torch.zeros(len(LOSS_GROUPS), device=self.dev)
        self.step_loss = torch.zeros((), dtype=torch.float64, device=self.dev)
        self.n_clip = torch.zeros((), dtype=torch.long, device=self.dev)
        self.last_step_loss = None
        self.n_micro = self.n_captured = self.n_resets = 0
        self.t_capture = 0.0
        # (5 Nov, memory) the footprint: one warm-up stream for every capture (a new stream per capture left each warm-up's
        # blocks cached on its own stream), every graph's static inputs in one flat buffer per input (graphs replay one at a
        # time and their inputs are copied in before each replay), and the largest bucket captured first: a pool shared by
        # graphs captured smallest-first grew by about one forward + backward per bucket (a bigger capture's blocks did not
        # fit the smaller ones' freed blocks); captured after the largest, a smaller graph fits in the blocks it freed.
        self.side = None
        self.flat: dict = {}
        self.mem = os.environ.get("WARROOM_MEM_PROBE", "0") == "1"
        # the largest bucket a batch can have (obs_spec.MAX_ENTITIES rows): captured first, from the first batch padded to it, so
        # no later bucket needs a bigger pool (a pool rebuilt for a bigger bucket briefly held both: +2 GB commit for a second)
        self.max_rows = self.bucket_of(S.MAX_ENTITIES)
        # (5 Nov, memory) the encoder recomputed in the backward (encoder_recompute): the graph pool at 512 rows 2.7 -> ~1 GB.
        # WARROOM_CKPT_ENC=0 keeps its activations (faster by 3-11%, the commit cap allowing)
        net.ckpt_encoder = os.environ.get("WARROOM_CKPT_ENC", "1") != "0"

    def bucket_of(self, L: int) -> int:
        return max(self.step_l, -(-int(L) // self.step_l) * self.step_l)

    def new_chunk(self) -> None:
        """A chunk starts with every stream's memory empty (the old loop's state = None)."""
        self.h.zero_()
        self.c.zero_()

    def _fn(self, b: dict, w, L_real, h, c):
        with torch.autocast("cuda", torch.bfloat16, enabled=self.amp and self.dev.type == "cuda", cache_enabled=False):
            loss, logs, rows, st = seq_losses_masked(self.net, b, self.B, self.T, (h, c), w, L_real)
        (loss / self.accum).backward()
        zero = torch.zeros((), device=self.dev)
        vec = torch.stack([loss.detach().float()] + [logs[k].detach().float() if k in logs else zero for k in self.terms])
        cnt = torch.stack([rows[g].float() if g in rows else zero for g, _ in LOSS_GROUPS])
        return vec, cnt, st[0], st[1]

    def _first(self, b: dict, w, L_real, h, c) -> None:
        """The first micro-batch, eagerly: which batch keys the step reads, which terms this net has, and which parameters each
        term reaches (autograd.grad per term; the graph's structure is the same for every batch). Then the .grad buffers."""
        kb = _KeyLog(b)
        with torch.autocast("cuda", torch.bfloat16, enabled=self.amp and self.dev.type == "cuda", cache_enabled=False):
            loss, logs, rows, st = seq_losses_masked(self.net, kb, self.B, self.T, (h, c), w, L_real)
        self.keys = sorted(k for k in kb.used if k in b and torch.is_tensor(b[k]))
        self.terms = [k for k in LOSS_TERMS if k in logs]
        reach = {}
        for k in self.terms:
            gs = torch.autograd.grad(logs[k], self.params, retain_graph=True, allow_unused=True)
            reach[k] = {i for i, g in enumerate(gs) if g is not None}
        always = reach.get("type", set()) | reach.get("delay", set())
        used = set().union(*reach.values()) if reach else set()
        self.optional = []
        for i in sorted(used - always):
            gs_ = tuple(g for g, ts in LOSS_GROUPS if any(i in reach.get(t, ()) for t in ts))
            self.optional.append((self.params[i], gs_))
        for i in sorted(used):
            p = self.params[i]
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            self.grads.append(p.grad)
            self.gbuf[id(p)] = p.grad
        unused = [n for n, p in self.net.named_parameters() if p.requires_grad and not any(p is self.params[i] for i in used)]
        self.log(f"  fast step: {len(self.keys)} batch inputs, terms {self.terms}; {len(used)} parameter tensors trained, "
                 f"{len(self.optional)} only by optional terms; unused {unused[:6]}{'...' if len(unused) > 6 else ''}; "
                 f"CUDA graphs {'on, entity bucket ' + str(self.step_l) if self.graphs_on else 'off'}")
        (loss / self.accum).backward()
        zero = torch.zeros((), device=self.dev)
        vec = torch.stack([loss.detach().float()] + [logs[k].detach().float() for k in self.terms])
        cnt = torch.stack([rows[g].float() if g in rows else zero for g, _ in LOSS_GROUPS])
        self._after(vec, cnt, st[0], st[1])

    def _after(self, vec, cnt, h, c) -> None:
        self.h.copy_(h)
        self.c.copy_(c)
        self.acc = vec.double() if self.acc is None else self.acc + vec.double()
        self.step_rows += cnt
        self.step_loss += vec[0].double()
        self.n_micro += 1

    def _reset_graphs(self) -> None:
        """Drop every graph, its pool and the shared inputs (a bigger bucket came: it is captured first, see __init__)."""
        torch.cuda.synchronize(self.dev)
        self.graphs.clear()
        self.flat.clear()
        self.pool = None
        gc.collect()
        torch.cuda.empty_cache()
        self.n_resets += 1

    ENT_ROWS = {"ent": 0, "valid": False, "umask": False, "since": 0, "ltype": T, "etmpl": -1}      # Data.batch's per-entity inputs

    def _padded(self, b: dict, L: int) -> dict:
        """b with its entity rows padded to L (invalid rows; ltype T, History's 'no type'): a batch of the bigger bucket for its
        capture. Only the shapes matter there; the warm-up's gradients are put back and its outputs dropped."""
        Lb = b["valid"].shape[-1]
        out = dict(b)
        for k in self.keys:
            x = b[k]
            if k in self.ENT_ROWS:
                pad = torch.full((x.shape[0], L - Lb, *x.shape[2:]), self.ENT_ROWS[k], dtype=x.dtype, device=x.device)
                out[k] = torch.cat([x, pad], 1)
            elif x.dim() >= 2 and x.shape[1] == Lb and k not in ("units", "bkind", "buildable", "omask"):      # (their widths are fixed)
                self.log(f"  NOTE fast step: input {k} {tuple(x.shape)} has the bucket's {Lb} rows but is not an entity input: left as it is")
        return out

    def _static(self, k: str, x: torch.Tensor) -> torch.Tensor:
        """x's static input: a contiguous view of the start of input k's flat buffer, shared by every graph."""
        return self.flat[k][:x.numel()].view(x.shape)

    def _capture(self, sig, b: dict, w, L_real: int, keep) -> None:
        t0 = time.time()
        if any(k not in self.flat or self.flat[k].numel() < b[k].numel() or self.flat[k].dtype != b[k].dtype for k in self.keys):
            if self.graphs:
                self._reset_graphs()
            for k in self.keys:
                self.flat[k] = torch.empty(b[k].numel(), dtype=b[k].dtype, device=self.dev)
        if self.pool is None:
            self.pool = torch.cuda.graph_pool_handle()
        sb = {k: self._static(k, b[k]) for k in self.keys}
        for k in self.keys:
            sb[k].copy_(b[k])
        sw = w.clone()
        sL = torch.full((), int(L_real), dtype=torch.long, device=self.dev)
        sh, sc = self.h * keep, self.c * keep
        # the warm-up (eager, on a side stream) only before the first capture: it makes what cannot be captured (cuBLAS handles,
        # autograd's device thread, the kept device constants). Later buckets run the same kernels on other sizes (the convolutions'
        # sizes do not depend on the entity rows), and a warm-up there held its own activations outside the pool: +0.6 GB of commit
        # until the chunk end (5 Nov, measured). WARROOM_WARMUP_ALL=1: warm up before every capture
        n_warm = 2 if not self.graphs else (1 if os.environ.get("WARROOM_WARMUP_ALL", "0") == "1" else 0)
        if n_warm:
            saved = [g.clone() for g in self.grads]        # the warm-up's backward adds into the buffers: put back after
            if self.side is None:
                self.side = torch.cuda.Stream(self.dev)
            s = self.side
            s.wait_stream(torch.cuda.current_stream(self.dev))
            with torch.cuda.stream(s):
                for _ in range(n_warm):
                    self._fn(sb, sw, sL, sh, sc)
            torch.cuda.current_stream(self.dev).wait_stream(s)
            torch._foreach_copy_(self.grads, saved)
            del saved
            torch.cuda.synchronize(self.dev)
            torch.cuda.empty_cache()                       # the warm-up's activations: back to the device now
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self.pool, capture_error_mode="thread_local"):
            out = self._fn(sb, sw, sL, sh, sc)
        self.graphs[sig] = (g, sb, sw, sL, sh, sc, out)
        self.n_captured += 1
        self.t_capture += time.time() - t0
        if self.mem:
            torch.cuda.synchronize(self.dev)
            self.log(f"  fast step memory after capture {self.n_captured} (entity rows {b['valid'].shape[-1]}, {len(self.graphs)} graphs, "
                     f"{self.n_resets} resets): {mem_probe(self.dev)}")

    def micro(self, b: dict, w: torch.Tensor, reset: torch.Tensor, L_real: int, before_capture=None) -> None:
        """One micro-batch: b from Data.batch(..., L_pad=bucket_of(L_real)), w (streams, seq) and reset (streams,) on the CPU
        (Streams.next). The memory of slots starting a game is emptied, the gradient added into the buffers.
        before_capture(): called once before a new bucket is captured (the trainer waits for its background chunk load there:
        no other thread's CUDA work while a graph is captured)."""
        keep = to_dev(~reset, self.dev).to(self.h.dtype)[None, :, None]
        wd = to_dev(w.reshape(-1).float(), self.dev)
        if self.keys is None:
            self._first(b, wd, L_real, self.h * keep, self.c * keep)
            return
        if not self.graphs_on:
            self._after(*self._fn(b, wd, L_real, self.h * keep, self.c * keep))
            return
        sig = tuple((k, tuple(b[k].shape)) for k in self.keys)
        ent = self.graphs.get(sig)
        if ent is None:
            if before_capture is not None:
                before_capture()
            try:
                if not self.flat and b["valid"].shape[-1] < self.max_rows:
                    bm = self._padded(b, self.max_rows)        # the largest bucket first (__init__); its replays use real batches
                    self._capture(tuple((k, tuple(bm[k].shape)) for k in self.keys), bm, wd, L_real, keep)
                    del bm
                self._capture(sig, b, wd, L_real, keep)
            except Exception as e:      # a capture that fails: the same function eagerly from here on, said once
                import traceback
                self.graphs_on, self.failed = False, f"{type(e).__name__}: {e}"
                self.log(f"  NOTE fast step: CUDA graph capture failed ({self.failed}); eager masked steps from here\n"
                         + "".join(traceback.format_exception(e)[-12:]))
                torch.cuda.synchronize(self.dev)
                self._after(*self._fn(b, wd, L_real, self.h * keep, self.c * keep))
                return
            ent = self.graphs[sig]
        g, sb, sw, sL, sh, sc, out = ent
        for k in self.keys:
            sb[k].copy_(b[k])
        sw.copy_(wd)
        sL.fill_(int(L_real))
        torch.mul(self.h, keep, out=sh)
        torch.mul(self.c, keep, out=sc)
        g.replay()
        self._after(*out)

    def pre_step(self):
        """Before clip_grad_norm_ and opt.step: the step's one host sync (its row counts and loss). Parameters only absent terms
        reach -> grad None. Returns the step's mean micro-batch loss (float)."""
        v = torch.cat([self.step_rows.double(), self.step_loss[None]]).tolist()
        self.step_rows.zero_()
        self.step_loss.zero_()
        present = {g: v[i] > 0 for i, (g, _) in enumerate(LOSS_GROUPS)}
        self.off = [p for p, gs in self.optional if not any(present.get(g_, False) for g_ in gs)]
        for p in self.off:
            p.grad = None
        self.last_step_loss = v[-1] / self.accum
        return self.last_step_loss

    def note_clip(self, gn: torch.Tensor, max_norm: float = 1.0) -> None:
        self.n_clip += (gn > max_norm).long()

    def post_step(self) -> None:
        for p in self.off:
            p.grad = self.gbuf[id(p)]
        self.off = []
        torch._foreach_zero_(self.grads)

    def flush(self, run: dict, clip: list) -> None:
        """Chunk end: the chunk's term sums into run (the old loop's per-micro-batch float() sums), the clipped steps into clip."""
        if self.acc is not None:
            vals = self.acc.tolist()
            for k, v in zip(self.terms, vals[1:]):
                run[k] = run.get(k, 0.0) + v
            self.acc = None
        clip[0] += int(self.n_clip)
        self.n_clip.zero_()

    def summary(self) -> str:
        return (f"fast step: {self.n_micro} micro-batches, {self.n_captured} CUDA graphs captured in {self.t_capture:.1f} s"
                + (f" ({len(self.graphs)} live, {self.n_resets} resets for a bigger bucket)" if self.graphs_on else "")
                + (f", capture failed ({self.failed})" if self.failed else "")
                + (f"; memory {mem_probe(self.dev)}" if self.mem else ""))


def train_stream(args):
    """Imitation over more games than fit in memory: a fixed 5% of games held out (held_out), the rest read in
    shuffled chunks of `--chunk` files each epoch; evaluation on the held-out games after every epoch."""
    import gc
    dev = getattr(args, "device", None) or "cuda"         # (v7) --device cpu: the hosts' smoke runs
    if dev == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda: no GPU here (a CPU run: --device cpu)")
    amp = dev == "cuda" and os.environ.get("WARROOM_AMP", "1") != "0"      # bf16 autocast on the GPU only, as evaluate does (WARROOM_AMP=0: the fp32 parity check)
    max_steps = int(os.environ.get("WARROOM_MAX_STEPS", "0"))               # test only: stop after this many optimizer steps
    trace_path, trace_acc = os.environ.get("WARROOM_LOSS_TRACE", ""), []    # test only: the loss of each step, to compare bf16 with fp32
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    t0 = time.time()
    z_keep = tuple(args.z_keep) if getattr(args, "z_keep", None) else None
    z_rep = getattr(args, "z_rep", "fixed") or "fixed"
    # top players only (28 Oct): 22% of player-games are their opponents from outside the top group. Winners and losers
    # both stay: each decision carries the game's outcome and the bot plays as the winner (losers sell production
    # buildings 1.6x as often as winners, but winners do too, about once in 11 games)
    top_cache, n_rows, won_cache = {}, {}, {}
    side_cache, type_cache = {}, {}
    side_ok = lambda f: (not args.side or side_cache.get(f) == args.side) and general_ok(f)     # (30 Oct, Plan v2 Run A: one side from scratch)

    def general_ok(f):      # (30 Oct) the file's player, by the index: --general USA is vanilla USA only
        if not args.general:
            return True
        g, slot = os.path.basename(f)[:-4].split("_")
        return any(str(q.get("slot")) == slot and q.get("general") == args.general for q in game_index().get(g, {}).get("players", []))

    # every file's top flag and row count in one parallel pass (29 Oct: two sequential passes over 9,325 files on
    # Modal's network volume took ~1 h before the first step, ~0.1 s an open)
    def head(f):
        try:
            z = np.load(f)
            return (f, int(z["top"]) == 1, int(z["type"].shape[0]), int(z["won"]) == 1 and (not args.side or str(z["side"]) == args.side),
                    str(z["side"]), np.bincount(z["type"].astype(np.int64), minlength=T))
        except Exception:
            return f, False, 0, False, "", np.zeros(T, np.int64)
    from concurrent.futures import ThreadPoolExecutor as _Pool
    with _Pool(32) as ex:
        for f, top, n, w, sd, tc in ex.map(head, sorted(glob.glob(os.path.join(args.data, "*.npz")))):
            side_cache[f], type_cache[f] = sd, tc
            top_cache[f], n_rows[f], won_cache[f] = top, n, w

    def is_top(f):
        if f not in top_cache:
            try:
                top_cache[f] = int(np.load(f)["top"]) == 1
            except Exception:
                top_cache[f] = False
        return top_cache[f]
    files = [f for f in sorted(glob.glob(os.path.join(args.data, "*.npz"))) if is_top(f) and side_ok(f)]
    gid = lambda f: os.path.basename(f).split("_")[0]
    val_files = [f for f in files if held_out(gid(f))][: args.val_files]
    train_files = [f for f in files if not held_out(gid(f)) and (won_cache.get(f) or not args.won_only)]
    val_player_files, file_weight, man_train = [], {}, None
    val_stand_in = False
    top_cut = tuple(args.top_cut) if getattr(args, "top_cut", None) else None     # (4 Nov, Q38) checked by check_stage
    top_cut_md5 = None
    if not os.environ.get("WARROOM_NO_MANIFEST"):     # (3 Nov) split, weights and scope come from DATA_MANIFEST.json; no manifest, no training
        from bot import dataset
        if getattr(args, "stage", None) not in dataset.STAGES:
            raise SystemExit("with a manifest, say which stage: --stage " + ", ".join(f"{k} ({v['name']})" for k, v in dataset.STAGES.items()))
        # (3 Nov, a400fa7) STAGES[3] is the "good players, wins and losses": --won-only is an option on any stage
        # (AlphaStar's winners-only fine-tune), never implied; the won INPUT tells a loss from a win either way
        if top_cut:
            top_cut_md5 = dataset.md5_file(dataset.SKILL)
        files, train_files, val_files, val_player_files, file_weight = dataset.apply_manifest(
            args.data, files, args.val_files, stage=args.stage, winners_only=bool(args.won_only), top_cut=top_cut)
        if not val_files and args.stage == 3:
            # (3 Nov) the one split (bot.dataset.make_split: 5% of all games, by hash) can leave stage 3's 24 games
            # without a held-out game (simulated 3 Nov: 20 train, 1 held-out player, 3 unused, 0 held-out games), and
            # Data needs files. Stage 2's held-out games stand in: they show what the fine-tune keeps of its parent's
            # stage, so they pick no checkpoint (best.pt is not written; the pass is picked by games, Plan v2)
            val_files, val_stand_in = dataset.apply_manifest(args.data, files, args.val_files, stage=2)[2], True
            print(f"  stage 3 has no held-out game: each pass is measured on stage 2's {len(val_files)} held-out games "
                  f"(what the fine-tune keeps); best.pt is not written", flush=True)
        # the manifest is the data set (scope, CRC verdicts, split, winners for the fine-tune: AS-P Methods "only winning
        # replays"); --side and --general still apply on top. The won INPUT is each file's own (npz "won"): a train file the
        # manifest calls a winner but whose npz says otherwise would teach won=0 in a winners-only pass, so it is left out
        disagree = [f for f in train_files if args.won_only and not won_cache.get(f)] if not args.side else []
        if disagree:
            print(f"  {len(disagree)} winners by the index have won=0 in their npz: left out ({os.path.basename(disagree[0])}, ...)", flush=True)
        man_train = train_files = [f for f in train_files if side_ok(f) and f not in set(disagree)]
        val_files = [f for f in val_files if side_ok(f)]
        val_player_files = [f for f in val_player_files if side_ok(f)]
    if getattr(args, "player_cap", None) is not None:
        # (v7, DESIGN_NOTES 4 Nov ~05:30) the run's own cap on the trained seat's player: T5's examples-proportional mixing
        # with a size limit (Raffel et al. 2020, Sec. 3.5.2), dataset.game_weights over this run's train files, one player
        # per file. The manifest is not changed
        if man_train is None:
            raise SystemExit("--player-cap reweights the manifest's train seats: it needs the DATA_MANIFEST")
        from bot import dataset
        file_weight = dataset.seat_weights(args.data, man_train, args.player_cap)
        mass, pl_ = {}, {k: m.get("player") for k, m in dataset.manifest_files(args.data).items()}
        for f, w_ in file_weight.items():
            mass[pl_.get(os.path.basename(f))] = mass.get(pl_.get(os.path.basename(f)), 0.0) + w_
        top_ = max(mass.values()) / max(1e-9, sum(mass.values())) if mass else 0.0
        print(f"  --player-cap {args.player_cap:g}: {len(file_weight)} train seats reweighted, the largest player's share "
              f"{100 * top_:.2f}% (effective players {sum(mass.values()) ** 2 / max(1e-9, sum(v * v for v in mass.values())):.0f})", flush=True)
    sizes = {f: n_rows[f] if f in n_rows else int(np.load(f)["type"].shape[0]) for f in train_files}
    n_train = sum(sizes.values())
    parent_cfg = torch.load(args.init, map_location="cpu", weights_only=False)["cfg"] if args.init else {}
    # (30 Oct) a warm start keeps its parent's list: the map vectors are by position in it
    maps = list(parent_cfg["maps"]) if args.init else map_vocab()
    book = None
    if getattr(args, "style", False):
        from bot.style import StyleBook, held_out_player
        book, players, players_rule = StyleBook(args.data), [], "style"
        pid_of_file = lambda f: book.player_of.get(os.path.basename(f))
        unseen = {f for f in files if pid_of_file(f) is None and held_out_player(next((q.get("id") for q in game_index().get(gid(f), {}).get("players", []) if str(q.get("slot")) == os.path.basename(f)[:-4].split("_")[1]), None))}
        print(f"style from other games' logs; {len(unseen)} files of held-out players never trained on", flush=True)
        train_files = [f for f in train_files if f not in unseen]
        val_files = [f for f in val_files if f not in unseen]
    else:
        unseen = set()
        if args.init and parent_cfg.get("players") is not None:
            # (v7) every warm start keeps its parent's table: the player vectors are by position in it. v6's stage 2 made its
            # own from stage 2's seats and re-initialised the player layer it was handed; stage 3's 24 seats give nobody
            # player_vocab's 20 games (its own, empty table would re-initialise the parent's first layer)
            players, players_rule = list(parent_cfg["players"]), parent_cfg.get("players_rule") or "parent"
        elif man_train is not None:
            # (v7) one table for the whole chain, made once from scratch: the players with >= 20 train seats in stages 1 and
            # 2 together (the manifest's train split, this run's side), so stage 2 trains the vectors stage 1 made, and no
            # held-out player gets a vector nobody trains (v6 counted the stage's held-out files too)
            from bot import dataset
            players = player_vocab([f for f in dataset.stage_files(args.data, (1, 2), "train") if side_ok(f)])
            players_rule = "union_s12_train_20"
        else:
            players, players_rule = player_vocab(files), "files_20"
        print(f"players with their own vector: {len(players)} (>= 20 games each; rule {players_rule})", flush=True)
    val = Data(args.data, dev, files=val_files, split="val", maps=maps, players=players, style_book=book)
    val_p = Data(args.data, dev, files=val_player_files, split="val", maps=maps, players=players, style_book=book) if val_player_files and not args.recipe else None
    print(f"{len(train_files)} training files ({n_train} decisions), {len(val_files)} held-out files "
          f"({val.n} decisions) in {time.time() - t0:.0f} s", flush=True)
    val_dropped = val.dropped

    def wait_for_memory(what):
        # (30 Oct) the PC is shared and froze once; a wait is logged, a silent one looked like a running job
        # (5 Nov) the rule is Windows commit charge < 85% (not free RAM): wait while commit >= --max-commit or physical free
        # < --min-free-mb; checked every 2 s (30 s left the GPU idle: fineD smoke, 1235 MB free at 66% commit)
        import psutil
        said = False
        while True:
            free, cc = psutil.virtual_memory().available, commit_charge()
            if free >= args.min_free_mb * 2 ** 20 and cc < getattr(args, "max_commit", 85.0):
                break
            if not said:
                print(f"  waiting before loading {what}: {free >> 20} MB free (need {args.min_free_mb}), commit {cc:.0f}% "
                      f"(limit {getattr(args, 'max_commit', 85.0):.0f}%)", flush=True)
                said = True
            time.sleep(2)

    if args.recipe:     # (30 Oct) it holds about 3 GB and picks nothing under the recipe: in memory only for the end of a pass
        del val
        gc.collect()
    nt, nu = vocab_sizes()
    seed = int(getattr(args, "seed", 0) or 0)
    if seed:
        # (v7, 4 Nov) another seed: the init, the data order and every training draw change (the held-out measurement keeps
        # its own fixed draws); 0 is the run every model before had (torch's default generator, data order rng 0)
        torch.manual_seed(seed)
    # (v7) z_rep: the plan's representation; alphastar reads N_AS entries, v2 and fixed N_BO; neither v7 arm has the prefix
    # pointer (plan_next): its plan is the net rule's (check_plan_rule)
    net = Net(nt, nu, d=args.d, layers=args.layers, history=not args.no_history, cont=CONT,
              pointer=not args.legacy_units, angle_bins=ANGLE_BINS, v2=True, loc_margin=LOC_MARGIN,
              v3=args.v3, memory=args.memory, n_maps=len(maps), events=args.events, delay_fine=True, coord=True, offset=True,
              plan_next=not getattr(args, "fixed_z", False) and z_rep == "fixed", n_bo=N_AS if z_rep == "alphastar" else N_BO,
              players=players, style=book is not None,
              hist="kept" if HIST_KEPT else "all", plan_rule=PLAN_RULE, btn=len(buttons.STATES) if BTN else 0,
              view_mask=VIEW_MASK, angle_loc=bool(getattr(args, "angle_loc", False)), z_rep=z_rep,
              spawn=bool(getattr(args, "spawn", False)), guard_arg=GUARD_ARG,
              hist_split=bool(getattr(args, "hist_split", False)),
              hist_split_enc=bool(getattr(args, "hist_split_enc", False))).to(dev)
    if args.init:
        new, unused = warm_start(net, torch.load(args.init, map_location=dev, weights_only=False)["state"], parent_cfg)
        print(f"warm start from {args.init}: new tensors {new}", flush=True)
    print(f"WarRoom-Net: {sum(p.numel() for p in net.parameters()) / 1e6:.1f} M parameters", flush=True)
    global RECIPE, TYPE_W, UNITS_LOSS, HIST_DROP, HIST_DROP_FIELDS, TYPE_ADJ
    HIST_DROP = float(getattr(args, "hist_drop", 0.0) or 0.0)       # (5 Nov, fix D) training's history dropout
    if not 0.0 <= HIST_DROP <= 1.0:
        raise SystemExit(f"--hist-drop {HIST_DROP}: a probability in [0, 1]")
    HIST_DROP_FIELDS = getattr(args, "hist_drop_fields", "all") or "all"
    type_adjust = parse_type_adjust(getattr(args, "type_logit_adjust", None))
    TYPE_ADJ = None if type_adjust is None else torch.tensor([type_adjust.get(t, 0.0) for t in S.ORDERS], dtype=torch.float32, device=dev)
    type_loss = getattr(args, "type_loss", "weighted") or "weighted"
    ul = getattr(args, "units_loss", None)
    if ul and not args.recipe:
        raise SystemExit("--units-loss sets the --recipe units loss (without --recipe the units head's loss is the mean): add --recipe")
    # (v7) the units loss goes with the type loss; --units-loss sets it alone (a one-variable ablation, 4 Nov)
    UNITS_LOSS = ul or ("stop" if args.recipe and type_loss == "plain" else "end_x2")
    if getattr(args, "stage", None) == 3 and args.init:
        # (v7) a fine-tune keeps its parent's loss (Unplugged FT-BC: the same loss on other data at a lower rate)
        p_tl = parent_cfg.get("type_loss") or ("weighted" if parent_cfg.get("type_w") is not None else "plain")
        if p_tl != type_loss:
            raise SystemExit(f"--stage 3 keeps its parent's loss: the parent was trained with --type-loss {p_tl}, this run {type_loss}")
        p_ul = parent_cfg.get("units_loss") or "end_x2"
        if p_ul != UNITS_LOSS:
            raise SystemExit(f"--stage 3 keeps its parent's loss: the parent's units loss was {p_ul}, this run's {UNITS_LOSS}")
    if args.recipe and type_loss == "plain":
        # (v7) no per-type order weights: every decision counts once, so the type head learns the players' own rates
        # (Menon et al. 2021: a loss weighted by class is a logit adjustment that play must undo; v6's weights put the
        # bot's guard and waypoint rates above the pros', docs/BOT_VS_PROS)
        RECIPE, TYPE_W = True, None
        print("order weights: none (--type-loss plain)", flush=True)
    elif args.recipe:
        RECIPE = True
        tc = sum(type_cache[f] for f in train_files)
        w, src = type_weights(tc, len(train_files)), f"{len(train_files)} replays"
        if getattr(args, "stage", None) == 3:
            # (3 Nov) a fine-tune changes the data and the rate, not the loss (Unplugged FT-BC): the parent's order
            # weights (20 games' own counts would weigh any order seen once or twice x10)
            pw = parent_cfg.get("type_w")
            if pw is not None and len(pw) == len(w):
                w, src = np.asarray(pw, np.float32), "the parent (stage-3 fine-tune: the same loss)"
            else:
                print("  NOTE the parent records no order weights: stage 3's own games weigh the orders", flush=True)
        TYPE_W = torch.as_tensor(w, device=dev)
        names = {v: k for k, v in OT.items()}
        print(f"order weights from {src}: " + ", ".join(f"{names[t]} {w[t]:.2f}" for t in np.argsort(-tc) if tc[t] and w[t] != 1), flush=True)
    # (5 Nov) Wen et al. 2020's copycat fix, the target-conditioned adversary (bot/wen_tca.py): D predicts the previous kept
    # order from the memory core's output and the current label; the encoder gets -alpha w_type dCE_D/dh (Algorithm 1)
    tca = None
    wen_alpha = float(getattr(args, "wen_alpha", 0.0) or 0.0)
    if wen_alpha > 0:
        if not args.memory:
            raise SystemExit("--wen-alpha: the adversary reads the memory core's output; it needs --memory")
        if getattr(net, "hist_split", False):
            raise SystemExit("--wen-alpha with --hist-split: not one of the published set-ups")
        from bot import wen_tca
        tca = wen_tca.WenTCA.from_net(net, wen_alpha, lr_d=float(getattr(args, "wen_lr_d", 4e-4)),
                                      noise=float(getattr(args, "wen_noise", 0.0) or 0.0), prev=getattr(args, "wen_prev", "type+item"),
                                      noise_scale=getattr(args, "wen_noise_scale", "abs") or "abs",
                                      w_type=(RECIPE_W["type"] / RECIPE_SUM) if RECIPE else 1.0, device=dev)
        print(f"Wen et al. 2020 TCA: {tca.settings()}", flush=True)

    TCA_LOG_KEYS = ("tca_ce_t", "tca_base_t", "tca_acc_t", "tca_ce_i", "tca_d", "tca_ce_g", "tca_base_g")

    def _tca_sd() -> dict:
        """The adversary in every checkpoint and resume file of this run, under its own top-level key (the Net's state is v7's)."""
        return {"wen_tca": tca.state_dict()} if tca is not None else {}
    # (v7, z_rep v2) Z_DIAGNOSIS 5's plan training: borrowed plans from the v7 library (train games only), field drop, done
    # jitter (PlanFeeder, per stream slot). Held-out games are measured on their own plans, as play hands a game its plan
    lib_v7, plans_v7_md5 = None, None
    if getattr(args, "plans_v7", ""):
        from bot import dataset
        plans_v7_md5 = dataset.md5_file(args.plans_v7)
        if z_rep == "v2" and float(getattr(args, "borrow_p", 0) or 0) > 0:
            names_ = ({k for k, m in dataset.manifest_files(args.data).items() if m["split"] == "train"} if man_train is not None
                      else {os.path.basename(f) for f in train_files})
            lib_v7 = PlanLibraryV7(args.plans_v7, train_names=names_)
            print(f"  borrowed plans: {lib_v7.summary()}", flush=True)
    use_feeder = z_rep == "v2" and args.memory and (lib_v7 is not None or float(getattr(args, "field_drop", 0) or 0) > 0
                                                    or float(getattr(args, "done_jitter", 0) or 0) > 0)
    probe_files = []
    if int(getattr(args, "train_probe", 0) or 0) > 0:
        # (v7) a fixed sample of training files measured like the held-out ones: the train / held-out gap per head
        probe_files = [train_files[i] for i in sorted(np.random.default_rng(12345).permutation(len(train_files))[:args.train_probe])]
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    # (5 Nov, perf) the micro-batch without host syncs, a CUDA graph per entity bucket on the GPU (FastStep). The old step stays
    # for what FastStep does not cover (the Wen adversary, hist_split, style, the legacy units head) and with WARROOM_FAST=0;
    # WARROOM_GRAPHS=0: the sync-free step run eagerly; WARROOM_L_BUCKET: the entity bucket (64)
    fast = None
    if (args.memory and tca is None and not net.hist_split and not net.style and net.pointer
            and os.environ.get("WARROOM_FAST", "1") != "0"):
        # (5 Nov, memory) buckets of 64 entity rows: at most 8 graphs (each graph held ~45 MB of host commit; 16 at 32 rows), for
        # ~2.5% more GPU time on padding
        fast = FastStep(net, args.streams, args.seq, args.accum, amp, dev, graphs=os.environ.get("WARROOM_GRAPHS", "1") != "0",
                        bucket=int(os.environ.get("WARROOM_L_BUCKET", "64")))
    elif args.memory:
        print("  fast step off (WARROOM_FAST=0, or the Wen adversary / hist_split / style / legacy units head): the old step", flush=True)
    # (the dataset grows while it trains: games cut at a drift point on hosta are replaced by the PC's full-length
    # runs, read again at every pass; the schedule allows for 30% more decisions)
    if args.memory:
        # whole games side by side: a step takes `seq` decisions of each of `streams` games, and a game's last step
        # is part padding (29 Oct dry run: the plain row count ran out before the data did)
        per_pass = sum(-(-n // args.seq) for n in sizes.values()) / args.streams
        if args.train_files:
            per_pass *= min(1.0, args.train_files / max(1, len(sizes)))
        total = max(1, int(per_pass * 1.3) * args.epochs)
    else:
        total = max(1, int(n_train * 1.3) // args.bs * args.epochs)
    if args.recipe:     # (steps are only reported: the rate follows the decisions really seen, recipe_lr)
        total = max(1, n_train * args.epochs // ((args.streams * args.seq if args.memory else args.bs) * args.accum))
        sched = None
    else:
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=total + 10, pct_start=0.03)
    os.makedirs(args.out, exist_ok=True)
    log = open(os.path.join(args.out, "train_log.jsonl"), "a", encoding="utf-8")
    cfg = {"n_tmpl": nt, "n_upg": nu, "d": args.d, "layers": args.layers, "history": net.history, "cont": net.cont,
           "pointer": net.pointer, "angle_bins": net.angle_bins, "v2": net.v2, "loc_margin": net.loc_margin,
           "v3": net.v3, "memory": net.memory, "n_maps": net.n_maps, "maps": maps, "events": net.events,
           "delay_fine": net.delay_fine, "coord": net.coord, "offset": net.offset, "plan_next": net.plan_next, "n_bo": net.n_bo, "players": net.players, "style": net.style,
           "hist": "kept" if HIST_KEPT else "all", "plan_rule": PLAN_RULE, "btn": net.btn, "view_mask": net.view_mask,
           "angle_loc": net.angle_loc, "z_rep": net.z_rep, "spawn": net.spawn, "guard_arg": net.guard_arg,
           "z_keep": list(z_keep) if z_keep else None, "refused_upgrades": bool(REFUSED_UPGRADES),
           "manifest": man_train is not None, "stage": getattr(args, "stage", None), "won_only": bool(args.won_only),
           "lr": args.lr, "type_w": [float(x) for x in TYPE_W.tolist()] if args.recipe and TYPE_W is not None else None,
           "noop": "engine",
           # (v7) how the run was made (TRAIN_RECORD): every flag the v7 chain sets
           "type_loss": type_loss if args.recipe else None, "units_loss": UNITS_LOSS if args.recipe else None,
           "hist_drop": HIST_DROP,       # (5 Nov, fix D) the share of training decisions with their history blanked
           "hist_drop_fields": HIST_DROP_FIELDS, "type_adjust": type_adjust,     # (5 Nov, it09)
           "player_cap": getattr(args, "player_cap", None),
           "z_drop": None if z_keep else float(args.z_drop), "borrow_p": float(getattr(args, "borrow_p", 0) or 0),
           "done_jitter": float(getattr(args, "done_jitter", 0) or 0), "field_drop": float(getattr(args, "field_drop", 0) or 0),
           "plans_v7": getattr(args, "plans_v7", "") or None, "plans_v7_md5": plans_v7_md5,
           "players_rule": players_rule, "keep_every": int(getattr(args, "keep_every", 1) or 1), "warmup": float(args.warmup),
           "epochs": int(args.epochs), "seed": seed,
           "top_cut": [float(x) for x in top_cut] if top_cut else None, "top_cut_md5": top_cut_md5}
    if net.hist_split:
        # (5 Nov) written only when on: Net(**cfg) of a tree without hist_split (the gate trees, the RL tree) then loads every other
        # model this trainer makes (their default is off)
        cfg["hist_split"], cfg["hist_split_enc"] = True, net.hist_split_enc
    if args.init:     # (3 Nov) a stage warm-started from a parent trained on other input/label definitions: said, and kept in cfg
        pc = parent_cfg
        diff = {k: (pc.get(k, d0), cfg[k]) for k, d0 in INPUT_DEFS if pc.get(k, d0) != cfg[k]}
        if "plan_next" in pc and pc["plan_next"] != net.plan_next:     # (--fixed-z from a plan-pointer parent)
            diff["plan_next"] = (pc["plan_next"], net.plan_next)
        if diff:
            print(f"  NOTE warm start from a parent with other definitions (parent, now): {diff}", flush=True)
        cfg["init"], cfg["init_cfg_diff"] = args.init, {k: list(v) for k, v in diff.items()}
        if getattr(args, "stage", None) == 3 and (new or unused or diff):
            # a fine-tune at 1e-5 cannot learn a new layer or a changed input: stage 3 starts as exactly its parent
            raise SystemExit(f"--stage 3 fine-tunes its parent as it is (Unplugged FT-BC: the same net and loss on other data "
                             f"at a lower rate), but here new tensors {new}, parent tensors dropped or cut {unused}, other "
                             f"definitions (parent, now) {diff}: give the parent's flags")
    print(f"held-out decisions left out as clicks that did nothing: {val_dropped}", flush=True)
    step, best, rng, first_ep, micro = 0, -1.0, np.random.default_rng(seed), 0, 0
    mid = None
    resume = os.path.join(args.out, "resume.pt")
    if args.resume and os.path.isfile(resume):       # (the PC froze on 29 Oct: a run restarts from its last finished pass)
        ck = torch.load(resume, map_location=dev, weights_only=False)
        net.load_state_dict(ck["state"])
        opt.load_state_dict(ck["opt"])
        if tca is not None:      # (5 Nov) the adversary carries on too (a resume without it would restart D from scratch)
            if "wen_tca" not in ck:
                raise SystemExit(f"{resume} holds no Wen TCA state: it was not written by a --wen-alpha run")
            tca.load_state_dict(ck["wen_tca"])
        step, first_ep = ck["step"], ck["epoch"]
        rng.bit_generator.state = ck["rng"]
        print(f"resumed after pass {first_ep}, step {step}", flush=True)
        mid = ck if ck.get("chunk_next") is not None else None     # (4 Nov) saved at a chunk end inside pass first_ep: carry on at that chunk
        if mid is not None:
            print(f"  resumed inside pass {first_ep + 1} at file {mid['chunk_next']}, {mid['elapsed']:.0f} s of the budget already used", flush=True)
    budget_s = float(getattr(args, "max_minutes", 0) or 0) * 60.0
    t_loop = time.time() - (mid["elapsed"] if mid is not None else 0.0)     # the budget runs on from what the stopped run used
    snap_every = float(getattr(args, "snapshot_min", 0) or 0) * 60.0
    snap_next = (math.floor((time.time() - t_loop) / snap_every) + 1) * snap_every if snap_every > 0 else None
    out_of_time = False
    for ep in range(first_ep, args.epochs):
        te, run, nb, clip = time.time(), {}, 0, [0, 0]
        if man_train is not None:      # (3 Nov) with a manifest the set is fixed: a re-read of the folder would bring back the
            train_files = [f for f in man_train if f not in unseen]     # held-out players' games and the excluded ones
        else:
            train_files = [f for f in sorted(glob.glob(os.path.join(args.data, "*.npz"))) if not held_out(gid(f)) and is_top(f) and side_ok(f)
                           and f not in unseen and (won_cache.get(f) or not args.won_only)]
        rng_ep = rng.bit_generator.state          # the draw this pass's order is made with (a mid-pass resume makes it again)
        if mid is not None and ep == first_ep:
            rng.bit_generator.state = mid["rng_ep"]
        order = weighted_order([file_weight.get(f, 1.0) for f in train_files], rng)
        if mid is not None and ep == first_ep:
            rng.bit_generator.state = mid["rng"]       # and the stream goes on from the chunk end it stopped at
        if args.train_files:
            order = order[:args.train_files]
        starts = list(range(0, len(order), args.chunk))
        i0 = resume_index(starts, mid["chunk_next"]) if mid is not None and ep == first_ep else 0
        job_name = "train_" + os.path.basename(os.path.normpath(args.out))
        job_t = [0.0]
        def _job(files_done, every: float = 0.0):
            # (3 Nov) done/total in FILES, which is what the run really takes: the step count is a plan (rows / (streams x seq x accum))
            # that ignores idle streams and padding, so a step ETA ran 3x short (user: no time shown, 558 steps against ~2000)
            # (5 Nov, perf) every: at most once in that many seconds (it was a file write per micro-batch)
            if every and time.time() - job_t[0] < every:
                return
            job_t[0] = time.time()
            try:
                from bot import jobs
                jobs.update(job_name, *train_progress(os.path.basename(os.path.normpath(args.out)), ep, args.epochs, files_done,
                                                      len(order), budget_s, time.time() - t_loop, step))
            except Exception:
                pass
        _job(0)
        pend = []
        def flush_parts():
            for p_ in pend:
                for k_, v_ in p_.items():
                    run[k_] = run.get(k_, 0.0) + float(v_)
            pend.clear()
        if args.memory and args.chunk < 4 * args.streams:
            print(f"  NOTE --chunk {args.chunk} holds fewer than 4x --streams ({args.streams}) games: streams sit idle at the end of every chunk "
                  f"(the step count and the speed suffer); --chunk {4 * args.streams} or more fills them", flush=True)
        load_prof = {}
        def load(c):
            wait_for_memory(f"chunk {c}")
            t_l, dec0 = time.time(), LOAD_STATS["decode"]
            d_ = Data(args.data, dev, files=[train_files[i] for i in order[c:c + args.chunk]], split="train", maps=maps,
                      players=players, style_book=book, seed=ep)
            load_prof[c] = (time.time() - t_l, LOAD_STATS["decode"] - dec0)
            return d_
        # the next chunk loads in the background while this one trains (reading is ~1 ms a decision)
        from concurrent.futures import ThreadPoolExecutor
        pool = ThreadPoolExecutor(max_workers=1)
        nxt = pool.submit(load, starts[i0]) if i0 < len(starts) else None
        for ci, c in enumerate(starts):
            if ci < i0:
                continue
            t_ch, t_w = time.time(), time.time()
            tca_run0 = ({k_: run.get(k_, 0.0) for k_ in TCA_LOG_KEYS}, nb) if tca is not None else None
            data = nxt.result()
            t_w = time.time() - t_w          # the main thread waited this long for the chunk: a GPU idle from data
            t_gather = t_sync = 0.0
            if ci + 1 < len(starts):
                nxt = pool.submit(load, starts[ci + 1])
            perm = data.train_idx[torch.randperm(len(data.train_idx), device=dev)]
            st = Streams(data.file_rows, args.streams, args.seq, rng, z_drop=args.z_drop, z_keep=z_keep) if args.memory else None
            feeder = (PlanFeeder(data, args.streams, args.seq, np.random.default_rng(int(rng.integers(2 ** 62))), lib=lib_v7,
                                 borrow_p=float(getattr(args, "borrow_p", 0) or 0), field_drop=float(getattr(args, "field_drop", 0) or 0),
                                 done_jitter=float(getattr(args, "done_jitter", 0) or 0)) if use_feeder else None)
            state = None
            if fast is not None:
                fast.new_chunk()
            chunk_rows, seen = max(1, sum(len(r) for r in data.file_rows) if args.memory else len(perm)), 0
            for i in range(10 ** 9 if args.memory else len(perm) // args.bs):
                if (budget_s and time.time() - t_loop >= budget_s) or (max_steps and step >= max_steps):
                    out_of_time = True
                    break
                if step >= total and not args.memory and not args.recipe:
                    break
                loss = parts = None
                if args.memory:
                    idx, w, reset, zon, done = st.next()
                    if done:
                        break
                    seen += int(w.sum())
                    t_g = time.time()
                    fi_ = idx.flatten()
                    L_real = int(data.ent_n_cpu[fi_].max()) if fast is not None else None
                    b = data.batch(fi_, L_pad=fast.bucket_of(L_real) if fast is not None else None)
                    t_gather += time.time() - t_g
                    b["z_on"] = to_dev(zon.repeat_interleave(args.seq), dev)
                    if z_keep:
                        b["z_on_cum"] = to_dev(st.zon_cum.repeat_interleave(args.seq), dev)
                    if feeder is not None:      # (v7, z_rep v2) borrowed plans, field drop, done jitter
                        feeder.step(b, st.cur, reset)
                    b = hist_dropped(b, HIST_DROP)      # (5 Nov, fix D) history dropout; 0 = off
                    b["pid"] = torch.where((b["fidx"] * 7919 + ep * 13) % 5 != 0, b["pid"], 0)   # 20% of games: anyone
                    if "style_k_u" in b:   # 20% of games without a style, so "anyone" works too
                        b["style_k_u"] = torch.where((b["style_fidx_u"] * 7919 + ep * 13) % 5 != 0, b["style_k_u"], 0)
                    if fast is not None:      # (5 Nov, perf) no host sync; a CUDA graph per entity bucket
                        fast.micro(b, w, reset, L_real, before_capture=lambda: nxt is not None and nxt.result())
                    else:
                        state = reset_state(state, reset)
                        with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                            loss, parts, state = seq_losses(net, b, args.streams, args.seq, state, to_dev(w, dev), tca=tca)
                else:
                    seen += args.bs
                    b = data.batch(perm[i * args.bs:(i + 1) * args.bs])
                    b["pid"] = torch.where((b["fidx"] * 7919 + ep * 13) % 5 != 0, b["pid"], 0)
                    if net.v3:
                        if z_keep:
                            b["z_on"] = (torch.rand(b["type"].shape[0], device=dev) < z_keep[0]).float()
                            b["z_on_cum"] = (torch.rand(b["type"].shape[0], device=dev) < z_keep[1]).float()
                        else:
                            b["z_on"] = (torch.rand(b["type"].shape[0], device=dev) >= args.z_drop).float()
                    with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                        loss, parts = losses(net, b)
                if loss is not None:        # (FastStep did its backward inside the micro-batch)
                    (loss / args.accum).backward()
                if tca is not None:
                    tca.backward_d(args.accum)      # (Wen et al. Algorithm 1 step 3) D's own loss, on the encoder's output detached
                micro += 1
                nb += 1
                if trace_path and loss is not None:
                    trace_acc.append(loss.detach())
                if micro % args.accum == 0:
                    if fast is not None:
                        t_s = time.time()
                        step_loss = fast.pre_step()      # the step's one host sync; parameters of absent optional terms: grad None
                        t_sync += time.time() - t_s
                        if trace_path:
                            with open(trace_path, "a") as tf:
                                tf.write(f"{step} {step_loss:.6f}" + chr(10))
                    elif trace_path:
                        with open(trace_path, "a") as tf:
                            tf.write(f"{step} {float(torch.stack(trace_acc).mean()):.6f}" + chr(10))
                        trace_acc.clear()
                    if args.recipe:
                        for g in opt.param_groups:
                            g["lr"] = recipe_lr(args.lr, ((time.time() - t_loop) / budget_s) if budget_s else (ep + (ci + min(1.0, seen / chunk_rows)) / len(starts)) / args.epochs, args.warmup)
                    if fast is not None:
                        fast.note_clip(nn.utils.clip_grad_norm_(net.parameters(), 1.0))     # counted on the device, read at the chunk end
                    else:
                        t_s = time.time()
                        gn = float(nn.utils.clip_grad_norm_(net.parameters(), 1.0))     # waits for the GPU to finish the step's queued work
                        t_sync += time.time() - t_s
                        clip[0] += gn > 1.0
                    clip[1] += 1
                    opt.step()
                    if fast is not None:
                        fast.post_step()      # the .grad buffers back (the graphs write into them) and zeroed in place
                    else:
                        opt.zero_grad(set_to_none=True)
                    if tca is not None:
                        tca.step()        # E,F and D each take their step on the same minibatch (Algorithm 1)
                    if sched is not None and step < total:
                        sched.step()      # (with memory the passes may run a little past the plan: the rate stays low)
                    step += 1
                if parts is not None:
                    pend.append({k: v.detach() for k, v in parts.items()})     # (4 Nov) read back at the step boundary, in the same order: no GPU wait per micro-batch
                if micro % args.accum == 0:
                    flush_parts()
                _job(c + min(1.0, seen / chunk_rows) * len(order[c:c + args.chunk]), every=2.0)     # (3 Nov) per step: a chunk takes ~10 s
            flush_parts()
            if fast is not None:
                fast.flush(run, clip)       # the chunk's loss terms and clipped steps (one read)
            lp = load_prof.pop(c, (0.0, 0.0))
            print(f"    prof: chunk {time.time() - t_ch:.1f} s = data wait {t_w:.1f} + batch gather/H2D {t_gather:.1f} + GPU sync {t_sync:.1f} + "
                  f"python/launch {time.time() - t_ch - t_w - t_gather - t_sync:.1f}; its load (background thread) {lp[0]:.1f} s, of it per-file {lp[1]:.1f} s; "
                  f"{int(seen)} decisions", flush=True)
            if fast is not None:
                print("    " + fast.summary(), flush=True)
            del data, perm
            gc.collect()
            torch.cuda.empty_cache()
            fd = min(c + args.chunk, len(order))
            est = max(total, int(round(step * len(order) / fd)))     # steps at the rate of files so far (the plan total ignores idle streams)
            print(f"  epoch {ep + 1}: {fd}/{len(order)} files, step {step}/{est}, "
                  f"{time.time() - te:.0f} s", flush=True)
            if tca_run0 is not None and nb > tca_run0[1]:     # (Wen TCA) this chunk's means: D's CE on the previous type v the base rate
                print("    tca chunk: " + ", ".join(f"{k_[4:]} {(run.get(k_, 0.0) - tca_run0[0][k_]) / (nb - tca_run0[1]):.3f}"
                                                    for k_ in TCA_LOG_KEYS), flush=True)
            if args.recipe and amp:     # (30 Oct) what stays in memory with no chunk loaded (pinned: the GPU's only)
                import psutil
                h = torch.cuda.host_memory_stats()
                print(f"    memory: process {psutil.Process().memory_info().rss >> 20} MB, free {psutil.virtual_memory().available >> 20} MB, "
                      f"pinned kept {h.get('NumBytesCached', 0) >> 20} MB, pinned in use {h.get('CurrentMemoryAllocated', h.get('Allocated', {}).get('current', 0) if isinstance(h.get('Allocated'), dict) else 0) >> 20} MB", flush=True)
            try:                    # the progress window (30 Oct night: local runs had no bar)
                from bot import jobs
                jobs.update("train_" + os.path.basename(os.path.normpath(args.out)),
                            *train_progress(os.path.basename(os.path.normpath(args.out)), ep, args.epochs, min(c + args.chunk, len(order)),
                                            len(order), budget_s, time.time() - t_loop, step))
            except Exception:
                pass
            torch.save({**_tca_sd(), "cfg": cfg, "state": net.state_dict(), "epoch": ep + 1, "step": step}, os.path.join(args.out, "last.pt"))
            if snap_next is not None and not out_of_time and time.time() - t_loop >= snap_next:
                import shutil
                snap = os.path.join(args.out, f"snap_{(time.time() - t_loop) / 60:.0f}m_s{step}.pt")
                shutil.copyfile(os.path.join(args.out, "last.pt"), snap + ".tmp")
                os.replace(snap + ".tmp", snap)
                snap_next = (math.floor((time.time() - t_loop) / snap_every) + 1) * snap_every
                print(f"  snapshot {snap}", flush=True)
            if args.recipe and budget_s and not out_of_time:
                # (4 Nov) a budget run can be stopped by the memory guard: resume.pt at every chunk end (model, optimizer, step, the pass's
                # order draw, the stream's state, the budget used) lets tools/train_local.py carry on with the rest of the time
                torch.save({**_tca_sd(), "state": net.state_dict(), "opt": opt.state_dict(), "epoch": ep, "step": step, "rng": rng.bit_generator.state,
                            "rng_ep": rng_ep, "chunk_next": c + args.chunk, "elapsed": time.time() - t_loop}, resume + ".tmp")
                os.replace(resume + ".tmp", resume)
                with open(resume + ".json.tmp", "w") as jf:      # the launcher reads the budget used from here (it cannot load torch)
                    json.dump({"elapsed": time.time() - t_loop, "chunk_next": c + args.chunk, "step": step}, jf)
                os.replace(resume + ".json.tmp", resume + ".json")
            if out_of_time:
                break
        pool.shutdown(wait=not out_of_time, cancel_futures=out_of_time)
        if out_of_time:
            print(f"--max-minutes {args.max_minutes:g}: stopped at step {step}, {time.time() - t_loop:.0f} s; saved {os.path.join(args.out, 'last.pt')}", flush=True)
            print(f"done in {time.time() - t0:.0f} s; budget run, no held-out pass", flush=True)
            return
        if args.recipe and budget_s:
            # (5 Nov) a --max-minutes run picks nothing by the held-out score and ends with no held-out pass: none between passes
            # either. In fineD run 1 the pass-1 held-out set (val + val players) pushed commit charge to 88% and the launcher stopped
            # the run 6 min into its 15. The offline check (tools/v7_regression/type_eval.py) measures the held-out set afterwards
            torch.save({**_tca_sd(), "state": net.state_dict(), "opt": opt.state_dict(), "epoch": ep + 1, "step": step, "rng": rng.bit_generator.state}, resume)
            log.write(json.dumps({"epoch": ep + 1, "step": step, "s": round(time.time() - te, 1), "lr": opt.param_groups[0]["lr"],
                                  "clipped": clip, "loss": {k: round(v / max(1, nb), 3) for k, v in run.items()}, "held_out": None}) + "\n")
            log.flush()
            print(f"epoch {ep + 1} ({time.time() - te:.1f} s, step {step}): budget run, no held-out pass between passes", flush=True)
            continue
        if args.recipe:
            # (3 Nov) resume.pt is written BEFORE the held-out pass: a crash in it loses nothing (--resume carries on at the next pass)
            torch.save({**_tca_sd(), "state": net.state_dict(), "opt": opt.state_dict(), "epoch": ep + 1, "step": step, "rng": rng.bit_generator.state}, resume)
            opt.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
            wait_for_memory("the held-out set")
            mk = lambda fs: Data(args.data, dev, files=fs, split="val", maps=maps, players=players, style_book=book)
            ev = evaluate_chunked(net, mk, val_files, args.chunk, args.streams, args.seq)
            ev_p = evaluate_chunked(net, mk, val_player_files, args.chunk, args.streams, args.seq) if val_player_files else None
            ev_tr = evaluate_chunked(net, mk, probe_files, args.chunk, args.streams, args.seq) if probe_files else None
        else:
            ev = evaluate(net, val)
            ev_p = evaluate(net, val_p) if val_p is not None else None      # players never trained on
            ev_tr = None
        shown = lambda e: " ".join(f"{k} {v:.2f}" for k, v in e.items() if not k.startswith(("rate_", "tail_")))     # (v7) rates, tail counts: the log only
        if ev_p:
            print("  held-out PLAYERS: " + shown(ev_p), flush=True)
        if ev_tr:
            print("  train probe: " + shown(ev_tr), flush=True)
        if args.recipe:
            gc.collect()
            torch.cuda.empty_cache()
        rec = {"epoch": ep + 1, "step": step, "s": round(time.time() - te, 1), "lr": opt.param_groups[0]["lr"], "clipped": clip,
               "loss": {k: round(v / max(1, nb), 3) for k, v in run.items()}, "held_out": {k: round(v, 4) for k, v in ev.items()},
               "held_out_players": {k: round(v, 4) for k, v in (ev_p or {}).items()},
               "train_probe": {k: round(v, 4) for k, v in (ev_tr or {}).items()}}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(f"epoch {ep + 1}/{args.epochs} ({rec['s']} s): " + shown(ev), flush=True)
        score = ev["type"] + ev["units_f1"] + ev["loc_within2"] + ev["tmpl"]
        torch.save({**_tca_sd(), "cfg": cfg, "state": net.state_dict(), "epoch": ep + 1, "held_out": ev}, os.path.join(args.out, "last.pt"))
        keep_n = max(1, int(getattr(args, "keep_every", 1) or 1))
        if (args.keep_passes and ((ep + 1) % keep_n == 0 or ep + 1 == args.epochs)
                and not (args.ladder_every and (ep + 1) % args.ladder_every == 0)):
            # (3 Nov) every pass kept (38 MB each): the pass is picked by games afterwards, on hosts Modal can't reach;
            # (v7) --keep-every N: every N-th pass and the last
            torch.save({**_tca_sd(), "cfg": cfg, "state": net.state_dict(), "epoch": ep + 1, "held_out": ev},
                       os.path.join(args.out, f"pass_{ep + 1}.pt"))
        if args.ladder_every and (ep + 1) % args.ladder_every == 0:
            # the checkpoint is chosen by played games only (Plan v2): each one goes to hosta, the result to ladder_curve.jsonl
            ck = os.path.join(args.out, f"pass_{ep + 1}.pt")
            torch.save({**_tca_sd(), "cfg": cfg, "state": net.state_dict(), "epoch": ep + 1, "held_out": ev}, ck)
            import subprocess
            subprocess.Popen([sys.executable, "-m", "bot.auto_ladder", ck], cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS,
                             stdout=open(ck + ".ladder.log", "w"), stderr=subprocess.STDOUT)
        if score > best and not args.recipe and not val_stand_in:     # (held-out score picks nothing under the recipe)
            best = score
            torch.save({**_tca_sd(), "cfg": cfg, "state": net.state_dict(), "epoch": ep + 1, "held_out": ev}, os.path.join(args.out, "best.pt"))
    print(f"done in {time.time() - t0:.0f} s; best held-out score {best:.3f}", flush=True)
    try:
        from bot import jobs
        jobs.finish("train_" + os.path.basename(os.path.normpath(args.out)))
    except Exception:
        pass


def take_train_lock(args):
    """(4 Nov) PC memory is shared: any training, CPU included, holds C:\WarRoomBot\gpu_train.lock. A run started by
    tools/train_local.py (whose pid is in the lock, an ancestor of this process) already has it. --no-lock: tiny unit tests under 500 MB."""
    if getattr(args, "no_lock", False):
        return
    # one implementation for every entry point (bot/learner_lock.py: atomic, pid + create time, stale broken safely, inherited from a launcher)
    from bot import learner_lock
    learner_lock.acquire("bot.imitate train", out=getattr(args, "out", "") or "",
                         wait_s=float(os.environ.get("WARROOM_LOCK_WAIT_S", "600")), log=lambda m: print(m, flush=True))


def train(args):
    take_train_lock(args)
    if args.stream:
        prof_path = os.environ.get("WARROOM_CPROFILE", "")     # test only: where the Python time of a run goes (tottime), written when it ends
        if not prof_path:
            return train_stream(args)
        import cProfile
        import pstats
        pr = cProfile.Profile()
        try:
            return pr.runcall(train_stream, args)
        finally:
            with open(prof_path, "w") as pf:
                pstats.Stats(pr, stream=pf).sort_stats("tottime").print_stats(45)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    t0 = time.time()
    data = Data(args.data, dev)
    print(f"{data.n} decisions from {data.games} games on {dev} "
          f"({len(data.train_idx)} train / {len(data.val_idx)} held out) in {time.time() - t0:.0f} s", flush=True)
    nt, nu = vocab_sizes()
    net = Net(nt, nu, d=args.d, layers=args.layers, history=not args.no_history, cont=CONT,
              pointer=not args.legacy_units, angle_bins=ANGLE_BINS, v2=True, loc_margin=LOC_MARGIN,
              btn=len(buttons.STATES) if BTN else 0, view_mask=VIEW_MASK, angle_loc=bool(getattr(args, "angle_loc", False))).to(dev)
    print(f"WarRoom-Net: {sum(p.numel() for p in net.parameters()) / 1e6:.1f} M parameters", flush=True)
    print(f"decisions left out as clicks that did nothing: {data.dropped}", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    steps_per_epoch = len(data.train_idx) // args.bs
    total = steps_per_epoch * args.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=total, pct_start=0.05)
    os.makedirs(args.out, exist_ok=True)
    log = open(os.path.join(args.out, "train_log.jsonl"), "a", encoding="utf-8")
    step, best = 0, -1.0
    for ep in range(args.epochs):
        perm = data.train_idx[torch.randperm(len(data.train_idx), device=dev)]
        run = {}
        te = time.time()
        for i in range(steps_per_epoch):
            b = data.batch(perm[i * args.bs:(i + 1) * args.bs])
            with torch.autocast("cuda", torch.bfloat16, enabled=dev == "cuda"):
                loss, parts = losses(net, b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            for k, v in parts.items():
                run[k] = run.get(k, 0.0) + float(v.detach())
        ev = evaluate(net, data)
        rec = {"epoch": ep + 1, "step": step, "s": round(time.time() - te, 1),
               "loss": {k: round(v / steps_per_epoch, 3) for k, v in run.items()}, "held_out": {k: round(v, 3) for k, v in ev.items()}}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(f"epoch {ep + 1}/{args.epochs} ({rec['s']} s): " + " ".join(f"{k} {v:.2f}" for k, v in ev.items()), flush=True)
        score = ev["type"] + ev["units_f1"] + ev["loc_within2"] + ev["tmpl"]
        cfg = {"n_tmpl": nt, "n_upg": nu, "d": args.d, "layers": args.layers, "history": net.history, "cont": net.cont,
           "pointer": net.pointer, "angle_bins": net.angle_bins, "v2": net.v2, "loc_margin": net.loc_margin,
           "hist": "kept" if HIST_KEPT else "all", "btn": net.btn, "view_mask": net.view_mask, "angle_loc": net.angle_loc,
           "noop": "engine"}
        torch.save({"cfg": cfg, "state": net.state_dict(), "epoch": ep + 1, "held_out": ev}, os.path.join(args.out, "last.pt"))
        if score > best:
            best = score
            torch.save({"cfg": cfg, "state": net.state_dict(), "epoch": ep + 1, "held_out": ev}, os.path.join(args.out, "best.pt"))
    print(f"done in {time.time() - t0:.0f} s; best held-out score {best:.3f}", flush=True)


# ---------------------------------------------------------------- play

def to_grid(v, margin: float = LOC_MARGIN):
    """A map fraction (0..1, a little beyond at the edges) as a fraction of the click grid."""
    return (v + margin) / (1 + 2 * margin)


def playable_cells(margin: float = LOC_MARGIN) -> np.ndarray:
    """(LOC_GRID*LOC_GRID,) bool: the click cells that touch the map. Order points are fractions of the map's own extent
    (engine mapPoint: 0 = extent.lo, 1 = extent.hi), the real UI cannot click outside it, so a cell lying wholly in the
    margin (past 0 or 1) is not clickable. A cell straddling the edge stays (the point is clamped into the map)."""
    e = (np.arange(LOC_GRID + 1) / LOC_GRID) * (1 + 2 * margin) - margin       # cell edges as map fractions
    axis = (e[1:] > 0.0) & (e[:-1] < 1.0)
    return (axis[:, None] & axis[None, :]).reshape(-1)


def clamp_points(v) -> np.ndarray:
    """Labels with the point inside the playable extent (0..1); the "no point" mark (-1) stays."""
    v = np.asarray(v, np.float32)
    return np.where(v > -0.5, np.clip(v, 0.0, 1.0), v).astype(np.float32)


def has_point(x):
    """Labels mark "no point" with x = -1; a real click can be slightly negative (past the edge)."""
    return x > -0.5


def click(x: float, y: float, margin: float = LOC_MARGIN) -> tuple[int, int]:
    """A point (0..1) as the model clicks it: the cell and the place in it (sub-cell)."""
    gx, gy = to_grid(x, margin), to_grid(y, margin)
    fx, fy = min(max(gx, 0.0), 1.0 - 1e-6) * LOC_GRID, min(max(gy, 0.0), 1.0 - 1e-6) * LOC_GRID
    cx, cy = int(fx), int(fy)
    return cy * LOC_GRID + cx, int((fy - cy) * LOC_SUB) * LOC_SUB + int((fx - cx) * LOC_SUB)


def click_offset(x: float, y: float, margin: float = LOC_MARGIN) -> tuple[float, float]:
    """Where the point lies inside its sub-cell (+-1/2 of it): what the offset head learns."""
    cell, sub = click(x, y, margin)
    gx, gy = to_grid(x, margin) * LOC_GRID, to_grid(y, margin) * LOC_GRID
    ox = (gx - cell % LOC_GRID) * LOC_SUB - sub % LOC_SUB - 0.5
    oy = (gy - cell // LOC_GRID) * LOC_SUB - sub // LOC_SUB - 0.5
    return min(max(ox, -0.5), 0.5), min(max(oy, -0.5), 0.5)


def make_order(typ: int, units: list, tmpl: int, target: int, cell: int, angle_k: int, delay: int, power: int = -1,
               sub: int = -1, margin: float = LOC_MARGIN, off: tuple = (0.0, 0.0), angle_off: float = 0.0):
    """The bridge order for the model's choices: type, unit rows, template, target row, map cell (LOC_GRID x LOC_GRID,
    the point is its centre), rotation bin. The bot, practice and gate 2 all build orders here, so the gate tests the
    exact encoding the bot plays with."""
    from bot.bridge import Order
    order = Order(S.ORDERS[typ], list(units)[:S.MAX_UNITS], tmpl=tmpl, delay_frames=max(2, int(delay)))
    if typ in POWERS | SCIENCE | WEAPON_SLOT or (typ in GUARD and power >= 0):
        # (v7) a guard's power is its GuardMode (WarRoomActions.cpp MSG_DO_GUARD_*); -1, as every model before guard_arg sent: normal
        order.power = int(power)
    if angle_k >= 0:
        order.angle = bin_angle(angle_k, angle_off)
    if target >= 0 and typ in ENTITY_TARGET:
        order.target_kind, order.target_row = "entity", int(target)
    if cell >= 0 and typ in POINT:
        order.target_kind = "point" if typ not in TEMPLATE else order.target_kind
        sx = ((sub % LOC_SUB) + 0.5 + off[0]) / LOC_SUB if sub >= 0 else 0.5
        sy = ((sub // LOC_SUB) + 0.5 + off[1]) / LOC_SUB if sub >= 0 else 0.5
        ux, uy = ((cell % LOC_GRID) + sx) / LOC_GRID, ((cell // LOC_GRID) + sy) / LOC_GRID
        order.x = min(max(ux * (1 + 2 * margin) - margin, 0.0), 1.0)      # (4 Nov) inside the map, as the UI's clicks are
        order.y = min(max(uy * (1 + 2 * margin) - margin, 0.0), 1.0)
    return order


LEGAL_SKIP = {x for x in os.environ.get("WR_LEGAL_SKIP", "").split(",") if x}     # (joint, bisecting) order types whose engine mask is ignored

PLAN_FPS = 60
PLAN_STUCK_S = {1: 90.0, 2: 81.0}   # pros' p99 run of the next entry blocked (DESIGN_NOTES 2 Nov 03:20 sec. 1.1): a unit or
                                    # building not buildable 89.8 s (958 games), an upgrade not started 80.7 s (3,249 spells).
                                    # MEASUREMENT ONLY (count["stuck_over_p99"]): nothing acts on it (user, 3 Nov: no hard-coded rules)


# Plan pointer rule at play and in the learner's replay (prefix-trained models: pass_18 line). Defaults = arm US of
# docs/REGRESSION_3NOV.md; the A/B arms switch them by environment (PlanState.__init__ lists the modes).
PLAN_REOPEN = os.environ.get("WARROOM_PLAN_REOPEN", "1") == "1"
PLAN_SYNC = os.environ.get("WARROOM_PLAN_SYNC", "all")


class PlanState:
    """(3 Nov, pre-RL fix of the plan-pointer-stuck bug: DESIGN_NOTES 2 Nov 03:20, sec. 1.2 and fix F2) Which of the plan's
    entries are done, for play and for the learner's replay of a game (both run Policy.act, so both see the same z_done).
    - Marking as training marks (imitate.py _file_parts, z_k): an order that makes a unit, building or upgrade marks the
      first open entry of that thing; one the game refuses is unmarked (refused()).
    - Cancels (3 Nov parity fix, item 2): with reopen=False (every model trained with plan rule "prefix", pass_18 included)
      a cancel changes nothing, exactly as training's z_k, which counts made orders and never goes back. F2-C (reopen the
      most recently marked entry of that thing on our own cancel) only with reopen=True: on the pros' own kept orders it
      differed from z_k on 46.6% of rows (160 files, docs/PARITY_3NOV.md B2), up to 86 entries, because a pro's plan
      lists the cancelled order AND its re-make, and the re-make re-marked the reopened early entry (the later one
      stayed open: a stuck pointer the model never saw).
    - Upgrades: marked by the order like units, and by the game state as `sync` says (see __init__; default "all").
    - The blocked run is measured only (longest_stuck_s, stuck_over_p99); nothing acts on it (user, 3 Nov: no hard-coded rules).
    - The model sees a PREFIX, z_done = the entries before the first open one: pass_18-line models were trained only on
      prefixes (z_done = arange < z_k), so the old non-prefix marks were input they never saw.
    Selling or losing a thing reopens nothing (design note F2; pros sell on purpose). Not state-derived like bc6's PlanTracker:
    on 120 pro games a state count agreed with training's z_k at only 46% of rows (units made and lost, or loaded into a
    Humvee, between two decisions are never seen), so state marks would be out of distribution for these models."""

    def __init__(self, bo, reopen: bool | None = None, sync: str | None = None):
        """Defaults: PLAN_REOPEN / PLAN_SYNC (env WARROOM_PLAN_REOPEN, WARROOM_PLAN_SYNC) = arm US of docs/REGRESSION_3NOV.md,
        the only rule measured in games: F2-C reopen + the 31 Oct upgrade re-sync, 9/0/7 vs 1/8/7 W/L/T on 16 matched seeds
        (p = 0.0078). Its cost: z_done differs from training's z_k on 7.3% of pro rows (DESIGN_NOTES 3 Nov ~17:30).
        sync modes (what the game state does to upgrade entries at every screen):
          "all"    (31 Oct, arm US) every upgrade entry's mark = the game shows it researching or done; both ways.
          "player" (3 Nov) open entries of PLAYER upgrades the game shows researching or done are marked; marks stay. The UI
                   has no button for an owned player upgrade, so a duplicate entry could never be marked by an order and
                   froze the pointer. Object upgrades (drones, control rods, radar: one per object) close only by their own
                   purchase, as in z_k. 0.23% of pro rows differ from z_k (160 x_uvu files). NOT tested in games.
          "none"   (efe648c) orders only: z_k exactly on hindsight plans; froze on borrowed plans (arm NR 1/5/10)."""
        bo = np.asarray(bo, np.int64)
        self.kind, self.idx = bo[:, 0].copy(), bo[:, 1].copy()
        self.n = len(bo)
        self.reopen = PLAN_REOPEN if reopen is None else bool(reopen)
        self.sync_mode = PLAN_SYNC if sync is None else str(sync)
        if self.sync_mode not in ("all", "player", "none"):
            raise ValueError(f"PlanState sync {self.sync_mode!r}: all | player | none")
        self.marked = np.zeros(self.n, bool)
        self.over_seen = set()                       # entries whose blocked run has already exceeded PLAN_STUCK_S (counted once)
        self.up = np.nonzero(self.kind == 2)[0]
        self.stack = {}                              # (kind, t) -> marked entries, newest last (for F2-C)
        self.last = None                             # the entry the last order marked (for refused)
        self.last_cancel = None                      # the entry the last cancel reopened (a refused cancel re-marks it)
        self.g = None                                # (entry, frame blocked since)
        self.count = {"longest_stuck_s": 0.0, "stuck_over_p99": 0, "reopened": 0, "closed_by_state": 0}

    def sync(self, upgrades):
        """Upgrade entries from the game state, as self.sync_mode says (see __init__)."""
        if self.sync_mode == "none" or upgrades is None or not len(self.up):
            return
        st = np.asarray(upgrades)
        if not len(st):
            return
        if self.sync_mode == "all":                  # the 31 Oct line efe648c removed, unchanged
            new = st[np.clip(self.idx[self.up], 0, len(st) - 1)] > 0
            self.count["closed_by_state"] += int((new & ~self.marked[self.up]).sum())
            self.marked[self.up] = new
            return
        pl = _upgrade_is_player()
        for e in self.up:
            u = int(self.idx[e])
            if not self.marked[e] and 0 <= u < len(st) and u < len(pl) and pl[u] and st[u] >= 1:
                self.marked[e] = True
                self.count["closed_by_state"] += 1

    def first_open(self) -> int:
        left = (self.kind > 0) & ~self.marked
        # plan over: the real entries only (training's z_k never runs past the plan's own entries)
        return int(np.argmax(left)) if left.any() else int((self.kind > 0).sum())

    def done(self) -> np.ndarray:
        return np.arange(self.n) < self.first_open()

    def order(self, typ: int, tmpl: int):
        self.last = self.last_cancel = None
        if tmpl < 0:
            return
        if typ in (OT["construct"], OT["queue_unit"], OT["queue_upgrade"]):
            k = 2 if typ == OT["queue_upgrade"] else 1
            free = np.nonzero((self.kind == k) & (self.idx == tmpl) & ~self.marked)[0]
            if len(free):
                self.last = int(free[0])
                self.marked[self.last] = True
                self.stack.setdefault((k, int(tmpl)), []).append(self.last)
        elif self.reopen and typ in (OT["cancel_construct"], OT["cancel_unit"], OT["cancel_upgrade"]):
            st = self.stack.get((2 if typ == OT["cancel_upgrade"] else 1, int(tmpl)))
            if st:
                self.last_cancel = st.pop()
                self.marked[self.last_cancel] = False
                self.count["reopened"] += 1

    def refused(self):
        if self.last is not None:
            self.marked[self.last] = False
            st = self.stack.get((int(self.kind[self.last]), int(self.idx[self.last])))
            if st and st[-1] == self.last:
                st.pop()
        if self.last_cancel is not None:
            e = self.last_cancel
            self.marked[e] = True
            self.stack.setdefault((int(self.kind[e]), int(self.idx[e])), []).append(e)
            self.count["reopened"] -= 1
        self.last = self.last_cancel = None

    def screen(self, frame: int, upgrades, buildable) -> np.ndarray:
        # (3 Nov) no re-sync of upgrades from the screen: training's z_k counts every order that made something and never reads
        # the state, so the screen-synced marks differed from it on every upgrade row (in-progress upgrade unmarked: state<train;
        # a repeated click of an owned upgrade marked ahead: state>train). (3 Nov, later) put back as the default after the
        # pass_18 demo regression (docs/REGRESSION_3NOV.md): see __init__ for the modes.
        self.sync(upgrades)
        k = self.first_open()
        if k < self.n and self.kind[k] > 0:
            bl = np.asarray(buildable if buildable is not None else [], np.int64)
            if self.kind[k] == 2 or not (bl == self.idx[k]).any():
                if self.g is None or self.g[0] != k:
                    self.g = (k, int(frame))
                run = (int(frame) - self.g[1]) / PLAN_FPS
                self.count["longest_stuck_s"] = max(self.count["longest_stuck_s"], run)
                if run > PLAN_STUCK_S[int(self.kind[k])] and k not in self.over_seen:
                    self.over_seen.add(k)
                    self.count["stuck_over_p99"] += 1
            else:
                self.g = None
        return self.done()


class Policy:
    """The trained net as a player behind the bridge: sample each head in turn from the live observation."""
    SALE_LAG_FRAMES = 120        # a sale order shows in the next looks as a building that takes no orders; 2 s covers the delay
    # (4 Nov) the tail cut's decided values (off, DESIGN_NOTES 4 Nov (C)) as class defaults: a Policy made without __init__
    # (the tests' bare policies, a learner's state pickled before the cut existed: online.snapshot) samples as before it
    min_p, top_p = 0.0, 1.0

    def _upgrade_makers(self, obs, b: dict, u: int) -> torch.Tensor:
        """The rows that can take upgrade u now: finished, and of a type with the game's button for it."""
        n = b["umask"].shape[1]
        t = obs.entities[:n, S.ENTITY.index("template")].astype(np.int64)
        ok = np.isin(t, self.upg_rules[u]["makers"]) & (obs.entities[:n, S.ENTITY.index("built")] >= 1)
        if self.btn:
            ok &= self._can_take(obs, n, t, u)
        return torch.as_tensor(ok, device=self.dev)[None]

    def _can_take(self, obs, n: int, t: np.ndarray, u: int) -> np.ndarray:
        """The game's per-building rules for upgrade u (WarRoomActions O_QUEUE_UPGRADE, ProductionUpdate::queueUpgrade), from the
        game's files and what the bot has seen: the building has a production queue with room left, nothing in it is this
        upgrade or one that conflicts with it, and (an object upgrade) the building has a module the upgrade triggers and
        the bot has not seen it take this upgrade or a conflicting one (self.up_has; the observation holds that only as
        'some building of the player has it')."""
        r = self.btn["upgrades"][u]
        ok = np.ones(n, bool)
        if not r["player"] and r.get("affects"):
            ok &= np.isin(t, r["affects"])
        if getattr(self, "_room", (None,))[0] is not obs:        # the same for every upgrade of this look
            self._room = (obs, np.array([self.btn["queue_max"].get(str(x), 0) for x in t]))
        room = self._room[1]
        used = obs.entities[:n, S.ENTITY.index("queue_n")].astype(np.int64)
        ok &= used < room
        same = [u] + list(r.get("conflicts", ()))
        q = obs.queue[obs.queue[:, 0] == 2]
        for k, row in zip(q[:, 1], q[:, 2]):
            if int(k) in same and 0 <= int(row) < n:
                ok[int(row)] = False
        if not r["player"]:
            for i in np.nonzero(ok)[0]:
                if any((int(obs.ids[i]), c) in self.up_has for c in same):
                    ok[i] = False
        return ok

    def _track_upgrades(self, obs, refused: bool) -> None:
        """Remember which buildings and units took which object upgrade: the one just ordered, if the game took the order (a
        cancel forgets it), and every entry of the production queue the bot sees."""
        pend, self.up_pending = self.up_pending, None
        if pend and not refused:
            cancel, tmpl, ids = pend
            for i in ids:
                (self.up_has.discard if cancel else self.up_has.add)((i, tmpl))
        for k, idx, row in obs.queue[obs.queue[:, 0] == 2][:, :3]:
            if 0 <= int(row) < len(obs.ids):
                self.up_has.add((int(obs.ids[int(row)]), int(idx)))

    def _rows_of(self, obs, b: dict, templates: list) -> torch.Tensor:
        """The rows whose template is one of these."""
        n = b["umask"].shape[1]
        t = obs.entities[:n, S.ENTITY.index("template")].astype(np.int64)
        return torch.as_tensor(np.isin(t, templates), device=self.dev)[None]

    def _queued(self, obs, kind: int, idx: int = -1) -> tuple:
        """What is in the production queue of this kind (1 unit, 2 upgrade), and which rows produce entry idx."""
        q = obs.queue[obs.queue[:, 0] == kind]
        return sorted({int(x) for x in q[:, 1]}), [int(r) for r in q[q[:, 1] == idx][:, 2]]

    def _placed(self, obs, tmpl: int, angle, o) -> bool:
        return bool(self.place(obs, tmpl, angle, [o.x], [o.y])[0])

    def _click_angle_off(self, a_off: float) -> float:
        return a_off

    def _legal_click(self, obs, out, net, tmpl: int, ang: int, a_off: float, ll: torch.Tensor):
        """A construct point the game's placement test passes (bot/place_rules.py, 31 Oct): the cell is drawn only among cells
        whose centre is legal for this template at this angle, and the drawn click (cell, sub-cell, offset) is tested itself,
        redrawn a few times, else the cell centre. Returns (cell, sub, off, masked logits) or None when nothing in the
        observation is legal (then the click is drawn as before)."""
        a_off = self._click_angle_off(a_off)
        angle = bin_angle(ang, a_off)
        c = np.arange(LOC_GRID * LOC_GRID)
        ux, uy = ((c % LOC_GRID) + 0.5) / LOC_GRID, ((c // LOC_GRID) + 0.5) / LOC_GRID
        m = net.loc_margin
        ok = np.asarray(self.place(obs, tmpl, angle, np.clip(ux * (1 + 2 * m) - m, 0.0, 1.0), np.clip(uy * (1 + 2 * m) - m, 0.0, 1.0)), bool)
        ok = ok & playable_cells(m)             # (4 Nov) the point is tested where it is sent: inside the map
        if not ok.any():
            return None
        ll = ll.masked_fill(~torch.as_tensor(ok, device=self.dev), -1e4)
        cell = self._sample(ll)
        for k in range(12):
            sub_l, so_at = net.sub_at(out["loc_feat"], torch.tensor([cell], device=self.dev))
            sub = self._sample(sub_l[0].float())
            off = tuple(float(v) for v in so_at[0, :, sub]) if getattr(net, "offset", False) else (0.0, 0.0)
            o = make_order(OT["construct"], [], tmpl, -1, cell, ang, 0, sub=sub, margin=m, off=off, angle_off=a_off)
            if self._placed(obs, tmpl, angle, o):
                return cell, sub, off, ll
            if k % 4 == 3:
                cell = self._sample(ll)
        return cell, (LOC_SUB // 2) * LOC_SUB + LOC_SUB // 2, (0.0, 0.0), ll

    def _angle_point(self, x: float, y: float) -> tuple:
        """(4 Nov, angle_loc) The click a rotation is read at. It comes from the net's sub-cell offset, so online.Scored keeps
        it in the trace (as _click_angle_off): a replay with other weights reads the rotation where it was played."""
        return x, y

    def _angle_bins_legal(self, obs, net, tmpl: int):
        """(4 Nov, angle_loc) Which rotation bins (at the bin centre) the game's placement test passes at each cell centre:
        (bins, cells) bool, or None without the placement rules or when no bin passes anywhere in view. Depends on the
        observation only (no net output), so a replay masks exactly as the game did."""
        if self.place is None or tmpl < 0:
            return None
        c = np.arange(LOC_GRID * LOC_GRID)
        mg = net.loc_margin
        ux = np.clip(((c % LOC_GRID) + 0.5) / LOC_GRID * (1 + 2 * mg) - mg, 0.0, 1.0)     # (4 Nov) where the point is sent: inside the map
        uy = np.clip(((c // LOC_GRID) + 0.5) / LOC_GRID * (1 + 2 * mg) - mg, 0.0, 1.0)
        on_map = playable_cells(mg)
        per_bin = np.stack([np.asarray(self.place(obs, tmpl, bin_angle(k), ux, uy), bool) & on_map for k in range(net.angle_bins)])
        return per_bin if per_bin.any() else None

    def _cells_by_rotation_mass(self, out, enc, net, per_bin: np.ndarray, ll: torch.Tensor) -> torch.Tensor:
        """(4 Nov, angle_loc) The cell logits of the joint p(cell) p(rotation | cell) restricted to the (cell, bin) pairs that
        pass the placement test at the cell centre: ll + T log sum_k p_T(k | cell centre) [k passes there], -1e4 where no bin
        passes (T the policy's temperature, as _sample applies it). A cell drawn from these, then a bin among those passing
        there, is a draw of that restricted joint. The cell drawn among all cells where any bin passes (9a811a4) over-drew
        cells where only unlikely bins pass: at the 60 live after-arm games' own states (scratchpad angdiag, 4 Nov) it gave an
        expected -45 share of 0.48 for Strategy Center L where the restricted joint gives 0.67 (pros 0.59), Barracks L 0.45 v
        0.52 (pros 0.60), all buildings L 0.58 v 0.62 (0.64), R 0.44 v 0.49 (0.49)."""
        ents, m, xy, valid = enc
        legal = torch.as_tensor(per_bin, device=self.dev)
        some = legal.any(0)
        cells = torch.nonzero(some).squeeze(1)
        mg = net.loc_margin
        pts = torch.stack([(((cells % LOC_GRID).double() + 0.5) / LOC_GRID * (1 + 2 * mg) - mg).clamp(0.0, 1.0),
                           (((cells // LOC_GRID).double() + 0.5) / LOC_GRID * (1 + 2 * mg) - mg).clamp(0.0, 1.0)], 1).float()
        with torch.autocast("cuda", torch.bfloat16, enabled=self.dev == "cuda"):
            al, _ = net.angle_at_points(out["ctx_angle"], m, ents, xy, valid, pts)
        lp = torch.log_softmax(al.float() / self.temp, -1).masked_fill(~legal[:, cells].T, float("-inf"))
        mass = torch.logsumexp(lp, -1)                        # finite: every one of these cells has a bin that passes
        return ll.masked_fill(~some, -1e4) + torch.zeros_like(ll).index_add(0, cells, self.temp * mass)

    def _click_then_angle(self, obs, out, enc, net, tmpl: int):
        """(4 Nov, angle_loc) A construct's click, then its rotation read at the click: p(click) p(rotation | click), the
        AlphaStar order (each head reads the embedding of the earlier choices; Vinyals et al. 2019), restricted to what the
        placement test passes. The cell is drawn from the joint restricted to the (cell, bin) pairs passing at the cell centre
        (_cells_by_rotation_mass: p(cell) times the mass of the rotations passing there); the click (cell, sub-cell, offset)
        is drawn, then the rotation at it among the bins that pass at that cell; the exact click and rotation are tested and
        redrawn a few times (the cell every 4th), else the cell centre at a bin drawn among those that pass there (what was
        tested). Without the test (no placement rules, nothing legal in view) one click and one rotation, as drawn.
        Returns (cell, sub, off, angle bin, angle offset in bins)."""
        ents, m, xy, valid = enc
        mg = net.loc_margin
        ll = out["loc"][0].float()
        per_bin = self._angle_bins_legal(obs, net, tmpl)
        if per_bin is not None:
            ll = self._cells_by_rotation_mass(out, enc, net, per_bin, ll)

        def rotation(cell: int, sub: int, off: tuple):
            o = make_order(OT["construct"], [], tmpl, -1, cell, -1, 0, sub=sub, margin=mg, off=off)
            px, py = self._angle_point(o.x, o.y)
            with torch.autocast("cuda", torch.bfloat16, enabled=self.dev == "cuda"):
                al, ao = net.angle_at(out["ctx_angle"], m, ents, xy, valid,
                                      torch.tensor([[px, py]], device=self.dev, dtype=torch.float32))
            al = al[0].float()
            if per_bin is not None:
                al = al.masked_fill(~torch.as_tensor(per_bin[:, cell], device=self.dev), -1e4)
            ang = self._sample(al)
            if self.explain:
                pa = torch.softmax(al / self.temp, -1)
                self.last["angle_p"] = [round(float(v), 3) for v in pa]
            return ang, (float(ao[0, ang]) if ao is not None else 0.0)

        cell = self._sample(ll)
        for k in range(12 if per_bin is not None else 1):
            sub_l, so_at = net.sub_at(out["loc_feat"], torch.tensor([cell], device=self.dev))
            sub = self._sample(sub_l[0].float())
            off = tuple(float(v) for v in so_at[0, :, sub]) if so_at is not None else (0.0, 0.0)
            ang, a_off = rotation(cell, sub, off)
            if per_bin is None:
                return cell, sub, off, ang, a_off
            a_off = self._click_angle_off(a_off)
            o = make_order(OT["construct"], [], tmpl, -1, cell, ang, 0, sub=sub, margin=mg, off=off, angle_off=a_off)
            if self._placed(obs, tmpl, bin_angle(ang, a_off), o):
                return cell, sub, off, ang, a_off
            if k % 4 == 3:
                cell = self._sample(ll)
        # the cell centre exactly (sub-cell LOC_SUB/2 at offset -1/2) at a bin centre: the place and rotation the mask tested
        sub, off = (LOC_SUB // 2) * LOC_SUB + LOC_SUB // 2, (-0.5, -0.5)
        ang, _ = rotation(cell, sub, off)
        return cell, sub, off, ang, 0.0

    def _queue_rows(self, obs, b: dict, tmpl: int) -> torch.Tensor:
        """The rows that can take a queue_unit click for this template now (WarRoomActions O_QUEUE_UNIT: canMakeUnit, which
        ends in ProductionUpdate::canQueueCreateUnit, CANMAKE_QUEUE_FULL when m_productionCount >= MaxQueueEntries): finished
        producers of the template with room left in their queue, and not inside anything."""
        n = b["umask"].shape[1]
        t = obs.entities[:n, S.ENTITY.index("template")].astype(np.int64)
        qmax = np.array([self.btn["queue_max"].get(str(x), 9) for x in t])
        ok = np.isin(t, self.btn["makers"].get(str(tmpl), []))
        ok &= obs.entities[:n, S.ENTITY.index("built")] >= 1
        ok &= obs.entities[:n, S.ENTITY.index("queue_n")] < qmax
        ok &= obs.entities[:n, S.ENTITY.index("inside")] == 0
        return torch.as_tensor(ok, device=self.dev)[None]

    def _unfinished_own(self, b: dict) -> torch.Tensor:
        """Own structures still going up (WarRoomActions O_CANCEL_CONSTRUCT: own, KINDOF_STRUCTURE, under construction)."""
        e = lambda k: b["ent"][0, :, E(k)].float()
        # (a sold building's construction percent falls from 99.9 but it is not under construction: the order is refused; it takes no orders)
        return (e("relation") == 0) & (e("structure") > 0.5) & (e("built") < 1) & b["valid"][0].bool() & b["umask"][0].bool()

    def _power_has_source(self, obs, b: dict, n_arg: int) -> torch.Tensor:
        """Which arg-head classes are a power the player has an object for (WarRoomActions O_POWER*: readyPowerSource, a finished
        object of a template owning the power's module; for a power with a choice, one with that button). The observation's
        `powers` readiness says the same when it is read at the time of the order; a power whose source list is empty (no module
        found in the game's files) is left as it was."""
        ok = torch.ones(n_arg, dtype=torch.bool, device=self.dev)
        for k, src in self.btn.get("power_sources", {}).items():
            if src and ARG_POWER + int(k) < n_arg:
                ok[ARG_POWER + int(k)] = bool((b["valid"][0].bool() & (b["ent"][0, :, E("relation")] == 0)
                                              & self._power_rows(obs, b, src, inside=False)[0]).any())
        return ok

    def _power_rows(self, obs, b: dict, sources: list, inside: bool = True) -> torch.Tensor:
        """Rows that can fire a power (WarRoomActions O_POWER: u->getSpecialPowerModule(sp) && !u->getContainedBy()): a finished
        object of a template that owns the power's module (bot/upgrade_rules.py power_sources), not inside anything."""
        n = b["umask"].shape[1]
        t = obs.entities[:n, S.ENTITY.index("template")].astype(np.int64)
        ok = np.isin(t, sources) & (obs.entities[:n, S.ENTITY.index("built")] >= 1)
        if inside:
            ok &= obs.entities[:n, S.ENTITY.index("inside")] == 0
        return torch.as_tensor(ok, device=self.dev)[None]

    def _able_rows(self, obs, b: dict) -> dict:
        """For each (mobileOnly, armedOk) of UNITS_OF, the rows the dispatcher takes.  Can it attack (Object::isAbleToAttack)
        is read as the data filter reads it: a weapon (antimask) or units inside firing out (contained)."""
        n = b["umask"].shape[1]
        e = lambda k: obs.entities[:n, S.ENTITY.index(k)]
        free = e("inside") == 0
        mobile = e("structure") == 0
        armed = (e("antimask") > 0) | (e("contained") > 0)
        rows = {(False, False): free, (False, True): free, (True, False): free & mobile, (True, True): free & (mobile | armed)}
        return {k: torch.as_tensor(v, device=self.dev)[None] for k, v in rows.items()}

    def _narrow(self, b: dict, rows: torch.Tensor) -> None:
        """Keep only these rows for the order, unless that leaves none."""
        if (b["umask"] & rows).any():
            b["umask"] = b["umask"] & rows

    def _lock_powers(self, obs, b: dict) -> None:
        """Mark powers still waiting for their upgrade as not owned, for the type mask and the arg mask alike.  With the legal
        menu (31 Oct) also a power that is recharging: the game refuses the order unless the source is fully ready
        (ActionManager::canDoSpecialPower*, getPercentReady() < 1.0f: false), and the observation's readiness is the most
        ready source's, 1.0 exactly when SpecialPowerModule::isReady.  Read after the net has seen the observation, so it
        changes no input."""
        b["powers"] = b["powers"].clone()      # (the batch shares memory with obs.powers: the observation is not ours to change)
        for p, u in self.power_needs:
            if obs.upgrades[u] != 2:
                b["powers"][0, p] = -1
        if self.legal_menu and self.btn:
            r = b["powers"][0]
            b["powers"][0] = torch.where((r >= 0) & (r < 1.0), torch.full_like(r, -1.0), r)

    POWER_KIND = {"power": "power", "power_at_object": "object", "power_at_location": "location"}

    def _kind_ok(self, typ: int, n_arg: int) -> torch.Tensor:
        """Which arg-head classes the order type can fire: the game tests a plain power order with ActionManager::canDoSpecialPower,
        a target object with ...AtObject and a point with ...AtLocation, and each passes only some powers (bot/upgrade_rules.py
        power_kinds, read from ActionManager.cpp); any other pairing is dropped unrefused.  A power not in the table is left open."""
        ok = torch.ones(n_arg, dtype=torch.bool, device=self.dev)
        kind = self.POWER_KIND[S.ORDERS[typ]]
        for k, kinds in self.btn.get("power_kinds", {}).items():
            if ARG_POWER + int(k) < n_arg:
                ok[ARG_POWER + int(k)] = kind in kinds
        return ok

    def _target_rows(self, obs, b: dict, power: int):
        """The rows a power_at_object order may name for this power, or None when nothing is known: the button's relations
        (power_targets) and, with the legal menu, the object test of the engine (ActionManager::canDoSpecialPowerAtObject, read by
        bot/target_rules.py into upgrade_rules.json target_ok: kinds of the target template x relationship x under construction)."""
        n = b["valid"].shape[1]
        rel = obs.entities[:n, S.ENTITY.index("relation")].astype(np.int64)
        ok = np.ones(n, bool)
        known = False
        rels = self.btn["power_targets"].get(str(power))
        if rels:
            ok &= np.isin(rel, rels)
            known = True
        entry = self.btn.get("target_ok", {}).get(str(power)) if self.legal_menu else None
        if entry:
            t = obs.entities[:n, S.ENTITY.index("template")].astype(np.int64)
            uc = (obs.entities[:n, S.ENTITY.index("built")] < 1).astype(np.int64)
            good = np.zeros(n, bool)
            for key, sel in (("A", rel <= 1), ("E", rel == 2), ("N", rel == 3)):
                for u in (0, 1):
                    spec = entry[key + str(u)]
                    m = sel & (uc == u)
                    good |= m & (np.isin(t, spec["allow"]) if "allow" in spec else ~np.isin(t, spec["deny"]))
            ok &= good
            known = True
        return torch.as_tensor(ok, device=self.dev) if known else None

    def _powers_with_target(self, obs, b: dict, n_arg: int) -> torch.Tensor:
        """Which arg-head classes have at least one legal target row now (power_at_object only)."""
        ok = torch.ones(n_arg, dtype=torch.bool, device=self.dev)
        for k in set(self.btn.get("power_targets", {})) | set(self.btn.get("target_ok", {})):
            if ARG_POWER + int(k) < n_arg:
                rows = self._target_rows(obs, b, int(k))
                if rows is not None:
                    ok[ARG_POWER + int(k)] = bool((rows & b["valid"][0].bool()).any())
        return ok

    def _victory_rows(self, obs, b: dict, frame: int) -> np.ndarray:
        """The own structures the game's defeat rule still counts after every sale already ordered finishes (VictoryConditions
        .cpp hasSinglePlayerBeenDefeated with VICTORY_NOBUILDINGS, set in GameLogic.cpp: no MP_COUNT_FOR_VICTORY structure that
        is not dead or destroyed; Team.cpp hasAnyBuildings: an unfinished one counts).  A structure that no longer takes
        orders is one being sold (a sold building is unselectable, WarRoomObs.cpp orderable; its construction percent starts at
        99.9 and falls, so it looks unfinished), and a sale ordered less than 2 s ago may not show yet.  Returns a bool per row."""
        n = b["umask"].shape[1]
        e = lambda k: obs.entities[:n, S.ENTITY.index(k)]
        vic = np.isin(e("template").astype(np.int64), self.btn["victory_buildings"]) & (e("relation") == 0) & (e("structure") > 0.5)
        orderable = b["umask"][0].cpu().numpy().astype(bool)
        pending = ~orderable           # (a building going up takes orders; a sold one does not, whatever its construction percent shows)
        for i, f in list(self.selling.items()):
            if frame - f < self.SALE_LAG_FRAMES:
                pending |= np.asarray(obs.ids[:n]) == i
        return vic & ~pending

    def _upgrades_allowed(self, obs, b: dict) -> torch.Tensor:
        """What a player's upgrade buttons allow now: the money for it, not already bought or being researched (for a
        player-wide one), and something finished that can research it. The rules are read from the game's files."""
        money = float(obs.scalars[S.SCALAR.index("money")])
        ok = torch.zeros(self.net.n_upg, dtype=torch.bool, device=self.dev)
        for i, r in enumerate(self.upg_rules):
            if r["makers"] and r["cost"] <= money and not (r["player"] and obs.upgrades[i]):
                ok[i] = bool((b["umask"] & self._upgrade_makers(obs, b, i)).any())
        return ok

    def __init__(self, path: str, device: str | None = None, temperature: float = 0.8, seed: int = 0,
                 delay_temperature: float | None = None, explain: bool = False, min_p: float = 0.0, top_p: float = 1.0,
                 map_name: str | None = None, cash: float = 10000, plan: dict | None = None, player=None,
                 style_games: list | None = None, upgrade_mask: bool = True, power_lock: bool = True, button_rules: bool = True,
                 legal_menu: bool = True, won: int = 1, type_adjust: bool = False, units_decode: str = "asc",
                 move_bias: float = 0.0, type_bias: str | None = None, end_bias: str | None = None,
                 blank_hist: str | None = None):   # type_adjust OFF (4 Nov): full 1/w correction gave move 98->596 per 10 min (pros 145), 9/11 time-outs; fix belongs in the retrain     # (31 Oct) on unless a caller turns them off: a caller that forgets a flag plays moves the game drops
        """v3 models also take the map, the start money and a plan ({"bo", "cum"} from pick_plan; None = no plan,
        as the 10% of games it learned without one)."""
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(path, map_location=self.dev, weights_only=False)
        self.net = Net(**ck["cfg"]).to(self.dev).eval()
        self.net.load_state_dict(ck["state"])
        if self.net.btn and self.net.btn != len(buttons.STATES):
            raise ValueError(f"this model reads {self.net.btn} button states, bot/buttons.py has {len(buttons.STATES)}: "
                             "the state list changed after it was trained")
        self.temp = temperature
        self.delay_temp = temperature if delay_temperature is None else delay_temperature   # when to act next
        # 28 Oct: at 0.5 it still drew a 2.5% Sell of its Command Center and a 1.6% extra Dozer. min_p drops every
        # option under min_p x the favourite's chance before drawing (generic decoding, the same rule for every head)
        # (4 Nov, DESIGN_NOTES (C)) min_p and top_p are both OFF by default (min_p 0, top_p 1: the plain softmax draw). On the
        # held-out pro decisions at T 0.8 no threshold separates the picks a trace flagged from the pros' own: min-p 0.05 drops
        # 23% of the pros' loc labels, 45% of their delays; top-p 0.95 drops 4.8% of their types. A cut applies to every
        # _sample draw (never the units pointer), as min_p did. A subclass that replaces _sample (online.Scored,
        # gpu_learner.Recorder) scores the uncut softmax, so RL's ratio would not match the draw: refuse a cut there.
        self.min_p, self.top_p = float(min_p), float(top_p)
        if not (0.0 <= self.min_p <= 1.0 and 0.0 < self.top_p <= 1.0):
            raise ValueError(f"min_p {min_p} must be in [0, 1], top_p {top_p} in (0, 1]")
        if (self.min_p > 0 or self.top_p < 1) and type(self)._sample is not Policy._sample:
            raise ValueError(f"{type(self).__name__} replaces Policy._sample (it scores the full softmax): a min_p/top_p cut "
                             "would draw from another distribution than the one RL scores (DESIGN_NOTES 4 Nov (C))")
        # (4 Nov, fix 1) logit adjustment (Menon et al. 2021): training weighted each decision's loss by TYPE_W[type], so the type head
        # learned p_w(c) ~ w_c p(c). Play must draw from p(c) ~ p_w(c) / w_c: subtract log(w) from the type logits. The weights are the
        # model's own recorded cfg["type_w"] (None for a model trained without them: no adjustment). ONE place: Scored.replay_one runs
        # Policy._act, so the learner's replay draws from the same adjusted distribution.
        tw = ck["cfg"].get("type_w")
        self.type_w = tw if type_adjust else None       # recorded in the run output (watch code_version.txt, refusal_count rows)
        # (5 Nov, docs/V7_REGRESSION.md fixes A and B) units_decode: the pointer's row rule (UNIT_ORDERS; "asc" = before);
        # move_bias: subtracted from the move type logit before the draw (0 = before, the logits untouched). A move-only bias,
        # not Menon's whole-prior adjustment, which lifts the rare tail (waypoint +3.3 nats at tau 0.5)
        if units_decode not in UNIT_ORDERS:
            raise ValueError(f"units_decode {units_decode!r}: one of {UNIT_ORDERS}")
        self.units_decode, self.move_bias = units_decode, float(move_bias)
        # (it10) play blanks the same history inputs training blanked (--hist-drop 1.0 --hist-drop-fields F): None = off, else F
        if blank_hist and blank_hist not in HIST_DROP_FIELD_CHOICES:
            raise ValueError(f"blank_hist {blank_hist!r}: one of {HIST_DROP_FIELD_CHOICES}")
        self.blank_hist = blank_hist or None
        # (5 Nov, round 2) play biases learned from the bot's own games against the pros' (tools/v7_regression/bias_vectors.py, a
        # file per vector): type_bias subtracted from the type logits (type_biased), end_bias[type] added to the units pointer's END
        # logit for the drawn type. None = off (the logits untouched). The *_src strings say which file played (refusal_count rows)
        self.type_bias_vec, self.type_bias_src = load_play_bias(type_bias, "type")
        self.end_bias_vec, self.end_bias_src = load_play_bias(end_bias, "end")
        self.gen = torch.Generator(device=self.dev).manual_seed(seed)
        self.prev, self.last_frame = T, None
        self.hist = History()
        # (12 Nov, memory-1011) a net with the record input keeps the game's record of what it has seen (bot/seen_mem.py); None = none. A net
        # that gets the layer mid-game (bot/rl_actor.Swapper's surgery) leaves this None: its flag stays 0, the layer shut, until the next game
        self.seen_rec = None
        if getattr(self.net, "seen", 0):
            from bot import seen_mem as SM
            self.seen_rec = SM.Record()
        self.won = int(won)          # (3 Nov parity, item 4) the outcome it plays for: 1 (a hindsight test may pass the game's own)
        # (3 Nov parity, item 1) a model trained with hist "kept" saw History over the label set, LSTM steps over the label set:
        # an order the game refuses is taken back (History, prev, last frame, memory state), a step that sends nothing leaves
        # the memory state as it was, and the first-look wait is counted. Models with hist "all" (pass_18) keep the old books.
        self.books_kept = getattr(self.net, "hist", "all") == "kept"
        noop_rule_of(self.net)       # (3 Nov) the wait rule (noop_open): an unknown one fails at load, not at the first decision
        self.undo = None             # (History token, prev, last_frame, memory state before) of the last order sent
        self.explain = explain       # keep what every head weighed (bot/explain_game.py), not only the type
        self.state = None            # the memory core's state, carried through the game
        self.extra = {}
        # (v7) the start (set_spawn), z_rep v2's plan in its own frame and MadeCount (None for the other representations)
        self.z_rep, self.spawn_xy, self.zv_base, self.made, self.zv_g = "fixed", None, None, None, 0
        # Task T3: refusal feedback state
        self.last_illegal = None
        self.last_sent = None
        self.upg_rules = None        # the game's buttons for upgrades (bot/upgrade_rules.py), when asked for
        if upgrade_mask:
            with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "upgrade_rules.json"), encoding="utf-8") as f:
                self.upg_rules = json.load(f)["upgrades"][:self.net.n_upg]
        self.power_needs = []        # [power, upgrade]: the game ignores the power until the upgrade is done (bot/upgrade_rules.py)
        self.legal_menu = legal_menu  # queue_unit / guard_position only as the dispatcher takes them (needs button_rules)
        self.btn = None              # the game's other buttons: makers, rally points, what a power may target (bot/upgrade_rules.py)
        self.up_has = set()          # (object id, upgrade) the bot has seen queued or ordered: per building, which the observation lacks
        self.selling = {}   # row id -> frame of the sell order the game took (31 Oct): a sale finishes 6.0 s later (BuildAssistant.cpp update)
        self.sell_last = []  # the ids of the last sell order, forgotten again when the game refused it
        self.guards = {}     # how often a draw ended in a post-draw wait (nothing left to choose), by reason: each is a mask to add
        self.up_pending = None       # (cancel?, upgrade, object ids) of the last upgrade order, until the game's answer is seen
        if power_lock or button_rules or legal_menu:
            with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "upgrade_rules.json"), encoding="utf-8") as f:
                rules = json.load(f)
            self.power_needs = rules["power_needs"]
            if button_rules or legal_menu:
                self.btn = rules
        self.place = None            # where a building may stand, from the game's footprints (bot/place_rules.py), with button_rules
        if button_rules and os.path.isfile(os.path.join(os.path.dirname(os.path.abspath(__file__)), "place_rules.json")):
            from bot.place_rules import Legal
            self.place = Legal(map_name=map_name)
        if getattr(self.net, "v3", False):
            maps = ck["cfg"].get("maps") or []
            nt, nu = self.net.n_tmpl, self.net.n_upg
            one = lambda a, dt: torch.as_tensor(np.asarray(a), device=self.dev, dtype=dt)[None]
            nb = getattr(self.net, "n_bo", 20)
            rule = getattr(self.net, "plan_rule", "prefix")
            z_rep = self.z_rep = getattr(self.net, "z_rep", "fixed")
            check_plan_rule(rule, getattr(self.net, "plan_next", False), z_rep)
            if plan and z_rep == "v2" and not (plan.get("rule") == "net" and all(k in plan for k in V7_ROW_KEYS + ("spawn",))):
                plan = v7_plan_for(plan)       # (v7) the same game's plan with v2's entries and the start it was made from
            elif plan and rule == "net" and plan.get("rule", "prefix") != "net":
                plan = net_plan_for(plan)      # (3 Nov) the same game's plan under the rule the model learned with
            if z_rep != "fixed":
                # (v7) the whole net plan, as training's z_bo (Data: plan_z "net", N_BO entries); alphastar's encode_v3 takes its
                # first N_AS units and buildings itself (first_units). Cut to n_bo (= N_AS) here, upgrades among the first 20
                # entries would leave it fewer than 20 units and buildings
                nb = N_BO
            bo = np.zeros((nb, 2), np.int64)
            if plan:
                pb = np.asarray(plan["bo"])[:nb]
                bo[:len(pb)] = pb
            if map_name is not None and map_name not in maps:
                # (3 Nov parity, item 6) map id 0 is the unknown map, which training practically never showed: say so, never silently
                print(f"WARNING: map {map_name!r} is not one of this model's {len(maps)} maps: map id 0 (unknown), and pick_plan finds no plan by that name", flush=True)
            self.extra = {"map": one(maps.index(map_name) + 1 if map_name in maps else 0, torch.int64),
                          "cash": one(float(cash), torch.float32),
                          "z_bo": one(bo, torch.int64),
                          "z_cum": one(plan["cum"] if plan else np.zeros(nt + nu), torch.uint8),
                          "z_on": one(1.0 if plan else 0.0, torch.float32)}
            # who to play like (30 Oct): the player's index among the model's players, 0 = anyone
            pl = list(ck["cfg"].get("players") or [])
            pid = player_id(player)
            self.player_index = pl.index(pid) + 1 if pid in pl else 0
            if player is not None and not self.player_index:
                print(f"note: {player} has no vector in this model (fewer than 20 games, or an older model): plays as anyone")
            self.extra["pid"] = one(self.player_index, torch.int64)
            # (v8) play like the player of these games (extracted npz files of any player, seen in training or not)
            if getattr(self.net, "style", False) and style_games:
                from bot.style import logs_of
                tok, k = logs_of(list(style_games))
                self.extra.update({"style_tok_u": torch.as_tensor(tok, device=self.dev)[None], "style_k_u": torch.tensor([k], device=self.dev),
                                   "style_inv": torch.zeros(1, dtype=torch.long, device=self.dev)})
            # (30 Oct night) its place in the plan: each thing it orders made marks the plan's first open entry of that
            # thing; an order the game refuses is unmarked again (training: the plan's first k entries)
            # (3 Nov) done read from the game state, shown as a prefix (PlanState); replaces the 30 Oct marking on send
            self.plan_bo = bo
            self.plan_tr = PlanState(bo)     # rule: PLAN_REOPEN / PLAN_SYNC (default arm US, docs/REGRESSION_3NOV.md)
            self.plan_done = self.plan_tr.done()
            self.plan_marked = None
            self.extra["z_done"] = one(self.plan_done, torch.bool)
            # (v7) the start: spawn_of on the first observation with entities (_v7_screen), as training's file_spawn on a file's
            # first decision; a take-over sets the file's own (v7_restore). Until then has 0, training's no-start input
            if getattr(self.net, "spawn", False):
                self.extra["spawn"] = one(np.zeros(3, np.float32), torch.float32)
            if z_rep == "v2":
                # (v7) z_rep v2's per-entry plan, in the frame it was made in (zv_base, zv_plan_spawn, its map's symmetry
                # zv_g_map): set_spawn maps its places to the bot's start; its done flags are MadeCount's over the orders
                # the bot sent and the game took (training: made_counts over the file's), zv_now the decision's time (s)
                self.zv_base = ({k: np.asarray(plan[k]) for k in ZV_DT} if plan else
                                {k: v for k, v in zv_empty().items() if k in ZV_DT})
                self.zv_plan_spawn = np.asarray(plan["spawn"], np.float32).reshape(3) if plan else np.zeros(3, np.float32)
                self.zv_g_map = int(plan.get("g_map", -1)) if plan else -1
                self.made = MadeCount()
                for k, dt in ZV_DT.items():
                    self.extra[k] = one(self.zv_base[k], dt)
                self.extra["zv_done"] = one(np.zeros(N_BO, bool), torch.bool)
                self.extra["zv_now"] = one(0.0, torch.float32)
        self._warm()

    @torch.no_grad()
    def _warm(self):
        """One pass on a dummy observation, so the GPU's first-call setup (about a second) happens before the game."""
        z = lambda *sh, dt=torch.float32: torch.zeros(1, *sh, device=self.dev, dtype=dt)
        b = {"ent": z(4, S.ENTITY_FLOATS), "valid": z(4, dt=torch.bool) | True, "umask": z(4, dt=torch.bool),
             "planes": z(S.PLANES, MAP_GRID, MAP_GRID, dt=torch.uint8), "scalars": z(S.SCALARS), "omask": z(T, dt=torch.bool),
             "buildable": z(S.MAX_BUILDABLE, dt=torch.int64) - 1, "prev": torch.full((1,), T, device=self.dev),
             "gap": z(), "won": torch.ones(1, dtype=torch.int64, device=self.dev), "since": z(4) + 600,
             "ltype": torch.full((1, 4), T, device=self.dev), "counts": z(T),
             "powers": z(S.MAX_POWERS) - 1, "sciences": z(S.MAX_SCIENCES, dt=torch.uint8), **self.extra}
        if getattr(self.net, "v3", False):
            b.update({"etmpl": z(4, dt=torch.int64), "own_sci": z(S.MAX_SCIENCES, dt=torch.uint8),
                      "enemy_sci": z(S.MAX_SCIENCES, dt=torch.uint8), "upgrades": z(S.MAX_UPGRADES, dt=torch.uint8),
                      "enemy_powers": z(S.MAX_POWERS) - 1, "q_kind": z(S.MAX_QUEUE, dt=torch.int64),
                      "q_idx": z(S.MAX_QUEUE, dt=torch.int64), "q_prog": z(S.MAX_QUEUE),
                      "events": z(S.MAX_EVENTS, S.EVENT_FIELDS)})
        if getattr(self.net, "btn", 0):
            b["btn"] = z(self.net.n_tmpl + self.net.n_upg, dt=torch.uint8)
        if getattr(self.net, "seen", 0):
            b["seen"] = z(self.net.seen)
        with torch.autocast("cuda", torch.bfloat16, enabled=self.dev == "cuda"):
            c, ents, m, xy = self.net.encode(b)
            if getattr(self.net, "memory", False):
                c, _ = self.net.remember(c, 1, 1, None)
            wo = self.net.heads(c, ents, m, xy, b["valid"], torch.zeros(1, dtype=torch.int64, device=self.dev),
                                torch.full((1,), -1, device=self.dev), z(4))
            if getattr(self.net, "angle_loc", False):
                self.net.angle_at(wo["ctx_angle"], m, ents, xy, b["valid"], torch.full((1, 2), 0.5, device=self.dev))

    def set_spawn(self, sp) -> None:
        """(v7) The bot's start (x, y, has): the spawn input, and z_rep v2's plan places mapped from the start the plan was made
        at to this one (d4_pick with the map's measured symmetry: the rule PlanFeeder maps a borrowed plan with; the game's own
        plan maps by identity). New tensors, never written in place (the learner's replay keeps the graph of earlier steps)."""
        sp = np.asarray(sp, np.float32).reshape(3)
        self.spawn_xy = sp
        if "spawn" in self.extra:
            self.extra["spawn"] = torch.as_tensor(sp, device=self.dev)[None]
        if self.zv_base is not None:
            ps = self.zv_plan_spawn
            self.zv_g = d4_pick(ps, sp, self.zv_g_map) if sp[2] > 0 and ps[2] > 0 else 0
            xy = d4_plan(self.zv_base["zv_xy"], np.asarray(self.zv_base["zv_has"], bool)[:, 1], self.zv_g)
            self.extra["zv_xy"] = torch.as_tensor(xy, device=self.dev, dtype=torch.float32)[None]

    def _v7_screen(self, obs, frame: int) -> None:
        """(v7) Before each decision: the start from the first observation with entities (training: the file's first
        decision, file_spawn); z_rep v2's done flags from MadeCount (done_from_counts, training's plan_done over the same
        counts) and the decision's time in seconds (zv_now, training's frame / 60)."""
        if self.spawn_xy is None and ("spawn" in self.extra or self.zv_base is not None) and len(obs.entities):
            self.set_spawn(spawn_of(obs.entities))
        if self.made is not None:
            zb = self.zv_base
            done = done_from_counts(zb["zv_op"], zb["zv_idx"], zb["zv_rank"], self.made.count)
            self.extra["zv_done"] = torch.as_tensor(done, device=self.dev)[None]
            self.extra["zv_now"] = torch.tensor([float(frame) / 60.0], device=self.dev, dtype=torch.float32)

    def _v7_order(self, typ: int, tmpl: int, target: int, obs, sent: bool) -> None:
        """(v7, z_rep v2) An order sent: MadeCount counts what it makes or cancels, named as training's undo_of names it (a
        cancel_construct: its target's template; none without a target). Nothing sent (a guard made it a wait): no count."""
        if self.made is None or not sent:
            return
        th = tmpl
        if typ == OT["cancel_construct"]:
            th = int(np.rint(obs.entities[target, E("template")])) if 0 <= target < len(obs.entities) else -1
        self.made.order(typ, th)

    def v7_restore(self, d, F0: int) -> dict:
        """(v7, take-over) The game so far from the seat's file d, for a bot handed the seat at frame F0: its start (file_spawn,
        training's spawn of every decision of that file; the observation at F0 shows the base grown since) and MadeCount over
        its orders before F0 (file_made_count: plan_v7's counts at its first decision at or after F0)."""
        out = {}
        if "spawn" in self.extra or self.zv_base is not None:
            self.set_spawn(file_spawn(d))
            out["spawn"] = [round(float(v), 4) for v in self.spawn_xy]
            out["d4"] = int(self.zv_g)
        if self.made is not None:
            self.made = file_made_count(d, F0)
            out["made"] = int(sum(v for v in self.made.n.values() if v > 0))
        return out

    def _sample(self, logits: torch.Tensor, temp: float | None = None) -> int:
        t = temp or self.temp
        lg = tail_cut(logits, t, self.min_p, self.top_p)     # off (the default): the logits unchanged
        return int(torch.multinomial(torch.softmax(lg.float() / t, -1), 1, generator=self.gen))

    def act(self, obs):
        # a coordinate rounded to 1e-5 of the map, ~0.03 units: the same checkpoint on another machine's torch and CPU differs
        # in the 9th decimal (bot/parity_check.py), and the game's physics turns that into a different game
        if self.books_kept:
            self._books_refused(obs)
            state0 = self._state0 = self.state
            self._committed = False
        orders = self._act(obs)
        if self.books_kept and not self._committed:
            self.state = state0          # nothing was sent: training's memory never took this step (Streams walk kept rows)
        for o in orders:
            o.x, o.y, o.angle = round(o.x, 5), round(o.y, 5), round(o.angle, 5)
        return orders

    def _books_refused(self, obs):
        """(3 Nov parity, item 1; models with hist "kept") the last order sent was refused (the header's illegal counter went
        up, as _act reads it for the plan): it is not one of the player's orders, as training's label set drops refused rows.
        Take it back from History, prev, the last order's frame and the memory state."""
        h = obs.header if hasattr(obs, "header") and isinstance(obs.header, dict) else {}
        cur = int(h.get("illegal", 0))
        if self.undo is not None and self.last_illegal is not None and cur > self.last_illegal:
            tok, self.prev, self.last_frame, self.state = self.undo
            self.hist.undo(tok)
            self.guards["books_refused"] = self.guards.get("books_refused", 0) + 1
        self.undo = None

    # 31 Oct ("illegal moves should not be possible, full stop"): the engine's own UI-legality answer (WarRoomLegal.cpp,
    # read from the observation when the trainer runs with WARROOM_LEGAL=1). ROW_TYPES act on rows of their own; TGT_TYPES also name
    # a target row. Powers keep their own rules above (the engine guard checks the exact power); the guard is the last word either way.
    LEGAL_ROW_TYPES = tuple(OT[k] for k in ("move", "attack_move", "stop", "guard_position", "scatter", "waypoint", "force_attack_ground",
                                            "attack_object", "force_attack_object", "guard_object", "queue_unit", "rally_point", "construct",
                                            "queue_upgrade", "cancel_unit", "sell", "cancel_construct", "repair", "enter", "evacuate", "exit",
                                            "dock", "weapon_at_location", "switch_weapon", "mine_clearing", "resume_construction",
                                            "get_repaired", "overcharge", "internet_hack", "weapon_at_object", "weapon",
                                            "cancel_upgrade", "create_formation", "combat_drop_object", "combat_drop_location") if k in OT)
    LEGAL_TGT_TYPES = tuple(OT[k] for k in ("attack_object", "force_attack_object", "guard_object", "repair", "enter", "dock",
                                            "resume_construction", "get_repaired", "weapon_at_object", "combat_drop_object", "exit") if k in OT)

    # (31 Oct, joint2) the pair block: for these order types the engine says, per orderable own row, which target rows that unit alone may give
    # the order on (the guard's own call for one unit). The Policy draws the order's units from the rows that have a target, then the target
    # from the union of what the drawn units may target: the pair (units, target) can no longer be one the guard refuses.
    PAIR_TYPES = tuple(OT[k] for k in ("attack_object", "force_attack_object", "repair", "enter", "dock", "resume_construction",
                                       "get_repaired", "weapon_at_object", "combat_drop_object", "exit") if k in OT)

    def _pairs(self, obs) -> bool:
        return getattr(obs, "pair_bits", None) is not None

    def _pair_rows(self, obs, n: int, typ: int, power: int = -1):
        """(n,) bool tensor: own rows that have at least one target for this order type (all False when the block has none)."""
        k = obs.pair_kind(typ, power)
        return torch.as_tensor(obs.pair_actor_rows(k, n) if k is not None else np.zeros(n, bool), device=self.dev)

    def _slot_rows(self, obs, n: int, slot: int = -1):
        """(n,) bool tensor: rows that may switch to weapon slot `slot` (any slot when -1): the button of that slot in the unit's command set,
        and the unit not already on it (legal_obj bits len(ORDERS) + slot)."""
        v = np.zeros(n, bool)
        lo = np.asarray(obs.legal_obj)
        k = min(n, len(lo))
        for sl in (range(3) if slot < 0 else [slot]):
            v[:k] |= ((lo[:k] >> np.uint64(len(S.ORDERS) + sl)) & np.uint64(1)).astype(bool)
        return torch.as_tensor(v, device=self.dev)

    def _slot_args(self, obs, b: dict, n_arg: int):
        ok = torch.zeros(n_arg, dtype=torch.bool, device=self.dev)
        n = b["umask"].shape[1]
        for sl in range(3):
            if ARG_SLOT + sl < n_arg:
                ok[ARG_SLOT + sl] = bool((b["umask"][0] & self._slot_rows(obs, n, sl)).any())
        return ok

    def _engine_powers(self, obs, b: dict, typ: int, n_arg: int):
        """(n_arg,) bool: the powers some orderable own row may give with this order type now (engine pair block: button there and available,
        the unit not inside anything, and for power_at_object some target)."""
        n = b["umask"].shape[1]
        pw = obs.power_args(S.ORDERS[typ], n, b["umask"][0].cpu().numpy().astype(bool))
        ok = np.zeros(n_arg, bool)
        k = min(len(pw), n_arg - ARG_POWER)
        ok[ARG_POWER:ARG_POWER + k] = pw[:k]
        return torch.as_tensor(ok, device=self.dev)

    def _power_rows_engine(self, obs, typ: int, p: int, n: int):
        if typ == OT["power_at_object"]:
            return self._pair_rows(obs, n, typ, p)
        return torch.as_tensor(obs.power_actor_rows(0 if typ == OT["power"] else 1, p, n), device=self.dev)

    def _legal_rows(self, obs, n: int, typ: int):
        """(1, n) bool tensor of own rows the engine says may take order type typ, or None when the engine gave no answer."""
        if S.ORDERS[typ] in LEGAL_SKIP:
            return None
        lr = obs.legal_rows(typ) if getattr(obs, "legal_obj", None) is not None else None
        if lr is None:
            return None
        v = np.zeros(n, bool)
        k = min(n, len(lr))
        v[:k] = lr[:k]
        return torch.as_tensor(v, device=self.dev)[None]

    def _engine_or(self, obs, b: dict, n: int, name: str, fallback):
        """Own rows that may take order `name` (a fresh bool tensor): the engine's UI answer (WarRoomLegal.cpp) among the orderable,
        valid rows when the trainer sent it, else the Python rule `fallback(b)`."""
        lm = self._legal_rows(obs, n, OT[name])
        if lm is None:
            return fallback(b)
        return (lm[0] & b["umask"][0] & b["valid"][0].bool()).clone()

    def _legal_targets(self, obs, n: int, typ: int):
        if S.ORDERS[typ] in LEGAL_SKIP:
            return None
        lt = obs.legal_targets(typ) if getattr(obs, "legal_tgt", None) is not None else None
        if lt is None:
            return None
        v = np.zeros(n, bool)
        k = min(n, len(lt))
        v[:k] = lt[:k]
        return torch.as_tensor(v, device=self.dev)

    @torch.no_grad()
    def _act(self, obs):
        """(3 Nov) a view_mask model chooses on the observation as the player saw it (view_observation: the rule of its
        training data, view_file); the chosen rows go back to the live observation's rows, which the bridge sends. Without
        view_mask, or with nothing to drop, the observation as it came. (online.py and menu_audit.py call
        _act.__wrapped__ for gradients: this wrapper keeps no_grad, _act_rows has none of its own.)"""
        if not getattr(self.net, "view_mask", False):
            return self._act_rows(obs)
        vobs, rows = view_observation(obs)
        orders = self._act_rows(vobs)
        if rows is not None:
            back = lambda r: int(rows[r]) if 0 <= int(r) < len(rows) else int(r)
            for o in orders:
                o.units = [back(u) for u in o.units]
                if o.target_row >= 0:
                    o.target_row = back(o.target_row)
            if self.explain and isinstance(getattr(self, "last", None), dict):
                ex = self.last
                if "units" in ex:
                    ex["units"] = [back(u) for u in ex["units"]]
                if isinstance(ex.get("target"), (int, np.integer)) and ex["target"] >= 0:
                    ex["target"] = back(ex["target"])
                if "target_top" in ex:
                    ex["target_top"] = [(back(i), p) for i, p in ex["target_top"]]
        return orders

    def _act_rows(self, obs):
        from bot.bridge import Order
        frame = obs.header["frame"]
        # Task T3: Refusal feedback - observe whether the game said no to prior orders
        cur_illegal = int(obs.header.get("illegal", 0)) if hasattr(obs, "header") and isinstance(obs.header, dict) else 0
        cur_sent = int(obs.header.get("sent", 0)) if hasattr(obs, "header") and isinstance(obs.header, dict) else 0
        if self.last_illegal is not None and cur_illegal > self.last_illegal:
            if hasattr(self, "plan_tr"):
                self.plan_tr.refused()                                 # the build it marked (or the cancel) was refused
            if self.made is not None:
                self.made.refused()                                    # (v7) training counts only the orders that took effect
            if self.prev == OT["sell"]:
                for i in self.sell_last:
                    self.selling.pop(i, None)                          # the sale was refused: those buildings stay
        if self.btn:
            self._track_upgrades(obs, self.last_illegal is not None and cur_illegal > self.last_illegal)
        self.last_illegal = cur_illegal
        self.last_sent = cur_sent
        if hasattr(self, "plan_tr"):
            self.plan_done = self.plan_tr.screen(frame, obs.upgrades, obs.buildable)
            self.extra["z_done"][0] = torch.as_tensor(self.plan_done, device=self.extra["z_done"].device)
        self._v7_screen(obs, frame)

        gap = min(600, frame - self.last_frame) if self.last_frame is not None else min(600, frame)
        b = observation_batch(obs, self.prev, gap, self.dev, self.hist, won=self.won,
                              btn=(self.net.n_tmpl, self.net.n_upg) if getattr(self.net, "btn", 0) else None)
        b.update(self.extra)
        if self.blank_hist:
            b = blank_hist_fields(b, self.blank_hist)       # (it10) the training-time blanking
        sr = getattr(self, "seen_rec", None)
        if sr is not None:
            # (memory-1011) every observation the Policy is given goes into the record (the one it chooses on: a view_mask model's viewed
            # rows), then the decision reads it. The segment recorder replays the same rows from the same snapshot: the same record
            sr.update(obs.entities, frame)
            if getattr(self.net, "seen", 0):
                b["seen"] = torch.as_tensor(sr.vector(frame), device=self.dev)[None]
        n = b["valid"].shape[1]
        if n == 0:
            return [Order(delay_frames=30)]
        net = self.net
        with torch.autocast("cuda", torch.bfloat16, enabled=self.dev == "cuda"):
            c, ents, m, xy = net.encode(b)
            if getattr(net, "memory", False):
                c, self.state = net.remember(c, 1, 1, self.state)     # what it is in the middle of
            tl = net.type_logits(c, b["omask"])[0].float()
            tl = unweight_type_logits(tl, self.type_w)      # undo the training loss weights (see __init__)
            tl = move_biased(tl, self.move_bias)            # (5 Nov, fix B) a move-only bias (see __init__); 0: tl itself
            tl = type_biased(tl, self.type_bias_vec)        # (5 Nov, round 2) the learned per-type vector; None: tl itself
            omask = b["omask"][0].clone()
            # wait: by the model's recorded rule (noop_open: "engine" as its training mask, else the first look only)
            omask[OT["noop"]] = noop_open(noop_rule_of(net), bool(omask[OT["noop"]]), self.last_frame is None)
            rules = bool(self.legal_menu and self.btn)
            if self.power_needs or rules:
                self._lock_powers(obs, b)
                if not (b["powers"][0] >= 0).any():
                    for pt in POWERS:
                        omask[pt] = False
                elif rules:
                    for pt in POWERS:
                        if self._pairs(obs):
                            # the engine's answer (button there and available for a unit that can be selected, a target for it) replaces the file rules
                            has = arg_allowed(b, torch.tensor([pt], device=self.dev))[0] & self._engine_powers(obs, b, pt, N_ARG)
                        else:
                            has = arg_allowed(b, torch.tensor([pt], device=self.dev))[0] & self._kind_ok(pt, N_ARG) & self._power_has_source(obs, b, N_ARG)
                            if pt == OT["power_at_object"]:
                                has = has & self._powers_with_target(obs, b, N_ARG)
                        omask[pt] &= bool(has.any())
            rem = self._victory_rows(obs, b, frame) if rules else None
            last_row = int(np.nonzero(rem)[0][0]) if rules and rem.sum() == 1 else -1     # the one structure the defeat rule counts
            if self.btn:
                omask[OT["cancel_unit"]] &= bool((obs.queue[:, 0] == 1).any())
                omask[OT["cancel_upgrade"]] &= bool((obs.queue[:, 0] == 2).any())
                omask[OT["rally_point"]] &= bool((b["umask"] & self._rows_of(obs, b, self.btn["rally"])).any())
            if getattr(obs, "legal_obj", None) is not None:
                for lt_ in self.LEGAL_ROW_TYPES:
                    lm = self._legal_rows(obs, n, lt_)
                    was_ = bool(omask[lt_])
                    omask[lt_] &= bool((b["umask"] & lm).any()) if lm is not None else True
                    if was_ and not bool(omask[lt_]):
                        self.guards["legal_off_" + S.ORDERS[lt_]] = self.guards.get("legal_off_" + S.ORDERS[lt_], 0) + 1     # (joint) what the engine block removed
                    if lt_ in self.LEGAL_TGT_TYPES and lt_ != OT.get("exit", -1):
                        tm = self._legal_targets(obs, n, lt_)
                        if tm is not None:
                            was_ = bool(omask[lt_])
                            omask[lt_] &= bool((tm & b["valid"][0].bool()).any())
                            if was_ and not bool(omask[lt_]):
                                self.guards["legal_notgt_" + S.ORDERS[lt_]] = self.guards.get("legal_notgt_" + S.ORDERS[lt_], 0) + 1
            if self._pairs(obs):
                for lt_ in self.PAIR_TYPES:
                    was_ = bool(omask[lt_])
                    omask[lt_] &= bool((b["umask"][0] & self._pair_rows(obs, n, lt_)).any())
                    if was_ and not bool(omask[lt_]):
                        self.guards["pair_off_" + S.ORDERS[lt_]] = self.guards.get("pair_off_" + S.ORDERS[lt_], 0) + 1
                if "switch_weapon" in OT:
                    omask[OT["switch_weapon"]] &= bool((b["umask"][0] & self._slot_rows(obs, n)).any())
            if self.legal_menu:
                ucon = self._engine_or(obs, b, n, "cancel_construct", self._unfinished_own)     # the engine's answer supersedes (31 Oct joint)
                if last_row >= 0:
                    ucon[last_row] = False      # cancelling it kills it at once (GameLogicDispatch onDozerCancelConstruct: building->kill())
                omask[OT["cancel_construct"]] &= bool(ucon.any())
                if rules:
                    own_struct = self._engine_or(obs, b, n, "sell", lambda bb: bb["umask"][0] & (bb["ent"][0, :, E("structure")] > 0.5) & (bb["ent"][0, :, E("relation")] == 0))
                    if last_row >= 0:
                        own_struct[last_row] = False
                    omask[OT["sell"]] &= bool(own_struct.any())      # BuildAssistant::sellObject: structures only; the last counted one ends the game
            able = self._able_rows(obs, b) if self.legal_menu else None
            if able:
                some = {k: bool((b["umask"] & v).any()) for k, v in able.items()}
                for rt, k in UNITS_OF.items():
                    omask[rt] &= some[k]
            up_ok = self._upgrades_allowed(obs, b) if self.upg_rules else None
            if up_ok is not None and not up_ok.any():
                omask[OT["queue_upgrade"]] = False
            if not omask.any():
                return [Order(delay_frames=30)]
            typ = self._sample(tl.masked_fill(~omask, -1e4))
            # what it weighed, for the watch log: the order types it was most likely to give, with probabilities
            pt = torch.softmax(tl.masked_fill(~omask, -1e4).float() / self.temp, -1)
            top = torch.topk(pt, 3)
            self.last = {"type_top": [(S.ORDERS[int(i)], round(float(v), 3)) for v, i in zip(top.values, top.indices)],
                         "tmpl_top": []}
            if self.explain:
                t5 = torch.topk(pt, min(6, int(omask.sum())))
                self.last["type_top"] = [(S.ORDERS[int(i)], round(float(v), 3)) for v, i in zip(t5.values, t5.indices)]
                self.last["core"] = c[0].float().cpu().numpy()
            tt = torch.tensor([typ], device=self.dev)
            ctx_out = net.heads(c, ents, m, xy, b["valid"], tt, torch.tensor([-1], device=self.dev), torch.zeros(1, n, device=self.dev),
                                need_loc=False)
            if typ == OT["noop"]:
                # a wait (the first look; mid-game too for a noop "engine" model): only how long (its act-next head), nothing else is sent
                wait = delay_frames(net, self._sample(ctx_out["delay"][0].float(), self.delay_temp))
                self.last.update({"type": typ, "units": [], "delay": wait})
                self.prev, self.last_frame = typ, frame
                if self.books_kept or noop_rule_of(net) == "engine":
                    self.hist.record(frame, typ, [])      # a wait is a row training's History counts (keep_rows keeps it)
                if self.books_kept:
                    self._committed = True
                return [Order(delay_frames=max(2, wait))]
            # the order's argument (v2): which power, science or weapon slot, from what the player has now; (v7) for a
            # guard_arg model also a guard's mode, picked before the units as a human picks the button before the click
            arg = -1
            if net.v2 and typ in arg_types_of(net):
                allowed = arg_allowed(b, tt, net.n_arg)[0]
                if typ in GUARD:
                    # a limited mode (flying units only) needs a unit with its button among the rows this guard can take now:
                    # the dispatcher's (able) and the engine's legal rows, the cuts the units get below
                    rows = b["umask"]
                    if able and typ in UNITS_OF and bool((rows & able[UNITS_OF[typ]]).any()):
                        rows = rows & able[UNITS_OF[typ]]
                    lm = self._legal_rows(obs, n, typ) if typ in self.LEGAL_ROW_TYPES else None
                    if lm is not None:
                        rows = rows & lm
                    for mode in range(1, N_GUARD):
                        allowed[ARG_GUARD + mode] &= bool((rows & guard_mode_rows(b, mode)).any())
                elif self._pairs(obs) and typ in POWERS:
                    allowed = allowed & self._engine_powers(obs, b, typ, allowed.shape[0])
                elif self._pairs(obs) and typ == OT.get("switch_weapon", -1):
                    allowed = allowed & self._slot_args(obs, b, allowed.shape[0])
                elif self.legal_menu and self.btn and typ in POWERS:
                    allowed = allowed & self._power_has_source(obs, b, allowed.shape[0]) & self._kind_ok(typ, allowed.shape[0])
                    if typ == OT["power_at_object"]:
                        allowed = allowed & self._powers_with_target(obs, b, allowed.shape[0])
                if not allowed.any():
                    self.guards["arg"] = self.guards.get("arg", 0) + 1
                    return [Order(delay_frames=15)]
                al = ctx_out["arg"][0].float().masked_fill(~allowed, -1e4)
                arg = self._sample(al)
                if self.explain:
                    pa = torch.softmax(al / self.temp, -1)
                    a3 = torch.topk(pa, min(3, int(allowed.sum())))
                    self.last["arg_top"] = [(int(i), round(float(v), 3)) for v, i in zip(a3.values, a3.indices)]
            if typ in GUARD and arg > ARG_GUARD:
                # (v7) a limited guard's units are the rows with its button, as the button orders only those (the engine
                # takes the mode for any unit: WarRoomLegal.cpp O_GUARD_POSITION's button test accepts every guard button)
                b["umask"] = b["umask"] & guard_mode_rows(b, arg - ARG_GUARD)
                if not bool(b["umask"].any()):
                    self.guards["guard_mode"] = self.guards.get("guard_mode", 0) + 1
                    return [Order(delay_frames=15)]
            at = torch.tensor([arg], device=self.dev) if net.v2 else None
            tmpl = -1
            if typ in TEMPLATE or typ == OT["cancel_unit"]:
                allowed = template_allowed(net, b, tt)[0]
                if self.btn and typ == OT["cancel_unit"]:
                    allowed = torch.zeros_like(allowed)
                    allowed[[i for i in self._queued(obs, 1)[0] if i < allowed.shape[0]]] = True
                elif self.btn:
                    for i in torch.nonzero(allowed).squeeze(1).tolist():
                        rows_i = self._queue_rows(obs, b, i) if self.legal_menu and typ == OT["queue_unit"] else self._rows_of(obs, b, self.btn["makers"].get(str(i), []))
                        allowed[i] = bool((b["umask"] & rows_i).any())
                if not allowed.any():
                    return [Order(delay_frames=15)]
                tl_ = net.heads(c, ents, m, xy, b["valid"], tt, torch.tensor([-1], device=self.dev),
                                torch.zeros(1, n, device=self.dev), at, need_loc=False)["tmpl"][0].float()
                tmpl = self._sample(tl_.masked_fill(~allowed, -1e4))
                ptm = torch.softmax(tl_.masked_fill(~allowed, -1e4) / self.temp, -1)
                tt3 = torch.topk(ptm, min(3, int(allowed.sum())))
                self.last["tmpl_top"] = [(int(i), round(float(v), 3)) for v, i in zip(tt3.values, tt3.indices)]
                self.last["tmpl_pick"] = (int(tmpl), round(float(ptm[int(tmpl)]), 3))      # (4 Nov) the chosen one's share, for the watch display
                if self.btn and typ == OT["cancel_unit"]:
                    rows = torch.zeros_like(b["umask"])
                    rows[0, [r for r in self._queued(obs, 1, tmpl)[1] if 0 <= r < n]] = True
                    self._narrow(b, rows)
                elif self.btn:
                    self._narrow(b, self._queue_rows(obs, b, tmpl) if self.legal_menu and typ == OT["queue_unit"]
                                 else self._rows_of(obs, b, self.btn["makers"].get(str(tmpl), [])))
            elif typ == OT["cancel_upgrade"] and self.btn:
                keep = torch.zeros_like(ctx_out["upg"][0], dtype=torch.bool)
                keep[[i for i in self._queued(obs, 2)[0] if i < keep.shape[0]]] = True
                tmpl = self._sample(ctx_out["upg"][0].float().masked_fill(~keep, -1e4))
                rows = torch.zeros_like(b["umask"])
                rows[0, [r for r in self._queued(obs, 2, tmpl)[1] if 0 <= r < n]] = True
                if rows.any():       # the engine takes any own row here (ownRows), so the building that holds it, orderable or not
                    b["umask"] = rows
            elif typ == OT["queue_upgrade"] and up_ok is not None:
                tmpl = self._sample(ctx_out["upg"][0].float().masked_fill(~up_ok, -1e4))
                # the order's units are chosen with no sight of which upgrade this is, so they come from what can research it
                b["umask"] = b["umask"] & self._upgrade_makers(obs, b, tmpl)
            elif typ in (OT["queue_upgrade"], OT["cancel_upgrade"]):
                tmpl = self._sample(ctx_out["upg"][0].float())
            if self.btn and typ == OT["rally_point"]:
                self._narrow(b, self._rows_of(obs, b, self.btn["rally"]))
            if able and typ in UNITS_OF:
                self._narrow(b, able[UNITS_OF[typ]])
            forbid = None
            if rules and typ == OT["sell"]:
                # BuildAssistant::sellObject ignores what is not a structure; and a sale that leaves no counted structure is the
                # defeat (the game ends when the last one is gone), so the sequence of rows may not take the last of them
                if getattr(obs, "legal_obj", None) is None:         # with the engine block the legal-rows mask below does this
                    b["umask"] = b["umask"] & (b["ent"][:, :, E("structure")] > 0.5)
                held = {int(r) for r in np.nonzero(rem)[0]}
                forbid = lambda chosen: (lambda left: next(iter(left)) if len(left) == 1 else None)(held - set(chosen))
            if typ in self.LEGAL_ROW_TYPES:
                lm = self._legal_rows(obs, n, typ)
                if lm is not None:
                    b["umask"] = b["umask"] & lm
            if self._pairs(obs):
                pr = None
                if typ in self.PAIR_TYPES:
                    pr = self._pair_rows(obs, n, typ)
                elif typ in POWERS and arg >= 0:
                    pr = self._power_rows_engine(obs, typ, arg - ARG_POWER, n)
                elif typ == OT.get("switch_weapon", -1) and arg >= 0:
                    pr = self._slot_rows(obs, n, arg - ARG_SLOT)
                if pr is not None:
                    b["umask"] = b["umask"] & pr[None]
                    if not bool(b["umask"].any()):
                        self.guards["pair_units"] = self.guards.get("pair_units", 0) + 1
                        return [Order(delay_frames=15)]
            tmpl_t = torch.tensor([tmpl if (typ in TEMPLATE or typ == OT["cancel_unit"]) else -1], device=self.dev)
            out = net.heads(c, ents, m, xy, b["valid"], tt, tmpl_t, torch.zeros(1, n, device=self.dev), at, need_loc=False)
            um = b["umask"][0]
            if net.pointer:
                seq, _ = net.unit_decode(out["ctx_units"], ents, b["umask"], gen=self.gen, temp=self.temp,
                                         **({"forbid": forbid} if forbid else {}),
                                         **({"order": self.units_decode} if self.units_decode != "asc" else {}),
                                         **({"end_bias": self.end_bias_vec[typ]} if self.end_bias_vec and self.end_bias_vec[typ] else {}))
                units = [int(x) for x in seq[0] if x >= 0]
            else:
                ul = out["units"][0].float().masked_fill(~um, -1e4)
                units = torch.nonzero((torch.sigmoid(ul) > 0.5) & um).squeeze(1).tolist()
                if not units and um.any():
                    units = [int(ul.argmax())]
            hot = torch.zeros(1, n, device=self.dev)
            if units:
                hot[0, units] = 1.0
            out = net.heads(c, ents, m, xy, b["valid"], tt, tmpl_t, hot, at, need_loc=typ in POINT)
            if typ in POINT and out.get("loc") is not None:
                # (4 Nov) the real UI cannot point off the map: cells wholly in the click grid's margin are not drawn
                out["loc"] = out["loc"].masked_fill(~torch.as_tensor(playable_cells(net.loc_margin), device=out["loc"].device), -1e4)
            delay =delay_frames(net, self._sample(out["delay"][0].float(), self.delay_temp))
        # (4 Nov) an angle_loc model draws a construct's rotation after its click (_click_then_angle, below)
        angle_loc = bool(getattr(net, "angle_loc", False) and net.angle_bins and typ == OT["construct"])
        ang = self._sample(out["angle"][0].float()) if net.angle_bins and typ == OT["construct"] and not angle_loc else -1
        target = -1
        if typ in ENTITY_TARGET:
            tg = out["target"][0].float()
            rel, ghost = b["ent"][0, :, E("relation")], b["ent"][0, :, E("ghost")]
            if typ in (OT["attack_object"], OT["force_attack_object"], OT["weapon_at_object"]) and not self._pairs(obs):
                tg = tg.masked_fill(rel != 2, -1e4)          # in view or remembered under fog
            elif self.legal_menu and typ == OT["cancel_construct"]:
                # O_CANCEL_CONSTRUCT: an own structure still under construction, else ORDER_BAD_TARGET
                ok = self._engine_or(obs, b, n, "cancel_construct", self._unfinished_own)
                if last_row >= 0:
                    ok[last_row] = False
                if not ok.any():
                    self.guards["cancel_construct"] = self.guards.get("cancel_construct", 0) + 1
                    return [Order(delay_frames=15)]
                tg = tg.masked_fill(~ok, -1e4)
            elif typ in (OT["exit"], OT["cancel_construct"]):
                tg = tg.masked_fill(rel != 0, -1e4)
            elif self.btn and typ == OT["power_at_object"] and not self._pairs(obs):
                ok = self._target_rows(obs, b, arg - ARG_POWER)
                if ok is not None:
                    ok = ok & b["valid"][0]
                    if not ok.any():
                        self.guards["power_target"] = self.guards.get("power_target", 0) + 1
                        return [Order(delay_frames=15)]
                    tg = tg.masked_fill(~ok, -1e4)
            if self._pairs(obs) and (typ in self.PAIR_TYPES or typ == OT["power_at_object"]):
                kd = obs.pair_kind(typ, arg - ARG_POWER if typ == OT["power_at_object"] else -1)
                ok = (torch.as_tensor(obs.pair_targets(kd, n, units), device=self.dev) & b["valid"][0].bool()) if kd is not None else torch.zeros(n, dtype=torch.bool, device=self.dev)
                if not ok.any():
                    self.guards["pair_target"] = self.guards.get("pair_target", 0) + 1
                    return [Order(delay_frames=15)]
                tg = tg.masked_fill(~ok, -1e4)
            elif typ in self.LEGAL_TGT_TYPES:
                tm = self._legal_targets(obs, n, typ)
                if tm is not None:
                    ok = tm & b["valid"][0].bool()
                    if not ok.any():
                        self.guards["ui_target"] = self.guards.get("ui_target", 0) + 1
                        return [Order(delay_frames=15)]
                    tg = tg.masked_fill(~ok, -1e4)
            if self.legal_menu and typ in TARGET_NEEDS_ID:
                # O_ENTER/DOCK/REPAIR/GUARD_OBJECT/RESUME_CONSTRUCTION/GET_REPAIRED/COMBAT_DROP_OBJECT: the one test the dispatcher
                # makes of the target is that its row names an object (targetId != 0, else ORDER_BAD_TARGET); b["valid"] is those rows
                ok = b["valid"][0].bool()
                if not ok.any():
                    return [Order(delay_frames=15)]
                tg = tg.masked_fill(~ok, -1e4)
            target = self._sample(tg)
            if self.explain:
                pg = torch.softmax(tg / self.temp, -1)
                g3 = torch.topk(pg, min(3, pg.shape[0]))
                self.last["target_top"] = [(int(i), round(float(v), 3)) for v, i in zip(g3.values, g3.indices)]
        cell, sub, off, ang_off = -1, -1, (0.0, 0.0), 0.0
        if angle_loc:
            cell, sub, off, ang, ang_off = self._click_then_angle(obs, out, (ents, m, xy, b["valid"]), net, tmpl)
            if self.explain:
                pl = torch.softmax(out["loc"][0].float() / self.temp, -1)
                l60 = torch.topk(pl, 60)
                self.last["loc_top"] = [(int(i), round(float(v), 4)) for v, i in zip(l60.values, l60.indices)]
        elif typ in POINT:
            cell = self._sample(out["loc"][0].float())
            pick = None
            if self.place is not None and typ == OT["construct"] and tmpl >= 0 and ang >= 0:
                pick = self._legal_click(obs, out, net, tmpl, ang, float(out["angle_off"][0, ang]) if getattr(net, "offset", False) else 0.0,
                                         out["loc"][0].float())
            if self.explain:
                pl = torch.softmax(out["loc"][0].float() / self.temp, -1)
                l60 = torch.topk(pl, 60)
                self.last["loc_top"] = [(int(i), round(float(v), 4)) for v, i in zip(l60.values, l60.indices)]
            if pick is not None:
                cell, sub, off = pick[:3]
            elif net.v2:
                sub_l, so_at = net.sub_at(out["loc_feat"], torch.tensor([cell], device=self.dev))
                sub = self._sample(sub_l[0].float())
            if getattr(net, "offset", False) and pick is None:
                off = tuple(float(v) for v in so_at[0, :, sub])
        if getattr(net, "offset", False) and ang >= 0 and not angle_loc:
            ang_off = float(out["angle_off"][0, ang])
        power = arg_power(typ, arg)         # (v7) a guard's: its mode
        sent_units = units
        if self.legal_menu and self.btn and typ in POWERS and arg >= 0 and not self._pairs(obs):
            # O_POWER*: the dispatcher keeps only the named units that own the power's module (and button) and are not inside
            # anything; the same cut here, after the draw (so the model's log-probabilities are untouched). With none left the
            # order names no unit and the game fires the player's most ready source.
            src = self.btn.get("power_sources", {}).get(str(power))
            if src:
                ok = self._power_rows(obs, b, src)[0]
                sent_units = [u for u in units if u < ok.shape[0] and bool(ok[u])]
        # 31 Oct: the last counted building cannot be sold or cancelled (masked above, before the draw: the sale is the defeat)
        order = make_order(typ, sent_units, tmpl, target, cell, ang, delay, power=power, sub=sub, margin=net.loc_margin,
                           off=off, angle_off=ang_off)
        if self.legal_menu and self.btn and typ == OT["sell"] and not sent_units:
            order = Order(delay_frames=15)
            self.guards["sell"] = self.guards.get("sell", 0) + 1
        elif typ == OT["sell"]:
            self.sell_last = [int(obs.ids[u]) for u in sent_units if u < len(obs.ids)]
            for i in self.sell_last:
                self.selling[i] = frame
        if self.explain:
            self.last.update({"type": typ, "units": units, "tmpl": tmpl, "target": target, "cell": cell, "sub": sub,
                              "angle": ang, "delay": delay, "power": power, "x": order.x, "y": order.y})
        prev0, last0 = self.prev, self.last_frame
        self.prev, self.last_frame = typ, frame
        tok = self.hist.record(frame, typ, [obs.ids[u] for u in units if u < len(obs.ids)])
        if self.books_kept:
            if order.type == "noop":            # a guard made it a wait (sell with no units): nothing was sent
                self.hist.undo(tok)
                self.prev, self.last_frame = prev0, last0
            else:
                self.undo = (tok, prev0, last0, self._state0)
                self._committed = True
        if self.btn and typ in (OT["queue_upgrade"], OT["cancel_upgrade"]) and 0 <= tmpl < len(self.btn["upgrades"])                 and (typ == OT["cancel_upgrade"] or not self.btn["upgrades"][tmpl]["player"]):
            self.up_pending = (typ == OT["cancel_upgrade"], tmpl, [int(obs.ids[u]) for u in units if u < len(obs.ids)])
        if hasattr(self, "plan_tr"):
            ct = tmpl
            if typ == OT["cancel_construct"] and 0 <= target < len(obs.entities):
                ct = int(np.rint(obs.entities[target, E("template")]))   # the unfinished building it cancels
            self.plan_tr.order(typ, ct)
        self._v7_order(typ, tmpl, target, obs, order.type != "noop")
        return [order]


PLANS_PREFIX = r"C:\WarRoomBot\models\plans.npz"       # 30 Oct, rule prefix (cancelled builds and refused re-clicks kept)
# 3 Nov, rule net (plan_library --rule net from x_v5); opt-in. WARROOM_PLANS_NET: another net library (one built from a
# re-extraction, e.g. plans_net_e1x.npz), for net_plan_for and the parity tests
PLANS_NET = os.environ.get("WARROOM_PLANS_NET", r"C:\WarRoomBot\models\plans_net.npz")
# Play's default stays the library arm US was measured with (docs/REGRESSION_3NOV.md). A/B arm "net library", one variable:
# WARROOM_PLANS=C:\WarRoomBot\models\plans_net_ab.npz (plans.npz's 7,248 rows in its order, net bo/cum, no 'clean' column,
# so each seed draws the same game; bo differs on 80.5% of rows). plans_net.npz itself (10,535 plans) draws other games.
PLANS = os.environ.get("WARROOM_PLANS", PLANS_PREFIX)


def _plan_meta(f: str, d) -> dict:
    """A library row's game: its id, seat, map, side, general, the opponent's side, won, the player's name, clean (no
    drift cut: the plan is whole). One function for plans_net.npz and plans_v7.npz."""
    gid, slot = os.path.basename(f)[:-4].split("_")
    gi = game_index().get(gid, {})
    me = next((q for q in gi.get("players", []) if str(q.get("slot")) == slot), {})
    opp = next((q for q in gi.get("players", []) if str(q.get("slot")) != slot and q.get("side")), {})
    cut = int(d["drift_cut"]) if "drift_cut" in d.files else -1
    return {"gid": gid, "slot": int(slot), "map": gi.get("map", ""), "side": str(d["side"]), "general": me.get("general", ""),
            "opp": opp.get("side", ""), "won": int(d["won"]), "name": me.get("name", ""), "clean": int(cut < 0)}


def _plan_row(f: str, rule: str, nt: int, nu: int):
    """One file's plan library row (plan_library, after v10tree _plan_row); None for a player outside the top group."""
    d = np.load(f)
    if int(d["top"]) != 1:
        return None
    bo, cum, undone = plan_z(d, rule, nt, nu)      # (3 Nov) the same function as the training z under --plan-rule net
    return {**_plan_meta(f, d), "bo": bo, "cum": cum, "undone": int(0 if undone is None else undone.sum()), "rule": rule}


PLANS_V7 = os.environ.get("WARROOM_PLANS_V7", r"C:\WarRoomBot\models\plans_v7.npz")     # (v7) plan_library_v7
V7_ROW_KEYS = tuple(k for k in ZV_KEYS if k != "zv_col")      # a library row's entries (zv_col is per game: MadeCount's columns)


def play_library(model_or_cfg, default: str | None = None) -> str:
    """(v7) The library play picks a model's plan from (pick_plan path): PLANS_V7 for a v7 model (cfg z_rep alphastar or
    v2). Its rows carry v2's entries and the start each plan was made from, which a v2 model needs (v7_plan_for: 10 of
    plans.npz's 14 3-oils USA winning plans are not v7 rows), and both arms are then handed the same plans. Any other
    model: `default` (None: PLANS, the library v6 was measured with). model_or_cfg: a checkpoint path or its cfg."""
    cfg = model_or_cfg if isinstance(model_or_cfg, dict) else torch.load(model_or_cfg, map_location="cpu", weights_only=False)["cfg"]
    if (cfg.get("z_rep") or "fixed") != "fixed":
        if not os.path.isfile(PLANS_V7):
            raise RuntimeError(f"a v7 model (z_rep {cfg['z_rep']}) plays from the v7 plan library, but WARROOM_PLANS_V7={PLANS_V7!r} "
                               f"is not a file (copy plans_v7.npz there and export WARROOM_PLANS_V7)")
        return PLANS_V7
    return default or PLANS


def _plan_row_v7(f: str, nt: int, nu: int):
    """(v7) One file's v7 library row: plans_net's (_plan_meta, the net rule's bo and cum: plan_v7 is plan_z "net" there),
    plan_v7's entries, its start (file_spawn) and the decisions it has. None outside the top group."""
    d = np.load(f)
    if int(d["top"]) != 1:
        return None
    pv = plan_v7(d, nt, nu)
    return {**_plan_meta(f, d), "bo": pv["bo"], "cum": pv["cum"], "undone": int(pv["undone"].sum()), "rule": "net",
            **{k: pv[k] for k in V7_ROW_KEYS}, "spawn": file_spawn(d), "n_dec": int(len(pv["now"]))}


def plan_library_v7(folder: str, out: str = PLANS_V7, procs: int = 1, exclude=()) -> str:
    """(v7) The v7 plan library: plans_net.npz's columns for every top player's game of `folder` (so pick_plan reads it as
    it is), plus z_rep v2's per-entry plan (plan_v7, the function the v2 training z is built with), the player's start
    (file_spawn) and its map's symmetry (g_map, map_symmetry over the map's starts and planned construct places): the donors
    of PlanFeeder's borrowed plans and the plans v2 play is handed (v7_plan_for). A new file: refuses to write over
    plans.npz or plans_net.npz. Written whole or not at all."""
    out = out if out.endswith(".npz") else out + ".npz"
    for keep in (PLANS_PREFIX, PLANS_NET):
        if os.path.normcase(os.path.abspath(out)) == os.path.normcase(os.path.abspath(keep)):
            raise SystemExit(f"refusing to write over {out}: the v7 library is a new file")
    nt, nu = vocab_sizes()
    skip = {str(g) for g in exclude}
    every = sorted(glob.glob(os.path.join(folder, "*.npz")))
    files = [f for f in every if os.path.basename(f).split("_")[0] not in skip]
    from bot import jobs
    job = "plans_" + os.path.splitext(os.path.basename(out))[0]
    got = []
    if procs > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(procs) as ex:
            for r in ex.map(_plan_row_v7, files, [nt] * len(files), [nu] * len(files), chunksize=16):
                got.append(r)
                if len(got) % 250 == 0:
                    jobs.update(job, f"v7 plan library from {os.path.basename(folder)}", len(got), len(files), "games")
    else:
        for f in files:
            got.append(_plan_row_v7(f, nt, nu))
            if len(got) % 250 == 0:
                jobs.update(job, f"v7 plan library from {os.path.basename(folder)}", len(got), len(files), "games")
    jobs.finish(job)
    rows = [r for r in got if r is not None]
    if not rows:
        raise SystemExit(f"no top player's game in {folder}")
    by_map = {}
    for i, r in enumerate(rows):
        by_map.setdefault(r["map"], []).append(i)
    g_of = {}
    for m, ii in by_map.items():
        ok = [i for i in ii if rows[i]["spawn"][2] > 0]
        g_of[m] = map_symmetry(np.array([rows[i]["spawn"][:2] for i in ok]).reshape(-1, 2),
                               [rows[i]["zv_xy"][rows[i]["zv_has"][:, 1]] for i in ok])
    for r in rows:
        r["g_map"] = int(g_of[r["map"]])
    tmp = out[:-4] + ".tmp.npz"
    np.savez_compressed(tmp, **{k: np.asarray([r[k] for r in rows]) for k in rows[0]})
    os.replace(tmp, out)
    syms = {m: D4_NAMES[g] if g >= 0 else "one start" for m, g in sorted(g_of.items())}
    return (f"{len(rows)} v7 plans of {len(files)} files ({len(every) - len(files)} of excluded games left out) -> {out}; "
            f"{sum(r['spawn'][2] == 0 for r in rows)} with no start; maps' symmetry {syms}")


_V7_LIB = {}


def v7_plan_for(plan: dict, path: str | None = None) -> dict:
    """(v7) A plan dict -> the same game's plan with z_rep v2's entries (V7_ROW_KEYS) and the start it was made from
    ("spawn"; "g_map" its map's symmetry), from its npz (plan "npz": plan_v7 itself) or the v7 library's row of its (gid,
    slot); bo and cum are the net rule's (net_plan_for's). Raises when neither is there: a v2 model is never handed a plan
    without its entries. The entries' places stay in the plan's frame: Policy maps them to the bot's start (d4_pick)."""
    if plan.get("npz") and os.path.isfile(plan["npz"]):
        d = np.load(plan["npz"])
        pv = plan_v7(d, *vocab_sizes())
        g_map = int(plan.get("g_map", -1))
        return {**plan, "bo": pv["bo"], "cum": pv["cum"], "rule": "net", **{k: pv[k] for k in V7_ROW_KEYS},
                "spawn": file_spawn(d), "g_map": g_map}
    path = path or plan.get("path_v7") or PLANS_V7
    if path not in _V7_LIB:
        z = np.load(path)
        miss = [k for k in ("rule", "spawn", "g_map") + V7_ROW_KEYS if k not in z.files]
        if miss or not (z["rule"] == "net").all():
            raise ValueError(f"{path} is not a v7 plan library (python -m bot.imitate plans-v7): missing {miss}")
        _V7_LIB[path] = ({(str(g), int(s)): i for i, (g, s) in enumerate(zip(z["gid"], z["slot"]))},
                         {k: z[k] for k in ("bo", "cum", "spawn", "g_map") + V7_ROW_KEYS})
    idx, z = _V7_LIB[path]
    i = idx.get((str(plan.get("gid")), int(plan.get("slot", -1))))
    if i is None:
        raise ValueError(f"v7 model: game {plan.get('gid')} slot {plan.get('slot')} is not in {path}; hand it a v7 plan "
                         f"(pick_plan(path=PLANS_V7) or a take-over record with its npz)")
    return {**plan, "bo": z["bo"][i], "cum": z["cum"][i], "rule": "net", "path_v7": path,
            **{k: z[k][i] for k in V7_ROW_KEYS + ("spawn",)}, "g_map": int(z["g_map"][i])}


def plan_library(folder: str, out: str = PLANS_NET, rule: str = "prefix", procs: int = 1, exclude=()) -> str:
    """Every top player's plan (z) with its game: map, side, the opponent's side, won, the player's name. Play picks a
    plan from here (pick_plan): the bot then carries out a real top player's game plan on that map.
    (3 Nov parity, item 2) rule "net": what the player made and kept. Left out: the made orders a later cancel took back
    (v6 game_plan, cancelled_rows) and upgrade clicks the game refused because the upgrade was already there
    (refused_upgrade_rows). AlphaStar's z is the buildings and units constructed. With "prefix" (plans.npz, 30 Oct) a
    cancelled and re-queued build is two entries: 3 of the 4 3-oils USA donor plans hold a second Capture Building
    (queued, cancelled, queued again), and the bot, having queued the first, sees the duplicate next. A net plan is one
    training showed the model (a game without cancels or refused re-clicks has the same plan under both rules), so a
    prefix-trained model needs no retraining for it. clean: no drift cut (the plan is whole). Never writes over plans.npz.
    exclude: game ids left out (3 Nov: an extraction's games whose replay CRC did not verify, its unverified.json). The file
    is written whole or not at all (a temporary file, then a rename)."""
    if rule not in PLAN_RULES:
        raise ValueError(f"rule {rule!r}: one of {PLAN_RULES}")
    if os.path.normcase(os.path.abspath(out)) == os.path.normcase(os.path.abspath(PLANS_PREFIX)):
        raise SystemExit(f"refusing to write over {out}: build a new library file")
    nt, nu = vocab_sizes()
    skip = {str(g) for g in exclude}
    every = sorted(glob.glob(os.path.join(folder, "*.npz")))
    files = [f for f in every if os.path.basename(f).split("_")[0] not in skip]
    from bot import jobs
    job = "plans_" + os.path.splitext(os.path.basename(out))[0]
    got = []
    if procs > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(procs) as ex:
            for r in ex.map(_plan_row, files, [rule] * len(files), [nt] * len(files), [nu] * len(files), chunksize=16):
                got.append(r)
                if len(got) % 250 == 0:
                    jobs.update(job, f"plan library ({rule}) from {os.path.basename(folder)}", len(got), len(files), "games")
    else:
        for f in files:
            got.append(_plan_row(f, rule, nt, nu))
            if len(got) % 250 == 0:
                jobs.update(job, f"plan library ({rule}) from {os.path.basename(folder)}", len(got), len(files), "games")
    jobs.finish(job)
    rows = [r for r in got if r is not None]
    out = out if out.endswith(".npz") else out + ".npz"       # (the name savez gives a path without the suffix)
    tmp = out[:-4] + ".tmp.npz"
    np.savez_compressed(tmp, **{k: np.asarray([r[k] for r in rows]) for k in rows[0]})
    os.replace(tmp, out)
    return (f"{len(rows)} plans ({rule}) of {len(files)} files ({len(every) - len(files)} of excluded games left out) -> {out}; "
            f"{sum(r['undone'] > 0 for r in rows)} plans had cancelled builds left out ({sum(r['undone'] for r in rows)} "
            f"entries); {sum(r['clean'] == 0 for r in rows)} drift-cut")


def pick_plan(map_name: str, side: str, opp: str | None = None, name: str | None = None, rng=None, path: str = PLANS,
              general: str | None = None):
    """A plan for the bot: a top player's winning game on this map with this side and general (against this side when
    there is one; a given player's when `name` is set). None if there is none.
    (30 Oct: `general` matters. The library mixed vanilla USA with Laser, Superweapon and Air Force generals, whose
    buildings and units are other templates: a vanilla bot handed a Laser General's plan had a build order it could not
    build, so in effect no plan. 188 of 274 top USA players on Vendetta play another general.)"""
    z = np.load(path)
    rng = rng or np.random.default_rng()
    ok = (z["map"] == map_name) & (z["side"] == side) & (z["won"] == 1)
    if general is not None:
        if "general" not in z.files:
            raise RuntimeError(f"{path} has no generals: rebuild it (python -m bot.imitate plans)")
        ok &= z["general"] == general
    if name:
        ok &= z["name"] == name
    if opp is not None and (ok & (z["opp"] == opp)).any():
        ok &= z["opp"] == opp
    if "clean" in z.files and (ok & (z["clean"] == 1)).any():      # (3 Nov) a whole plan, not one cut at a drift point
        ok &= z["clean"] == 1
    idx = np.nonzero(ok)[0]
    if not len(idx):
        return None
    i = int(rng.choice(idx))
    return {"bo": z["bo"][i], "cum": z["cum"][i], "gid": str(z["gid"][i]), "name": str(z["name"][i]),
            "opp": str(z["opp"][i]), "general": str(z["general"][i]) if "general" in z.files else "",
            "rule": str(z["rule"][i]) if "rule" in z.files else "prefix", "path": path, "slot": int(z["slot"][i])}


_NET_LIB = {}


def net_plan_for(plan: dict, path: str | None = None) -> dict:
    """(3 Nov) A plan dict -> the same game's plan under the net rule, for a model trained with --plan-rule net, whatever
    library or take-over record the caller drew it from: from its npz (plan "npz", plan_z itself) or the net library's
    row of its (gid, slot). The training z and the play z of a game are then one function's output (plan_z). Raises when
    neither is there: a net model is never handed a plan of the other rule."""
    if plan.get("npz") and os.path.isfile(plan["npz"]):
        bo, cum, _ = plan_z(np.load(plan["npz"]), "net", *vocab_sizes())
        return {**plan, "bo": bo, "cum": cum, "rule": "net"}
    path = path or PLANS_NET
    if path not in _NET_LIB:
        z = np.load(path)
        if "rule" not in z.files or not (z["rule"] == "net").all():
            raise ValueError(f"{path} is not a net plan library (python -m bot.imitate plans --rule net)")
        _NET_LIB[path] = ({(str(g), int(s)): i for i, (g, s) in enumerate(zip(z["gid"], z["slot"]))},
                          {k: z[k] for k in ("bo", "cum")})
    idx, z = _NET_LIB[path]
    i = idx.get((str(plan.get("gid")), int(plan.get("slot", -1))))
    if i is None:
        raise ValueError(f"net-rule model: game {plan.get('gid')} slot {plan.get('slot')} is not in {path}; "
                         f"hand it a net plan (pick_plan(path=PLANS_NET) or a take-over record with its npz)")
    return {**plan, "bo": z["bo"][i], "cum": z["cum"][i], "rule": "net", "path": path}


_MAP_NAMES = None


def map_name_of(path: str) -> str:
    """A map's path in any of its forms -> the index's map name, the name the model's map vocabulary (map_vocab, cfg "maps")
    and the plan library (pick_plan) use: 'UserData\\Maps\\[RANK] Vendetta ZH v1\\[RANK] Vendetta ZH v1.map' and the
    index's (and a take-over drill's) lower-case folder path 'userdata/maps/[rank] vendetta zh v1' both give '[RANK] Vendetta ZH v1'.
    (3 Nov parity, item 6) A path that ends in the map's folder, with no .map file, gave 'maps' (map id 0, no plan) before."""
    # (30 Oct) both separators: on hosta os.path left the whole Windows path, so every game there had no plan and no map vector
    global _MAP_NAMES
    parts = [p for p in path.replace("\\", "/").split("/") if p]
    if not parts:
        return path
    is_file = parts[-1].lower().endswith(".map")
    folder = (parts[-2] if len(parts) > 1 else parts[-1][:-4]) if is_file else parts[-1]
    if _MAP_NAMES is None:
        by_name, by_path = {}, {}
        try:
            for g in game_index().values():
                if g.get("map"):
                    by_name.setdefault(g["map"].lower(), g["map"])
                    if g.get("map_path"):
                        by_path.setdefault(g["map_path"].replace("\\", "/").lower(), set()).add(g["map"])
        except OSError:                 # no game index on this machine: the folder's own spelling
            pass
        _MAP_NAMES = (by_name, {p: next(iter(s)) for p, s in by_path.items() if len(s) == 1})
    by_name, by_path = _MAP_NAMES
    key = "/".join(parts[:-1] if is_file else parts).lower()
    return by_name.get(folder.lower()) or by_path.get(key) or folder


def check_history(folder: str, n_files: int = 20) -> bool:
    """history_arrays must equal the per-decision History loop the bot uses in play."""
    worst = 0.0
    files = sorted(glob.glob(os.path.join(folder, "*.npz")))[:n_files]
    for f in files:
        d = np.load(f)
        since, ltype, counts = history_arrays(d)
        hist, ids, off = History(), d["ids"], np.concatenate([[0], np.cumsum(d["ent_n"])])
        s_, l_, c_ = [], [], []
        for i in range(len(d["type"])):
            row_ids = ids[off[i]:off[i + 1]]
            a, b_, cc = hist.features(row_ids, int(d["frame"][i]))
            s_.append(a); l_.append(b_); c_.append(cc)
            us = units_of(d)[i]
            hist.record(int(d["frame"][i]), int(d["type"][i]), row_ids[us[(us >= 0) & (us < len(row_ids))]])
        ok = (np.array_equal(np.concatenate(s_), since) and np.array_equal(np.concatenate(l_), ltype)
              and np.array_equal(np.stack(c_), counts))
        if not ok:
            print("MISMATCH", f)
            return False
    print(f"history_arrays equals the History loop on {len(files)} files")
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m bot.imitate")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pl = sub.add_parser("plans", help="the plan library play picks from (top players' games)")
    pl.add_argument("--data", default=r"C:\WarRoomBot\data\all_maps_v4")
    pl.add_argument("--out", default=PLANS_NET, help="the library file (the prefix library plans.npz is never written over)")
    pl.add_argument("--rule", default="net", choices=PLAN_RULES, help="(3 Nov) net: each game's plan as it ended, refused "
                    "upgrade clicks and cancelled orders out (plan_of undone); prefix: the old clicks-made plan")
    pl.add_argument("--procs", type=int, default=1, help="processes reading the games")
    pl.add_argument("--exclude-games", default="", help="(3 Nov) a JSON file of game ids to leave out: a list, or an "
                    "extraction's unverified.json ({\"unverified\": [...]}, replays whose CRC did not verify)")
    p7 = sub.add_parser("plans-v7", help="(v7) the v7 plan library: plans_net's columns, z_rep v2's entries, starts, symmetry")
    p7.add_argument("--data", default=r"C:\WarRoomBot\data\x_stage1_e1x\out")
    p7.add_argument("--out", default=PLANS_V7, help="a new file (plans.npz and plans_net.npz are never written over)")
    p7.add_argument("--procs", type=int, default=1, help="processes reading the games")
    p7.add_argument("--exclude-games", default="", help="a JSON file of game ids to leave out (a list, or {\"unverified\": [...]})")
    ch = sub.add_parser("check-history")
    ch.add_argument("--data", default=r"C:\WarRoomBot\data\x_v5")
    t = sub.add_parser("train")
    t.add_argument("--data", default=r"C:\WarRoomBot\data\x_v5")
    t.add_argument("--out", default=r"C:\WarRoomBot\models\v5")
    t.add_argument("--epochs", type=int, default=20)
    t.add_argument("--bs", type=int, default=256)
    t.add_argument("--lr", type=float, default=None, help=f"peak rate (default {LR_SCRATCH:g}; --stage 3 needs one given: "
                                                           "a fine-tune, published 1e-5)")
    t.add_argument("--d", type=int, default=256)
    t.add_argument("--layers", type=int, default=4)
    t.add_argument("--no-history", action="store_true", help="model A: no memory of its own orders")
    t.add_argument("--stream", action="store_true", help="more data than fits in memory: chunks of files per epoch")
    t.add_argument("--chunk", type=int, default=300, help="with --stream: files loaded at a time")
    t.add_argument("--val-files", type=int, default=200, help="with --stream: held-out files evaluated")
    t.add_argument("--init", default="", help="start from this checkpoint")
    t.add_argument("--train-files", type=int, default=0, help="(30 Oct) learn from only this many training files a pass "
                                                                 "(a fixed random subset; 0 = all): shorter warm-started runs")
    t.add_argument("--won-only", action="store_true", help="(30 Oct) fine-tune on won games only (SCC, TStarBot-X, AlphaStar Unplugged)")
    t.add_argument("--side", default="", help="(30 Oct) with --won-only: only this side's games (SCC: Terran only; DI-star, TStarBot: ZvZ)")
    t.add_argument("--general", default="", help="(30 Oct) only this general's games, by the index's name (USA = vanilla)")
    t.add_argument("--legacy-units", action="store_true", help="the old per-unit yes/no head (models before 28 Oct)")
    t.add_argument("--style", action="store_true", help="(v8) learn a style from other games' order logs (bot/style.py) "
                                                         "instead of a vector per named player; 5%% of players never trained on")
    t.add_argument("--z-drop", type=float, default=Z_DROP, help="share of games learned without their plan")
    t.add_argument("--hist-kept", action="store_true", help="(3 Nov parity fix) History counts/since/ltype over the label set "
                                                             "(kept rows), as the bot's own History in play; cfg hist=kept")
    t.add_argument("--z-keep", type=float, nargs=2, default=None, metavar=("BO", "CUM"),
                   help="(3 Nov) keep the build order and the cumulative statistic independently with these probabilities "
                        "(DI-star SL config: 0.8 0.5) instead of one --z-drop draw for both")
    t.add_argument("--refused-upgrades", action="store_true", help="(3 Nov) also leave out upgrade clicks the game refused "
                                                                    "(already researched or researching); cfg refused_upgrades")
    t.add_argument("--fixed-z", action="store_true",
                   help="(3 Nov) AlphaStar's z (Vinyals et al. 2019; docs/research/alphastar.md:17): the whole plan, the same "
                        "all game, no done pointer (Net plan_next=False: z_done is not an input, PlanState only logs). "
                        "Removes the pointer-freeze class of docs/REGRESSION_3NOV.md")
    t.add_argument("--plan-rule", default="prefix", choices=PLAN_RULES,
                   help="(3 Nov) the training z: prefix = every kept made order (models up to pass_18, plans.npz); net = plan_z, "
                        "the function plans_net.npz is built with (cancelled builds and refused upgrade clicks out), so each "
                        "game's training z equals its library row. net needs --fixed-z; play then hands it net plans")
    t.add_argument("--view-mask", action="store_true",
                   help="(3 Nov) the player's view (view_keep): drop the engine's memory rows of mobile things under fog, "
                        "renumber every row label, leave out labels on a dropped row; cfg view_mask, Policy views play the same way")
    t.add_argument("--btn", action="store_true",
                   help="(3 Nov) the engine's button state as an input (npz btn_*, exe e1x with WARROOM_BUTTON_STATE=1): one-hot "
                        "per template / upgrade over buttons.STATES into glob_in (AlphaStar's available_actions); cfg btn")
    t.add_argument("--hist-split", action="store_true",
                   help="(it10 split) production choice (queue_unit / queue_upgrade / buy_science logits, template, upgrade) read from a "
                        "second pass with prev, ltype, gap, since blanked; the trunk and every other head frozen (bit-identical to the parent "
                        "outside production); needs --init from a history model; cfg hist_split")
    t.add_argument("--hist-split-enc", action="store_true",
                   help="(split2) with --hist-split: the blanked pass runs through a trainable copy of the trunk (initialised from the "
                        "parent) instead of the frozen trunk; the real pass and its heads stay frozen and bit-identical; cfg hist_split_enc")
    t.add_argument("--angle-loc", action="store_true",
                   help="(4 Nov) a construct's rotation drawn after its click and reading the click (the AlphaStar order: each "
                        "head reads the embedding of the earlier choices); cfg angle_loc. bot/angle_tune.py adds it to a "
                        "trained model by tuning the rotation head alone")
    t.add_argument("--stage", type=int, choices=(1, 2, 3), default=None,
                   help="(3 Nov) with a DATA_MANIFEST, bot.dataset STAGES: 1 = low-economy maps, USA seats; 2 = CXN family "
                        "USA v USA (--init stage 1); 3 = CXN 3 oils, good players' seats, wins and losses, a short "
                        "fine-tune of the stage-2 model: --init it, the same net flags, a low --lr (1e-5 published); "
                        "--won-only is optional. Required with a manifest (and --stream)")
    t.add_argument("--v3", action="store_true", help="29 Oct: the full screen (obs v3), map, start money and the plan")
    t.add_argument("--memory", action="store_true", help="29 Oct: the memory core, trained on whole games in order")
    t.add_argument("--events", action="store_true", help="29 Oct, view v4: what the player was told (announcer, radar)")
    t.add_argument("--streams", type=int, default=16, help="with --memory: games learned side by side")
    t.add_argument("--seq", type=int, default=8, help="with --memory: decisions per game per step")
    t.add_argument("--min-free-mb", type=int, default=2500, help="a chunk starts loading only with this much memory free")
    t.add_argument("--max-commit", type=float, default=85.0, help="(5 Nov) and only while Windows commit charge is below this %% "
                                                                   "")
    t.add_argument("--recipe", action="store_true", help="Plan v2 P2: DI-star loss weights, TStarBot-X order weights, warm-up + decay that finishes")
    t.add_argument("--accum", type=int, default=1, help="steps of gradient added up per update (--streams x --seq x --accum = the batch)")
    t.add_argument("--warmup", type=float, default=0.2, help="with --recipe: share of the run warming up (DI-star: 20,000 of 100,000 steps; "
                                                              "AlphaStar Unplugged's fine-tune: 10^8 of 10^9 frames, 0.1)")
    t.add_argument("--ladder-every", type=int, default=0, help="every N passes keep pass_N.pt and play it on hosta (bot/auto_ladder.py)")
    t.add_argument("--keep-passes", action="store_true", help="keep pass_N.pt after every pass (no laddering): pick the pass by games later")
    t.add_argument("--resume", action="store_true", help="carry on from <out>/resume.pt, written after each pass with --recipe")
    # (v7, 4 Nov) the retrain's flags: every one is in the run's cfg (TRAIN_RECORD / INPUT_DEFS)
    t.add_argument("--no-lock", action="store_true", help="do not take C:\WarRoomBot\gpu_train.lock (tiny unit tests under 500 MB only)")
    t.add_argument("--device", default="cuda", choices=("cuda", "cpu"),
                   help="(v7) the streamed trainer's device: cpu for the hosts' smoke runs (no autocast, no pinned memory)")
    t.add_argument("--z-rep", default="fixed", choices=Z_REPS,
                   help="(v7) the plan's representation (Z_REPS): fixed = v6's z; alphastar = the first 20 units and buildings "
                        "+ the statistic, one joint drop (--z-drop 0.1, alphastar.md:17); v2 = Z_DIAGNOSIS's per-entry plan")
    t.add_argument("--spawn", action="store_true", help="(v7) where the player started as an input (glob_in and the map stem)")
    t.add_argument("--borrow-p", type=float, default=0.0,
                   help="(v7, z_rep v2) share of games trained with another game's plan of the same map and side (Z_DIAGNOSIS "
                        "L157-170: 0.25), from --plans-v7, its places mapped to this start (d4_pick)")
    t.add_argument("--done-jitter", type=float, default=0.0,
                   help="(v7, z_rep v2) share of decisions with 1-2 done flags flipped near the plan's pointer (Z_DIAGNOSIS: 0.1)")
    t.add_argument("--field-drop", type=float, default=0.0,
                   help="(v7, z_rep v2) per entry, drop its time, place and rotation each with this probability (Z_DIAGNOSIS: 0.2)")
    t.add_argument("--plans-v7", default="", help="(v7) the v7 plan library (python -m bot.imitate plans-v7): borrowed plans")
    t.add_argument("--type-loss", default="weighted", choices=TYPE_LOSSES,
                   help="(v7) weighted = TStarBot-X's per-type order weights (v6); plain = none: the loss is the data's own "
                        "distribution (Menon et al. 2021: no logit adjustment), what v7 trains with")
    t.add_argument("--units-loss", default=None, choices=UNITS_LOSSES,
                   help="(v7, with --recipe) the units head's loss alone (UNITS_LOSSES; default: stop with --type-loss plain, "
                        "end_x2 with weighted), for a one-variable ablation; recorded in cfg units_loss, and --stage 3 keeps "
                        "its parent's")
    t.add_argument("--seed", type=int, default=0,
                   help="(v7) training's seed: 0 = the fixed run every model before had; another value changes the init, the "
                        "data order and every training draw but not the held-out measurement's draws (a second seed is a "
                        "comparison's noise floor); recorded in cfg seed")
    t.add_argument("--player-cap", type=float, default=None,
                   help="(v7) no trained seat's player holds more than this share of the run's train files (T5's examples-"
                        "proportional mixing with a limit, Raffel et al. 2020 Sec. 3.5.2; DESIGN_NOTES 4 Nov ~05:30: 0.01 in "
                        "stages 1 and 2). None = the manifest's weights")
    t.add_argument("--max-minutes", type=float, default=0.0,
                   help="(4 Nov) wall-clock budget of the training loop: with --recipe the rate warms up and decays over the BUDGET (not the epochs), "
                        "the loop stops at the budget, last.pt is saved (no held-out pass) and the run ends. 0 = off")
    t.add_argument("--keep-every", type=int, default=1, help="(v7) with --keep-passes: keep every N-th pass and the last")
    t.add_argument("--top-cut", type=float, nargs=3, default=None, metavar=("RATING", "RD", "GAMES"),
                   help="(4 Nov, Q38: \"use a larger, looser set\") with --stage 3: stage 3's player cut for this "
                        "run (Glicko-2 rating >= RATING, rd < RD, >= GAMES games in skill.json, WARROOM_SKILL) instead of the "
                        "manifest's 1700 / 150 / 10; the manifest's split and stage-3 weight cap stay (dataset.top_cut_stage3). "
                        "Q38: 1600 200 5")
    t.add_argument("--train-probe", type=int, default=0,
                   help="(v7) also evaluate this many training files after each pass (train vs held-out per-head NLL)")
    t.add_argument("--hist-drop", type=float, default=0.0,
                   help="(5 Nov, fix D) blank each training decision's history inputs (previous order type and gap, each unit's "
                        "since/ltype) with this probability (HIST_DROP); cfg hist_drop. 0 = off")
    t.add_argument("--hist-drop-fields", default="all", choices=HIST_DROP_FIELD_CHOICES,
                   help="(it09) which history inputs --hist-drop blanks: all, or order (previous type and ltype; gap and since kept)")
    t.add_argument("--type-logit-adjust", default=None,
                   help="(it09) 'move=1.39[,type=v ...]': added to those type logits inside the type loss only (Menon et al. 2021)")
    t.add_argument("--wen-alpha", type=float, default=0.0,
                   help="(5 Nov) Wen et al. 2020's copycat fix (bot/wen_tca.py): the target-conditioned adversary's weight, in units "
                        "of the type head's loss weight; 0 = off. Needs --memory. Recorded in the checkpoint's wen_tca, not in cfg")
    t.add_argument("--wen-lr-d", type=float, default=4e-4, help="(Wen TCA) the adversary's Adam rate (paper App. 10.5.2: 2e-4 to 5e-4)")
    t.add_argument("--wen-noise", type=float, default=0.0,
                   help="(Wen TCA) std of the noise added to the adversary's input when it trains (Algorithm 1; paper: 1.5-2.0 or none)")
    t.add_argument("--wen-noise-scale", default="abs", choices=("abs", "std"),
                   help="(Wen TCA) --wen-noise as the std itself (abs), or as a multiple of each dimension's std of h_t (std: an "
                        "EMA of the micro-batches' variance)")
    t.add_argument("--snapshot-min", type=float, default=0.0,
                   help="(5 Nov) with --max-minutes: also keep last.pt as snap_<min>m_s<step>.pt at the first chunk end after every "
                        "this many minutes of the budget, for gates that run while training continues; 0 = off")
    t.add_argument("--wen-prev", default="type+item", choices=("type", "type+item", "type+item+delay"),
                   help="(Wen TCA) what the adversary predicts of the previous kept order: its type, or its type and item "
                        "(template, upgrade, power/science/slot/guard mode), or also its delay bin (the gap; D then also reads "
                        "the current order's delay bin: bot/wen_tca.py)")
    t.add_argument("--guard-arg", action="store_true",
                   help="(v7) a guard's mode as the arg head's label (GuardMode: 0 normal, 1 without pursuit, 2 flying units only), "
                        "drawn in play before the units, a limited mode only with a unit that has its button "
                        "(upgrade_rules.json guard_buttons); cfg guard_arg. Before it play always sent mode 0")
    args = ap.parse_args(argv)
    if args.cmd == "check-history":
        return 0 if check_history(args.data) else 1
    if args.cmd == "plans":
        ex = []
        if args.exclude_games:
            with open(args.exclude_games, encoding="utf-8") as f:
                j = json.load(f)
            ex = j.get("unverified", []) if isinstance(j, dict) else j
        print(plan_library(args.data, out=args.out, rule=args.rule, procs=args.procs, exclude=ex))
    if args.cmd == "plans-v7":
        ex = []
        if args.exclude_games:
            with open(args.exclude_games, encoding="utf-8") as f:
                j = json.load(f)
            ex = j.get("unverified", []) if isinstance(j, dict) else j
        t0 = time.time()
        print(plan_library_v7(args.data, out=args.out, procs=args.procs, exclude=ex))
        print(f"built in {time.time() - t0:.0f} s", flush=True)
    if args.cmd == "train":
        global HIST_KEPT, REFUSED_UPGRADES, PLAN_RULE, VIEW_MASK, BTN, Z_REP, GUARD_ARG
        check_v7(args)                                                 # (v7) the flags each plan representation takes
        # (3 Nov) "net" has no done pointer to train: --fixed-z; (v7) z_rep alphastar / v2 have none either
        check_plan_rule(args.plan_rule, plan_next=not args.fixed_z and args.z_rep == "fixed", z_rep=args.z_rep)
        check_stage(args)                                              # (3 Nov) stage 3 = the stage-2 model's fine-tune
        Z_REP = args.z_rep
        PLAN_RULE = args.plan_rule
        HIST_KEPT = bool(args.hist_kept)
        REFUSED_UPGRADES = bool(args.refused_upgrades)
        VIEW_MASK = bool(args.view_mask)
        BTN = bool(args.btn)
        GUARD_ARG = bool(args.guard_arg)
        train(args)


def set_data_flags(cfg: dict) -> None:
    """(3 Nov) A model's data definitions (its cfg, INPUT_DEFS) -> this module's flags, so a Data built next (an evaluation,
    a check) reads the files the way the model's training did: hist, plan_rule, refused_upgrades, view_mask, btn."""
    global HIST_KEPT, REFUSED_UPGRADES, PLAN_RULE, VIEW_MASK, BTN, Z_REP, GUARD_ARG
    HIST_KEPT = cfg.get("hist", "all") == "kept"
    PLAN_RULE = cfg.get("plan_rule", "prefix")
    REFUSED_UPGRADES = bool(cfg.get("refused_upgrades", False))
    VIEW_MASK = bool(cfg.get("view_mask", False))
    BTN = bool(cfg.get("btn", 0))
    Z_REP = cfg.get("z_rep") or "fixed"        # (v7) "v2": Data loads the per-entry plan fields (plan_v7)
    GUARD_ARG = bool(cfg.get("guard_arg", False))   # (v7) a guard row's arg label is its mode


if __name__ == "__main__":
    sys.exit(main())
