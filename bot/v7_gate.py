"""v7 acceptance gate (4 Nov): every error found in the v6 line, measured on a model, PASS/FAIL per item against the stage-3 pros.

    python -m bot.v7_gate --model C:\\WarRoomBot\\models\\v6_s3w_ang\\last.pt            # everything: play, post-process, measure, report, bats
    python -m bot.v7_gate --model M.pt --tree HEAD                                      # the same, every host running one commit's code (git archive)
    python -m bot.v7_gate --model M.pt --stage measure                                  # only (re)measure what was already pulled
    python -m bot.v7_gate --list                                                        # the item table (id, pro range, rule, source)
    python -m bot.v7_gate --power                                                       # delta and the games needed per item (80% power)
    python -m bot.v7_gate --model M.pt --extra "--top-p 0.9" --tag v7_topp              # a Policy flag A/B (passed to refusal_count as given)

The item table is docs/V7_GATE.md.  What runs where:
 * games (60 vs the game AI per rung, the refusal_count harness) on the hosts over ssh, /scratch only, nice 19, own display and wine prefix
   (tools/gate/host_gate.sh).  Never on the PC.  Every game plays with a plan (the standing rule: evals run with --plan), picked as refusal_count
   picks it from the model's library (imitate.play_library: plans_v7.npz for a v7 model, cfg z_rep alphastar or v2; plans.npz, with plans_net.npz
   for a net-rule model, otherwise); the gate pushes the three libraries md5-checked into the tag's folder on the hosts (a tag keeps the files
   it started with).  --no-plan plays without one: only for the plan-matters comparison and to reproduce the 4 Nov no-plan v6 baseline
   (gate/v6_tost).  Rungs in the ladder's order: easy, medium_nocheat+oil, hard_nocheat+oil; a rung is played only when the one before reached
   70% (time-out = loss), the others are reported NOT RUN (= FAIL).
 * --tree SHA: the commit's code (git archive, LF) in /scratch/user/gate/trees/<sha12> on every host: the games, the re-score and the take-over
   eval import it (GATE_TREE) and the hosts run its tools/gate scripts (host_gate.sh from the tree; rs_extract's engine extraction stays
   angplay2/tree's); the plan-matters eval here runs its local copy.  Without it the hosts' own trees and the working copy's tools/gate as
   before.  The tree, the libraries', tools' and model's md5s are recorded in gate_provenance.json and gate_result.json; a tag refuses to
   continue with another tree, plan setting, tools, library or model.
 * the games' replays are re-simulated by the engine on the hosts (tools/gate/edge_trace.py: tracks and orders; tools/gate/rs_extract.py: the same
   npz format as the pros' data; tools/gate/rs_score.py: the model's probability of every decision) so ONE metric code reads bot and pros.
 * measured here on the PC: per-game values for bot and for the 59 stage-3 pro seats (44 games, DATA_MANIFEST stage 3, split != unused),
   strict and lenient variants, a two-sample z-test (Welch for numbers, Agresti-Coull for shares).  An item PASSES only when both variants pass.
 * the pro-length take-over eval (bot.pro_length_eval, kept as it is) for the TOW / upgrade items; the plan-matters eval (tools/gate/zdiag_eval.py)
   on the PC GPU; the feature carry-over test (tests/test_feature_carryover.py).
 * the CRC-verified replay .bat files go to C:\\WarRoomBot\\watch\\<date> <tag> gate\\ and the folder is opened.
"""
from __future__ import annotations

import argparse
import datetime
import glob
import gzip
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bot import adj_rows as ADJR, jobs, replay_guard  # noqa: E402
TOOLS = os.path.join(ROOT, "tools", "gate")
WRB = os.environ.get("WARROOM_BOT_DIR", r"C:\WarRoomBot")
DATA = os.path.join(WRB, "data", "x_stage1_e1x")
NPZ_PRO = os.path.join(DATA, "out")
TEMPLATES = os.path.join(DATA, "bundle", "vocab", "templates.json")
REF = os.path.join(WRB, "gate", "pro_ref")                  # pro traces (edge_trace JSON) + cached reference
TRAINER = os.path.join(WRB, "Trainer")
MAP = "!1v1 cxn 3 oils"
FPS = 60
HOSTS_DEFAULT = "hostc,hostd,hosta,hostb"
# games at once per host (the Wine server limit is 88 games; host_gate.sh keeps <= 40) and processes in the post step; games are split in proportion to the slots
HOST_PAR = {"hosta": 32, "hostb": 20, "hostc": 11, "hostd": 11}
HOST_POST = {"hosta": 12, "hostb": 8, "hostc": 3, "hostd": 3}
LADDER_GAMES = 60          # the ladder rule (70% over 60 games); the first rung is played to the planned n for the share items, the later rungs to 60
USER = "user"
HG = "/scratch/user/gate/tools/host_gate.sh"
HOME_GATE = "/scratch/user/gate"
LADDER = ["easy", "medium_nocheat+oil", "hard_nocheat+oil"]
WIN_RULE = 0.70
PL_HOST = "hostb"      # holds a copy of /scratch/user/pld (src, npz, cache, tree, index.json); idle machine with 32 threads (hostc, hostd have it too)
VERIFY_HOST = "hostb"  # CRC check of the bat replays
TREES = f"{HOME_GATE}/trees"                     # --tree: one commit's code per directory, <sha12>
TREE_PATHS = ("bot", "warroom", "tools", "tests")   # what the hosts import (bot.refusal_count, bot.pro_length_eval, rs_score's bot.imitate)
TREE_KEY = ("bot/imitate.py", "bot/refusal_count.py", "bot/pro_length_eval.py", "bot/takeover_rl.py", "warroom/trainer.py")
HOST_PY = "/scratch/user/venv/bin/python3"
GATE_TOOLS = ("host_gate.sh", "edge_trace.py", "edgetr_run.sh", "rs_env.sh", "rs_extract.py", "rs_score.py", "pro_length_run.sh")   # tools/gate -> HOME_GATE/tools
# (4 Nov) tools/gate files of later commits (the self-contained post step runs them): pushed and md5-checked when the tools have them, so an
# older --tree (its post reads the folders made by hand on hostc and hostd: edgetr/, statcheck/rs) is still a tree the gate runs
LATER_TOOLS = ("mk_engine.sh", "post_verdict.py", "task_gate.sh", "sidecar_guard.py")
COUNT = "scored.count.json"     # rs_score.py's count of its rows (rs/scored.jsonl), written after its own check that every kept decision has one
# the plan libraries play draws from (imitate.PLANS, PLANS_NET, PLANS_V7: the same environment variables and defaults), pushed to HOME_GATE/<tag>/plans
PLAN_LIBS = {"plans.npz": ("WARROOM_PLANS", os.path.join(WRB, "models", "plans.npz")),
             "plans_net.npz": ("WARROOM_PLANS_NET", os.path.join(WRB, "models", "plans_net.npz")),
             "plans_v7.npz": ("WARROOM_PLANS_V7", os.path.join(WRB, "models", "plans_v7.npz"))}
GPU_PY = os.path.join(WRB, "venv", "Scripts", "python.exe")   # torch with CUDA (the system python has the CPU build)
if not os.path.isfile(GPU_PY):
    GPU_PY = sys.executable


def pc_gpu_free() -> bool:
    """the PC GPU runs our jobs only while GeneralsOnline is closed (bot.ladder.user_playing: the user's game, EAC)."""
    from bot.ladder import user_playing
    return not user_playing()


PRODUCER_MIN_COST = {"Barracks": 225.0, "WarFactory": 700.0}   # cheapest unit of the producer (BOT_VS_PROS_4NOV idle-production model: Ranger, cheapest War Factory unit)
RALLY_RADIUS = 0.04                                              # map fraction: a Ranger this close to a rally point stands "at" it


def log(*a):
    from bot import dispatch as _D
    f = getattr(_D.CTX, "log", None)            # under the dispatch daemon every job thread has its own log
    if f:
        f(time.strftime("%H:%M:%S"), *a)
    else:
        print(time.strftime("%H:%M:%S"), *a, flush=True)


def _git(*args, check=False, timeout=120):
    """git for the gate: never waits on a console or a lock.  (5 Nov) in the detached dispatch daemon `git rev-parse HEAD` and `git status` hung for 13+ min
    (two jobs, 4 processes), so both jobs sat in pre-flight with 0 tasks; stdin is closed, optional locks off, and a hang ends in an error after `timeout`."""
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0", GIT_TERMINAL_PROMPT="0")
    return subprocess.run(["git", "-C", ROOT, "-c", "core.fsmonitor=false", *args], capture_output=True, text=True, check=check, timeout=timeout,
                          stdin=subprocess.DEVNULL, env=env, creationflags=(0x08000000 if os.name == "nt" else 0))


# Pushes are content-addressed (5 Nov: 4 jobs on one tree and 2 models sat 150-170 s in setup behind one global lock, each re-pushing the same tree and model):
# a lock per thing pushed (tree sha, the shared tools dir), and a (host, tree sha) / (host, model md5) that is already verified is not pushed again.
_KEYLOCKS, _KEYLOCKS_GUARD = {}, threading.Lock()
PUSHED = {}                    # ("tree", host, sha12) -> time verified in this process;  ttl PUSHED_TTL
PUSHED_TTL = 1800
BUILT = {}                     # tree spec -> build_tree result


def keylock(*key):
    with _KEYLOCKS_GUARD:
        return _KEYLOCKS.setdefault(key, threading.RLock())


def pushed_recently(*key):
    t = PUSHED.get(key)
    return t is not None and time.time() - t < PUSHED_TTL


# ===================================================================================================== statistics

def z_two(a, b, kind):
    """z of (mean a - mean b): Welch for kind 'num', Agresti-Coull for 'bin' (shares as 0/1 values)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if kind == "bin":
        pa, pb = (a.sum() + 2) / (len(a) + 4), (b.sum() + 2) / (len(b) + 4)
        se = math.sqrt(pa * (1 - pa) / (len(a) + 4) + pb * (1 - pb) / (len(b) + 4))
        return (pa - pb) / se if se > 0 else 0.0
    se = math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)) if len(a) > 1 and len(b) > 1 else 0.0
    return (a.mean() - b.mean()) / se if se > 0 else (0.0 if a.mean() == b.mean() else math.copysign(9.99, a.mean() - b.mean()))


def ci(v, kind):
    v = np.asarray(v, float)
    if not len(v):
        return (float("nan"), float("nan"))
    if kind == "bin":
        p = (v.sum() + 2) / (len(v) + 4)
        h = 1.96 * math.sqrt(p * (1 - p) / (len(v) + 4))
        return (max(0.0, p - h), min(1.0, p + h))
    h = 1.96 * v.std(ddof=1) / math.sqrt(len(v)) if len(v) > 1 else float("nan")
    return (v.mean() - h, v.mean() + h)


MIN_N = 15

# ---- equivalence testing (TOST, Schuirmann 1987): an item passes only if the 90% CI of (bot - pros) lies inside the margin delta.
# 90% two-sided CI = two one-sided tests at alpha 0.05.  'two' items need the whole CI inside (-delta, +delta); 'max' items (the error is the bot being
# ABOVE the pros) need the upper bound < +delta; 'min' items need the lower bound > -delta.  The bot being better than the pros on a one-sided
# item (fewer repeat orders, less idle production) is not an error and is not penalised.  delta and the games needed: docs/V7_GATE.md.
ALPHA_ONE = 0.05
Z_ALPHA = 1.6449
Z_POWER_ONE = 0.8416        # one-sided test, 80% power
Z_POWER_TOST = 1.2816       # two one-sided tests at true difference 0: power = 2*Phi(delta/se - Z_ALPHA) - 1 = 0.8
SHARE_FLOOR = 0.05          # a share cannot be certified closer than 1 game in 20
SPLIT_REPS = 4000
N_CAP_GAMES = 200           # games per model the gate is willing to play for the share items; items that would need more get a wider delta
PL_DELTA = 0.40             # take-over items: only 12-14 pro games survive to t, delta is set by that (see V7_GATE.md)
PL_PRO_N = 12
# degenerate pro spread (all zeros): practical tolerance and design sd, absolute
ABS_FLOOR = {"units_outside": 0.10, "chinook_edge": 0.005, "humvee_edge": 0.003, "dozers_by5": 0.05, "rot_facing_L": 0.02, "rot_facing_R": 0.02}
SD_FLOOR = {"units_outside": 0.22}
# share of the bot's games that give a value for the item (v6 gate run, 60 games; windows are survival-conditioned: 5 min 0.70, 8 min 0.55)
RETENTION = {"dozers_by5": 0.7, "powerplants_by5": 0.7, "sell_supply_late": 0.55, "sell_barracks": 0.75, "sell_warfactory": 0.75, "firebases3": 0.55,
             "barracks3_by5": 0.7, "repeat_orders": 0.75, "rangers_alive_10": 0.7, "airfield": 0.75, "avengers_per10": 0.7, "units_queued_per10": 0.7,
             "idle_production": 0.7, "rangers_at_rally": 0.7, "dozers_ge3_by3": 0.75, "dozers_ge4_by3": 0.75, "powerplants_ge2_by3": 0.75,
             "sell_supply_share": 0.75, "sell_supply_first": 0.52, "firebases3_by5": 0.7, "firebases3_whole": 0.7, "firebases3_per10": 0.7,
             "upgrades_per_game": 0.7, "enter_per10": 0.7, "evacuate_per10": 0.7, "guard_per10": 0.7, "stop_per10": 0.7, "move_per10": 0.7,
             "move_stopped_2s": 0.7, "decisions_per_min": 0.7, "idle_rangers": 0.7, "lowprob_picks": 0.75, "waypoint_per_game": 0.75,
             "guardpos_per_game": 0.75, "chinook_edge": 0.75, "humvee_edge": 0.57, "units_outside": 0.75, "chinook_recommand": 0.75,
             "rot_facing_L": 0.5, "rot_facing_R": 0.5, "rot_distance": 1.0}


def _tq(dof):
    try:
        from scipy import stats
        return float(stats.t.ppf(1 - ALPHA_ONE, max(dof, 1.0)))
    except Exception:
        return Z_ALPHA


def diff_ci90(bot, pro, kind):
    """-> (diff, lo, hi): 90% CI of mean(bot) - mean(pro).  Welch t for numbers, Agresti-Coull (+2/+4) for shares."""
    a, b = np.asarray(bot, float), np.asarray(pro, float)
    if kind == "bin":
        pa, pb = (a.sum() + 2) / (len(a) + 4), (b.sum() + 2) / (len(b) + 4)
        se = math.sqrt(pa * (1 - pa) / (len(a) + 4) + pb * (1 - pb) / (len(b) + 4))
        d, q = pa - pb, Z_ALPHA
    else:
        va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
        se = math.sqrt(va + vb)
        d = float(a.mean() - b.mean())
        q = _tq((va + vb) ** 2 / ((va ** 2 / (len(a) - 1) if va else 0) + (vb ** 2 / (len(b) - 1) if vb else 0)) if se > 0 else 1e9)
    return d, d - q * se, d + q * se


def split_spread(v, seed=0):
    """Pro seat-to-seat variation as a margin: the 90th percentile of |mean(half A) - mean(half B)| over random 50/50 splits of the pro seats
    (how far one random half of the pros is from the other half; about 0.43 pro SDs at 59 seats)."""
    v = np.asarray(v, float)
    rng = np.random.default_rng(seed)
    idx = rng.permuted(np.tile(np.arange(len(v)), (SPLIT_REPS, 1)), axis=1)
    h = len(v) // 2
    m = v[idx]
    return float(np.percentile(np.abs(m[:, :h].mean(1) - m[:, h:2 * h].mean(1)), 90))


def design_sd(v, kind, item):
    v = np.asarray(v, float)
    if kind == "bin":
        p = (v.sum() + 2) / (len(v) + 4)
        return math.sqrt(p * (1 - p))
    return max(float(v.std(ddof=1)), SD_FLOOR.get(item, 0.0))


def power_factor(direction):
    return Z_ALPHA + (Z_POWER_TOST if direction == "two" else Z_POWER_ONE)


def n_bot_needed(delta, sd, n_pro, direction):
    """bot seats for 80% power at true difference 0 (the bot has the pros' variance); inf if the pro n alone cannot reach it."""
    inv = (delta / (power_factor(direction) * sd)) ** 2 - 1.0 / n_pro if sd > 0 else 1.0
    return math.inf if inv <= 0 else 1.0 / inv


def item_delta(item, which, pro, kind, direction, n_cap=N_CAP_GAMES):
    """margin for one item/variant: nominal (pro split spread, practical floor) widened to what 80% power needs at n_cap games."""
    pro = np.asarray(pro, float)
    n = len(pro)
    sd = design_sd(pro, kind, item)
    floor = SHARE_FLOOR if kind == "bin" else max(ABS_FLOOR.get(item, 0.0), 0.05 * abs(float(pro.mean())))
    spread = split_spread(pro)
    nominal = max(spread, floor)
    ret = RETENTION.get(item, 0.7)
    feas = power_factor(direction) * sd * math.sqrt(1.0 / n + 1.0 / (n_cap * ret))
    delta = max(nominal, feas)
    need = n_bot_needed(delta, sd, n, direction)
    need_nom = n_bot_needed(nominal, sd, n, direction)
    return dict(delta=delta, nominal=nominal, spread=spread, floor=floor, sd=sd, n_pro=n, pro_ci_half=Z_ALPHA * sd / math.sqrt(n),
                pro_limited=Z_ALPHA * sd / math.sqrt(n) > nominal, widened=delta > nominal + 1e-12, n_bot=need, games=need / ret,
                n_bot_nominal=need_nom, games_nominal=need_nom / ret, retention=ret)


def design_table(ref, n_cap=N_CAP_GAMES):
    """{item: {'strict': item_delta, 'lenient': item_delta}} for every share/number item the pro reference has."""
    out = {}
    for it, spec in ITEMS.items():
        if spec["kind"] in ("num", "bin") and it in ref:
            out[it] = {w: item_delta(it, w, ref[it][w], spec["kind"], spec["d"], n_cap) for w in ("strict", "lenient")}
    return out


def planned_games(ref, n_cap=N_CAP_GAMES, step=10):
    """games per model so that every share/number item has 80% power for its delta (rounded up to a multiple of step)."""
    t = design_table(ref, n_cap)
    g = max(max(v["games"] for v in e.values()) for e in t.values()) - 1e-6
    return int(math.ceil(g / step) * step), t


def judge(bot, pro, kind, direction, delta=None, min_n=None):
    """TOST verdict -> dict(verdict, n, mean, ci, pro_mean, pro_ci, diff, ci90, delta).  direction: 'max' = the error is too much (pass when the 90% CI
    upper bound of bot - pros is under +delta), 'min' = too little (lower bound over -delta), 'two' = whole CI inside +-delta."""
    r = {"n_bot": len(bot), "n_pro": len(pro)}
    mn = min_n or MIN_N
    if len(bot) < mn or len(pro) < mn:
        r.update(verdict="FAIL", why=f"n={len(bot)} bot / {len(pro)} pro games (< {mn}): not certifiable")
        if len(bot):
            r.update(mean=float(np.mean(bot)), ci=ci(bot, kind))
        return r
    d, lo, hi = diff_ci90(bot, pro, kind)
    ok = (hi < delta) if direction == "max" else (lo > -delta) if direction == "min" else (lo > -delta and hi < delta)
    r.update(verdict="PASS" if ok else "FAIL", z=round(z_two(bot, pro, kind), 2), diff=d, ci90=(lo, hi), delta=delta, mean=float(np.mean(bot)), ci=ci(bot, kind),
             pro_mean=float(np.mean(pro)), pro_ci=ci(pro, kind), pro_p5_p95=[float(np.percentile(pro, 5)), float(np.percentile(pro, 95))])
    return r


# ===================================================================================================== items (the table)
# id -> title, kind, direction, strict def, lenient def, source (where the error / the pro number comes from)

ITEMS = {
    "dozers_by5": dict(t="Dozers: made by 5:00", kind="num", d="max", src="BOT_VS_PROS_4NOV (bot builds 4 dozers; pros 1-2)",
                       strict="most own Dozers alive in any snapshot up to 5:00", lenient="Dozer queue orders up to 5:00"),
    "powerplants_by5": dict(t="Power Plants by 5:00", kind="num", d="two", src="BOT_VS_PROS_4NOV (bot 2 plants)",
                            strict="most own Power Plants in a snapshot up to 5:00", lenient="Power Plant construct orders up to 5:00"),
    "sell_supply_late": dict(t="Supply Center sold at or after 8:00 (share of games)", kind="bin", d="two", src="BOT_VS_PROS_4NOV / sell_study",
                             strict="a sell order after which an own Supply Center is gone within 15 s", lenient="any Supply Center sell order"),
    "sell_barracks": dict(t="Barracks sold (share of games)", kind="bin", d="two", src="BOT_VS_PROS_4NOV (pros 15% of games)",
                          strict="a sell order after which an own Barracks is gone within 15 s", lenient="any Barracks sell order"),
    "sell_warfactory": dict(t="War Factory sold (share of games)", kind="bin", d="two", src="BOT_VS_PROS_4NOV",
                            strict="a sell order after which an own War Factory is gone within 15 s", lenient="any War Factory sell order"),
    "firebases3": dict(t="3+ Fire Bases by 8:00 (share of games)", kind="bin", d="max", src="BOT_VS_PROS_4NOV",
                       strict="3 or more own Fire Bases in a snapshot up to 8:00", lenient="3 or more Fire Base construct orders up to 8:00"),
    "barracks3_by5": dict(t="3+ Barracks by 5:00 (share of games)", kind="bin", d="max", src="BOT_VS_PROS_4NOV / Z_DIAGNOSIS_4NOV",
                          strict="3 or more own Barracks in a snapshot up to 5:00", lenient="3 or more Barracks construct orders up to 5:00"),
    "repeat_orders": dict(t="Repeat orders (share of orders that repeat the previous identical order within 1 s)", kind="num", d="max",
                          src="BOT_VS_PROS_4NOV / the fix list repeat collapse (imitate.repeat_rows; pros ~19.9% of kept orders; bot 54%)",
                          strict="repeat_rows share of ALL orders", lenient="repeat_rows share of the idempotent orders (move, stop, attack, enter...)"),
    "rangers_alive_10": dict(t="Rangers alive at 10:00", kind="num", d="max", src="BOT_VS_PROS_4NOV (bot 5.3-6.1, pros stage 3 2.9)",
                             strict="own Rangers outside any vehicle or building, last snapshot up to 10:00", lenient="all own Rangers, same snapshot"),
    "airfield": dict(t="Airfield built (share of games)", kind="bin", d="max", src="BOT_VS_PROS_4NOV",
                     strict="an own Airfield in a snapshot", lenient="an Airfield construct order"),
    "avengers_per10": dict(t="Avengers queued per 10 min of game time", kind="num", d="min", src="BOT_VS_PROS_4NOV (pros stage 3 1.1 per 10 min, bot 0.1-0.2)",
                           strict="queue_unit minus cancel_unit for an Avenger, per 10 min of the game", lenient="queue_unit orders for an Avenger, per 10 min"),
    "units_queued_per10": dict(t="Units queued per 10 min (all, net of cancels)", kind="num", d="min", src="BOT_VS_PROS_4NOV (pros stage 3 41.3, bot 27.7)",
                               strict="queue_unit minus cancel_unit, per 10 min of the game", lenient="queue_unit orders per 10 min"),
    "idle_production": dict(t="Idle production: share of producer time with an empty queue and cash for the cheapest unit (first 10 min)", kind="num", d="max",
                            src="BOT_VS_PROS_4NOV idle-production model (pros st3 Barracks 74% of gaps idle, War Factory 58%); here time-weighted per game",
                            strict="Barracks + War Factory, from each building's first order, queue_n = 0 and money >= 225 / 700",
                            lenient="Barracks only"),
    "rangers_at_rally": dict(t="Rangers left standing at a rally point (idle, outside vehicles, within 0.04 of a production building's rally point; first 10 min)",
                             kind="num", d="max", src="BOT_VS_PROS_4NOV (Rangers pile up: 5.3 alive at 10 min against 2.9)",
                             strict="most at once in a decision row", lenient="mean over the decision rows"),
    "dozers_ge3_by3": dict(t="Dozers built by 3:00 (incl. the start Dozer): share of games with >= 3", kind="bin", d="max", src="BOT_VS_PROS_4NOV (pros stage 3 7%, bot 22%)",
                           strict="most own Dozers alive in a snapshot up to 3:00 >= 3", lenient="1 + Dozer queue orders net of cancels up to 3:00 >= 3"),
    "dozers_ge4_by3": dict(t="Dozers built by 3:00 (incl. the start Dozer): share of games with >= 4", kind="bin", d="max", src="BOT_VS_PROS_4NOV (pros stage 3 2%, bot 12%)",
                           strict="most own Dozers alive in a snapshot up to 3:00 >= 4", lenient="1 + Dozer queue orders net of cancels up to 3:00 >= 4"),
    "powerplants_ge2_by3": dict(t="Power Plants by 3:00: share of games with >= 2", kind="bin", d="min", src="BOT_VS_PROS_4NOV (pros stage 3 12%, bot 3%)",
                                strict="most own Power Plants in a snapshot up to 3:00 >= 2", lenient="Power Plant construct orders up to 3:00 >= 2"),
    "sell_supply_share": dict(t="Supply Center sold (share of games, any time)", kind="bin", d="two", src="BOT_VS_PROS_4NOV (pros stage 3 37%, bot 33%)",
                              strict="a sell order after which an own Supply Center is gone within 15 s", lenient="any Supply Center sell order"),
    "sell_supply_first": dict(t="Supply Center: time of the first sale (s, games that sold one)", kind="num", d="max", src="BOT_VS_PROS_4NOV (pros median 110 s, bot 228 s)",
                              strict="first effective sell order", lenient="first sell order"),
    "firebases3_by5": dict(t="3+ Fire Bases by 5:00 (share of games)", kind="bin", d="max", src="BOT_VS_PROS_4NOV (pros stage 3 4%, bot 7-8%)",
                           strict="3 or more own Fire Bases in a snapshot up to 5:00", lenient="3 or more Fire Base construct orders up to 5:00"),
    "firebases3_whole": dict(t="3+ Fire Bases over the whole game (share of games)", kind="bin", d="max", src="BOT_VS_PROS_4NOV (pros stage 3 5%, bot 18%)",
                             strict="3 or more own Fire Bases in a snapshot at any time", lenient="3 or more Fire Base construct orders"),
    "firebases3_per10": dict(t="Fire Bases at 3+ per 10 min of game time (share of games), so long games are not excused", kind="bin", d="max",
                             src="operator 4 Nov (longer games must not be excused); BOT_VS_PROS_4NOV whole-game counts are biased up for the bot",
                             strict="most own Fire Bases in a snapshot x 600 / game length >= 3", lenient="Fire Base construct orders x 600 / game length >= 3"),
    "upgrades_per_game": dict(t="Upgrade orders in the first 10 min (all upgrades)", kind="num", d="two", src="TOW_EDGE_4NOV",
                              strict="queue_upgrade orders minus cancel_upgrade orders", lenient="queue_upgrade orders"),
    "enter_per10": dict(t="Enter orders per 10 min", kind="num", d="max", src="BOT_VS_PROS_4NOV (enter/evacuate spam)",
                        strict="enter orders more than 1 s after the previous enter", lenient="all enter orders"),
    "evacuate_per10": dict(t="Evacuate orders per 10 min", kind="num", d="max", src="BOT_VS_PROS_4NOV",
                           strict="evacuate orders more than 1 s after the previous evacuate", lenient="all evacuate orders"),
    "guard_per10": dict(t="Guard orders per 10 min", kind="num", d="max", src="BOT_VS_PROS_4NOV (bot 128, pros 3)",
                        strict="guard_position orders", lenient="guard_position + guard_object orders"),
    "stop_per10": dict(t="Stop orders per 10 min", kind="num", d="max", src="BOT_VS_PROS_4NOV (bot 36, pros 4.5)",
                       strict="stop orders more than 1 s after the previous stop", lenient="all stop orders"),
    "move_per10": dict(t="Move orders per 10 min", kind="num", d="two", src="BOT_VS_PROS_4NOV",
                       strict="move orders more than 1 s after the previous move", lenient="all move orders"),
    "move_stopped_2s": dict(t="Moves stopped within 2 s (share of moves)", kind="num", d="max", src="BOT_VS_PROS_4NOV (bot 20.8%, pros 2.4%)",
                            strict="a stop within 2 s that covers half or more of the move's units", lenient="a stop within 2 s that shares any unit"),
    "decisions_per_min": dict(t="Orders per minute", kind="num", d="two", src="BOT_VS_PROS_4NOV (bot 1.68x the pros)",
                              strict="all rows except noop", lenient="all rows"),
    "idle_rangers": dict(t="Idle Rangers piling up (most at once, first 10 min)", kind="num", d="max", src="BOT_VS_PROS_4NOV",
                         strict="most own idle Rangers outside any vehicle or building in a snapshot", lenient="most own idle Rangers in a snapshot"),
    "lowprob_picks": dict(t="Low-probability picks (P < 0.10) of sells and 2nd+ production buildings, per game", kind="num", d="max",
                          src="BOT_VS_PROS_4NOV (rs_score / rs_agg); bound = the pros' own count of those orders per game",
                          strict="P < 0.10 at either temperature (0.8 play, 1.0)", lenient="P < 0.10 at both temperatures"),
    "waypoint_per_game": dict(t="Waypoint orders per game", kind="num", d="max", src="EDGE_TRACE_4NOV (pros 0.7, bot 7.9)",
                              strict="waypoint orders", lenient="waypoint orders"),
    "guardpos_per_game": dict(t="guard_position orders per game", kind="num", d="max", src="EDGE_TRACE_4NOV (pros 7, bot 276)",
                              strict="guard_position orders applied to a unit", lenient="all guard_position orders"),
    "chinook_edge": dict(t="Chinook seconds within 0.03 of the border (share)", kind="num", d="max", src="EDGE_TRACE_4NOV (pros 1.9%)",
                         strict="samples not loaded or inside anything", lenient="all samples"),
    "humvee_edge": dict(t="Humvee seconds within 0.03 of the border (share)", kind="num", d="max", src="EDGE_TRACE_4NOV (pros 0.0%)",
                        strict="samples not loaded or inside anything", lenient="all samples"),
    "units_outside": dict(t="Chinooks/Humvees resting outside the playable area (per game)", kind="num", d="max", src="EDGE_TRACE_4NOV (pros 0 of 218)",
                          strict="units with 5 or more still, idle samples outside [0,1]", lenient="units with any sample outside [0,1]"),
    "chinook_recommand": dict(t="Chinook re-command (orders within 5 s of the previous order to it)", kind="num", d="max", src="BOT_VS_PROS_4NOV / EDGE_TRACE_4NOV",
                              strict="within 2 s", lenient="within 5 s"),
    "rot_facing_L": dict(t="Rotation facing the enemy, left base (share of constructs within 90 deg of the enemy direction)", kind="num", d="min",
                         src="DESIGN_NOTES 4 Nov, angle_tune.replays (pros L 0.93, v6_s3w_ang 0.81 -> 0.93; the user flagged War Factories facing away on the left)",
                         strict="angle_tune's definition: front = local +x, |angle - direction from the building to the enemy start| < 90 deg, per seat on the left base",
                         lenient="same"),
    "rot_facing_R": dict(t="Rotation facing the enemy, right base (share of constructs within 90 deg)", kind="num", d="min",
                         src="DESIGN_NOTES 4 Nov (pros R 0.34: right-base pros leave Power Plants, Supply Drop Zones, Strategy Center, Patriots at the default -45)",
                         strict="same, right base", lenient="same"),
    "rot_distance": dict(t="Rotation distance to the enemy direction (mean abs deg)", kind="num", d="max", src="DESIGN_NOTES 4 Nov",
                         strict="median per game", lenient="mean per game"),
    "tow_11": dict(t="TOW ordered by 11 min (games still running, take-over at 10 min)", kind="bin", d="two", src="TOW_EDGE_4NOV; bot.pro_length_eval",
                   strict="not cancelled", lenient="any order"),
    "tow_13": dict(t="TOW ordered by 13 min", kind="bin", d="two", src="TOW_EDGE_4NOV; bot.pro_length_eval", strict="not cancelled", lenient="any order"),
    "tow_15": dict(t="TOW ordered by 15 min", kind="bin", d="two", src="TOW_EDGE_4NOV; bot.pro_length_eval", strict="not cancelled", lenient="any order"),
    "upg_radar_13": dict(t="Radar upgrade ordered by 13 min (every bot game orders some upgrade, so 'any' cannot tell; Radar: pros 0%, bot 55% in the smoke run)",
                         kind="bin", d="two", src="TOW_EDGE_4NOV; bot.pro_length_eval", strict="not cancelled", lenient="any order"),
    "timeouts": dict(t="Time-outs (any time-out is a failure)", kind="count", d="max", src="user rule 31 Oct: draw/time-out = -1", strict="0 of N", lenient="0 of N"),
    "win_easy": dict(t="Win rate v Easy (60 games, 70%)", kind="count", d="min", src="ladder rule", strict="wins/60 >= 70%", lenient="wins/60 >= 70%"),
    "win_medium": dict(t="Win rate v Medium (60 games, 70%), played when Easy passed", kind="count", d="min", src="ladder rule", strict="wins/60 >= 70%", lenient="wins/60 >= 70%"),
    "win_hard": dict(t="Win rate v Hard (60 games, 70%), played when Medium passed", kind="count", d="min", src="ladder rule", strict="wins/60 >= 70%", lenient="wins/60 >= 70%"),
    "plan_matters": dict(t="Next-build accuracy: own plan v shuffled plan v no plan", kind="special", d="min", src="Z_DIAGNOSIS_4NOV (pass_18 99.3/48.9/65.3)",
                         strict="own top-1 >= 0.90, own-off >= 0.10 and own-shuffled >= 0.20 (game-bootstrap lower bounds > 0)", lenient="own-off and own-shuffled > 0 (bootstrap lower bound)"),
    "feature_carryover": dict(t="Feature carry-over guard", kind="special", d="min", src="FEATURE_CARRYOVER_4NOV", strict="0 FAIL lines", lenient="0 FAIL lines"),
}


# ===================================================================================================== game metrics from npz

def vocab():
    return [r[0] for r in json.load(open(TEMPLATES, encoding="utf-8"))]


def _lut(names, *keys, bad=("Dead", "Hulk", "CINE", "Turret")):
    a = np.zeros(len(names) + 1, bool)
    for i, n in enumerate(names):
        if any(k in n for k in keys) and not any(b in n for b in bad):
            a[i] = True
    return a                                             # index -1 (unknown) lands on the last, False cell


class NpzGame:
    """One seat's decision stream in the pros' npz format (pro data or an engine re-simulated bot replay)."""

    def __init__(self, path, names, dur=None):
        from bot import obs_spec as S
        self.S = S
        E = S.ENTITY.index
        self.path = path
        z = np.load(path)
        self.t = z["frame"].astype(np.int64) / FPS
        self.typ = [S.ORDERS[int(v)] for v in z["type"]]
        self.tm = z["tmpl"].astype(int)
        self.units_idx = z["units"]
        self.x, self.y = z["x"], z["y"]
        self.n = len(self.t)
        n_ent = z["ent_n"].astype(int)
        self.off = np.cumsum(n_ent) - n_ent
        self.n_ent = n_ent
        ent, et = z["ent"].astype(np.float32), z["ent_tmpl"].astype(int)
        self.ids = z["ids"]
        row = np.repeat(np.arange(self.n), n_ent)
        own = np.rint(ent[:, E("relation")]) == 0
        alive = ent[:, E("ghost")] < 0.5
        self.own = own & alive
        self.row = row
        self.et = np.where((et >= 0) & (et < len(names)), et, len(names))
        self.struct = ent[:, E("structure")] > 0.5
        self.idle = ent[:, E("idle")] > 0.5
        self.contained = ent[:, E("contained")] > 0.5
        self.names = names
        self.ent, self.E = ent, E
        self.money = z["scalars"][:, S.SCALAR.index("money")].astype(float)
        self.dur = float(dur) if dur else float(self.t[-1])
        self.dur = max(self.dur, float(self.t[-1]))
        self.tmpl_name = [names[i] if 0 <= i < len(names) else "" for i in self.tm]
        self._c = {}

    def count(self, *keys, idle=False, free=False):
        """own entities per row whose template contains a key (and are idle / not contained)."""
        k = (keys, idle, free)
        if k not in self._c:
            m = self.own & _lut(self.names, *keys)[self.et]
            if idle:
                m &= self.idle
            if free:
                m &= ~self.contained
            self._c[k] = np.bincount(self.row[m], minlength=self.n)
        return self._c[k]

    def rows(self, typ, key=None):
        return [i for i in range(self.n) if self.typ[i] == typ and (key is None or key in self.tmpl_name[i])]

    def peak(self, c, tmax):
        m = self.t <= tmax
        return float(c[m].max()) if m.any() else 0.0

    def queued(self, key, tmax=1e9):
        """unit queue orders for a template key up to tmax, net of the cancels (BOT_VS_PROS_4NOV: 'units net of cancels')."""
        q = sum(1 for i in self.rows("queue_unit", key) if self.t[i] <= tmax)
        c = sum(1 for i in self.rows("cancel_unit", key) if self.t[i] <= tmax)
        return max(0, q - c)

    def idle_production(self, tmax=600.0, only=None, cheapest=PRODUCER_MIN_COST, dt_cap=10.0):
        """(seconds a producer stood with an empty queue and the cash for its cheapest unit, producer seconds), from the producer's first order
        to tmax.  Rows are decision rows; each is weighted by the time to the next row (capped), the cash is the money at that row (BOT_VS_PROS_4NOV model)."""
        E = self.E
        idle_s = tot_s = 0.0
        dt = np.minimum(np.diff(np.append(self.t, self.t[-1] + dt_cap)), dt_cap)
        for key, cost in cheapest.items():
            if only and key not in only:
                continue
            m = self.own & _lut(self.names, key)[self.et] & self.struct
            idx = np.nonzero(m)[0]
            first = {}
            for e in idx:
                r = int(self.row[e])
                if self.t[r] > tmax:
                    continue
                bid = int(self.ids[e])
                qn = self.ent[e, E("queue_n")]
                if bid not in first:
                    if qn > 0:
                        first[bid] = r
                    else:
                        continue
                w = float(dt[r])
                tot_s += w
                if qn <= 0 and self.money[r] >= cost:
                    idle_s += w
        return idle_s, tot_s

    def rangers_at_rally(self, tmax=600.0, radius=RALLY_RADIUS):
        """per decision row up to tmax: the own idle Rangers outside any vehicle or building that stand within `radius` (map fraction) of
        one of the own production buildings' rally points."""
        E = self.E
        free = self.own & _lut(self.names, "InfantryRanger")[self.et] & self.idle & ~self.contained
        rally = self.own & self.struct & (self.ent[:, E("rally")] > 0.5)
        out = np.zeros(self.n)
        for r in range(self.n):
            if self.t[r] > tmax:
                break
            a = slice(self.off[r], self.off[r] + self.n_ent[r])
            f, ry = free[a], rally[a]
            if f.any() and ry.any():
                p = self.ent[a][f][:, [E("x"), E("y")]]
                q = np.unique(self.ent[a][ry][:, [E("rally_x"), E("rally_y")]], axis=0)
                d = np.hypot(p[:, None, 0] - q[None, :, 0], p[:, None, 1] - q[None, :, 1]).min(1)
                out[r] = float((d < radius).sum())
        return out

    def unit_ids(self, i):
        u = self.units_idx[i]
        u = u[(u >= 0) & (u < self.n_ent[i])]
        return set(int(v) for v in self.ids[self.off[i] + u])


def sell_effective(g, key, i):
    """the sell at row i of an own `key` building took effect: its count drops within 15 s (snapshots after the order)."""
    c = g.count(key)
    j = i
    base = c[i]
    while j + 1 < g.n and g.t[j + 1] - g.t[i] <= 15:
        j += 1
        if c[j] < base:
            return True
    return False


def window_rate(times, dur, W=600.0):
    w = min(dur, W)
    return len([x for x in times if x <= w]) * W / w


def thin(times, gap=1.0):
    out, last = [], -1e9
    for x in sorted(times):
        if x - last > gap:
            out.append(x)
        last = x
    return out


def npz_metrics(g):
    """{item: (strict, lenient)} for one game; None for an item the game does not qualify for."""
    r = {}
    d = g.dur
    T = g.t

    def times(typ, key=None):
        return [float(T[i]) for i in g.rows(typ, key)]
    if d >= 300:
        r["dozers_by5"] = (g.peak(g.count("VehicleDozer"), 300), float(len([x for x in times("queue_unit", "VehicleDozer") if x <= 300])))
        r["powerplants_by5"] = (g.peak(g.count("PowerPlant"), 300), float(len([x for x in times("construct", "PowerPlant") if x <= 300])))
        r["barracks3_by5"] = (float(g.peak(g.count("Barracks"), 300) >= 3), float(len([x for x in times("construct", "Barracks") if x <= 300]) >= 3))
    if d >= 180:
        # the earlier doc's definitions (BOT_VS_PROS_4NOV): Dozers built by 3:00 incl. the start Dozer, share with >=3 and >=4 (pros stage 3 7% / 2%);
        # Power Plants by 3:00 share with >=2 (pros 12%)
        for n in (3, 4):
            r[f"dozers_ge{n}_by3"] = (float(g.peak(g.count("VehicleDozer"), 180) >= n), float(1 + g.queued("VehicleDozer", 180) >= n))
        r["powerplants_ge2_by3"] = (float(g.peak(g.count("PowerPlant"), 180) >= 2), float(len([x for x in times("construct", "PowerPlant") if x <= 180]) >= 2))
    if d >= 300:
        r["firebases3_by5"] = (float(g.peak(g.count("FireBase"), 300) >= 3), float(len([x for x in times("construct", "FireBase") if x <= 300]) >= 3))
        # whole game, and per 10 min of game time so that a long game is not excused
        fb_s, fb_l = g.peak(g.count("FireBase"), 1e9), float(len(times("construct", "FireBase")))
        r["firebases3_whole"] = (float(fb_s >= 3), float(fb_l >= 3))
        r["firebases3_per10"] = (float(fb_s * 600.0 / d >= 3), float(fb_l * 600.0 / d >= 3))
        r["units_queued_per10"] = (g.queued(None) * 600.0 / d, float(len(times("queue_unit"))) * 600.0 / d)
        r["avengers_per10"] = (g.queued("Avenger") * 600.0 / d, float(len(times("queue_unit", "Avenger"))) * 600.0 / d)
        iw, tw = g.idle_production(600.0)
        ib, tb = g.idle_production(600.0, only=("Barracks",))
        if tw >= 60 and tb >= 60:
            r["idle_production"] = (iw / tw, ib / tb)
        ra = g.rangers_at_rally(600.0)
        r["rangers_at_rally"] = (float(ra.max()) if len(ra) else 0.0, float(ra[g.t <= 600].mean()) if (g.t <= 600).any() else 0.0)
    if d >= 480:
        r["firebases3"] = (float(g.peak(g.count("FireBase"), 480) >= 3), float(len([x for x in times("construct", "FireBase") if x <= 480]) >= 3))
    # sells: by building type; the sold building is the unit of the order
    def sold(key, after=0.0):
        eff = any_ = 0
        for i in g.rows("sell"):
            if T[i] < after:
                continue
            u = g.units_idx[i]
            u = u[(u >= 0) & (u < g.n_ent[i])]
            nm = [g.names[g.et[g.off[i] + k]] if g.et[g.off[i] + k] < len(g.names) else "" for k in u]
            if any(key in n and "Dead" not in n for n in nm):
                any_ = 1
                if sell_effective(g, key, i):
                    eff = 1
        return float(eff), float(any_)
    r["sell_barracks"] = sold("Barracks")
    r["sell_warfactory"] = sold("WarFactory")
    if d >= 480:
        r["sell_supply_late"] = sold("SupplyCenter", 480.0)
    # the earlier doc's definitions: share of seats that sold a Supply Center at any time (pros stage 3 37%), and when the first sale was (pros median 110 s)
    r["sell_supply_share"] = sold("SupplyCenter")
    first_s = first_l = None
    for i in g.rows("sell"):
        u = g.units_idx[i]
        u = u[(u >= 0) & (u < g.n_ent[i])]
        if any("SupplyCenter" in g.names[g.et[g.off[i] + k]] and "Dead" not in g.names[g.et[g.off[i] + k]] for k in u if g.et[g.off[i] + k] < len(g.names)):
            first_l = first_l if first_l is not None else float(T[i])
            if first_s is None and sell_effective(g, "SupplyCenter", i):
                first_s = float(T[i])
    if first_s is not None and first_l is not None:
        r["sell_supply_first"] = (first_s, first_l)
    r["airfield"] = (float(g.peak(g.count("Airfield"), 1e9) >= 1), float(len(times("construct", "Airfield")) >= 1))
    if d >= 300:
        qu, cu = [x for x in times("queue_upgrade") if x <= 600], [x for x in times("cancel_upgrade") if x <= 600]
        r["upgrades_per_game"] = (float(max(0, len(qu) - len(cu))), float(len(qu)))
        r["enter_per10"] = (window_rate(thin(times("enter")), d), window_rate(times("enter"), d))
        r["evacuate_per10"] = (window_rate(thin(times("evacuate")), d), window_rate(times("evacuate"), d))
        r["guard_per10"] = (window_rate(times("guard_position"), d), window_rate(times("guard_position") + times("guard_object"), d))
        r["stop_per10"] = (window_rate(thin(times("stop")), d), window_rate(times("stop"), d))
        r["move_per10"] = (window_rate(thin(times("move")), d), window_rate(times("move"), d))
        w = d if d < 600 else 600
        nrows = int(np.sum(T <= w))
        nn = int(np.sum([(T[i] <= w) and g.typ[i] != "noop" for i in range(g.n)]))
        r["decisions_per_min"] = (nn / (w / 60), nrows / (w / 60))
        m = T <= 600
        r["idle_rangers"] = (g.peak(g.count("InfantryRanger", idle=True, free=True), 600), g.peak(g.count("InfantryRanger", idle=True), 600))
        mv = [i for i in g.rows("move") if T[i] <= 600]
        if len(mv) >= 10:
            stops = [(float(T[i]), g.unit_ids(i)) for i in g.rows("stop")]
            hs = hl = 0
            for i in mv:
                U = g.unit_ids(i)
                if not U:
                    continue
                ov = [len(U & S_) / len(U) for tt, S_ in stops if 0 < tt - T[i] <= 2.0]
                hl += bool(ov and max(ov) > 0)
                hs += bool(ov and max(ov) >= 0.5)
            r["move_stopped_2s"] = (hs / len(mv), hl / len(mv))
    from bot import imitate as I
    z = np.load(g.path)
    rp = I.repeat_rows(z, z["type"], np.ones(g.n, bool))
    idem = np.array([t in I.IDEMPOTENT_NAMES for t in g.typ]) if hasattr(I, "IDEMPOTENT_NAMES") else np.array([t in I.IDEMPOTENT for t in g.typ])
    if g.n >= 50:
        r["repeat_orders"] = (float(rp.sum()) / g.n, float(rp.sum()) / max(1, int(idem.sum())))
    if d >= 300:
        k = int(np.searchsorted(T, 600, side="right")) - 1
        r["rangers_alive_10"] = (float(g.count("InfantryRanger", free=True)[k]), float(g.count("InfantryRanger")[k]))
    return r


def prod_orders(g):
    """sells of Barracks / War Factory / Supply Center + construct orders of a 2nd+ Barracks (rs_agg's selectors)."""
    out = []
    c_b, c_w = g.count("Barracks"), g.count("WarFactory")
    for i in range(g.n):
        if g.typ[i] == "construct" and "Barracks" in g.tmpl_name[i] and c_b[i] >= 1:
            out.append(i)
        elif g.typ[i] == "sell":
            u = g.units_idx[i]
            u = u[(u >= 0) & (u < g.n_ent[i])]
            nm = [g.names[g.et[g.off[i] + k]] if g.et[g.off[i] + k] < len(g.names) else "" for k in u]
            if any(k in n for n in nm for k in ("Barracks", "WarFactory", "SupplyCenter")):
                out.append(i)
    return out


# ===================================================================================================== edge trace metrics (one JSON per game)

EDGE = 0.03


def trace_metrics(path, only=None):
    """[{item: (strict, lenient)}] per seat of an edge_trace JSON (only = the seat keys wanted)."""
    d = json.load(open(path))
    out = []
    for sk, s in d["seats"].items():
        if only is not None and sk not in only:
            continue
        r = {}
        orders = s["orders"]
        r["waypoint_per_game"] = (float(sum(o[1] == "waypoint" for o in orders)),) * 2
        r["guardpos_per_game"] = (float(sum(o[1] == "guard_position" and o[6] != 0 for o in orders)), float(sum(o[1] == "guard_position" for o in orders)))
        for kind, key in (("chinook_edge", "Chinook"), ("humvee_edge", "Humvee")):
            ls = st = nl = ns = 0
            for tr in s["tracks"].values():
                if key not in tr["t"]:
                    continue
                for smp in tr["s"]:
                    x, y = smp[1], smp[2]
                    near = min(x, 1 - x, y, 1 - y) < EDGE
                    nl += 1
                    ls += near
                    if not smp[5] and not smp[11]:
                        ns += 1
                        st += near
            if nl >= 30:
                r[kind] = (st / ns if ns else 0.0, ls / nl)
        sl = sr = 0
        for tr in s["tracks"].values():
            xs = [(smp[1], smp[2], smp[6]) for smp in tr["s"]]
            out_ = [smp for smp in xs if not (0 <= smp[0] <= 1 and 0 <= smp[1] <= 1)]
            sl += bool(out_)
            sr += (sum(1 for smp in out_ if smp[2]) >= 5)
        r["units_outside"] = (float(sr), float(sl))
        ch_ids = {int(k) for k, tr in s["tracks"].items() if "Chinook" in tr["t"]}
        last, hit2, hit5, tot = {}, 0, 0, 0
        for o in orders:
            if o[1] in ("rally_point",):
                continue
            for u in set(o[2]) & ch_ids:
                f = o[0] / FPS
                if u in last:
                    tot += 1
                    hit2 += (f - last[u]) < 2.0
                    hit5 += (f - last[u]) < 5.0
                last[u] = f
        if tot >= 5:
            r["chinook_recommand"] = (hit2 / tot, hit5 / tot)
        out.append(r)
    return out


# ===================================================================================================== rotation (angle_tune's own readers)

def rotation_metrics(rep_path, starts, ids):
    from bot import angle_tune as A
    cs = [c for c in A.replay_constructs(rep_path) if "America" in ids.get(c[2], "")]
    per = {}
    for c in cs:
        per.setdefault(c[1], []).append(c)
    own = A.seat_bases({pl: [c[4] for c in v] for pl, v in per.items()}, starts)
    out = []
    for pl, v in per.items():
        o = own[pl]
        ex, ey = starts[1 - o]
        d = np.abs(A._wrap([c[3] - math.degrees(math.atan2(ey - c[4][1], ex - c[4][0])) for c in v]))
        if len(d) >= 4:
            # facing is side-specific (DESIGN_NOTES 4 Nov: L 0.93 / R 0.34 for the pros): the left and the right base are separate items,
            # each scored with angle_tune's own definition (front = local +x, |wrap(angle - direction to the enemy start)| < 90 deg, from the building's own position)
            out.append({"side": A._side(starts, o), "face90": float(np.mean(d < 90)), "face45": float(np.mean(d < 45)),
                        "rot_distance": (float(np.median(d)), float(np.mean(d)))})
    return out


# ===================================================================================================== pro reference

def stage3_files():
    m = json.load(open(os.path.join(NPZ_PRO, "DATA_MANIFEST.json")))
    return {k: v for k, v in m["files"].items() if 3 in v["stages"] and v["split"] != "unused"}


def pro_reference(force=False):
    """Per-game values of the stage-3 pro seats for every npz / trace / rotation item (cached in REF/ref.json)."""
    path = os.path.join(REF, "ref.json")
    if os.path.isfile(path) and not force:
        return json.load(open(path))
    from bot.imitate import game_index
    names = vocab()
    gi = game_index()
    files = stage3_files()
    ref = {}

    def add(item, strict, lenient):
        e = ref.setdefault(item, {"strict": [], "lenient": []})
        e["strict"].append(strict)
        e["lenient"].append(lenient)
    low = []
    for k, v in sorted(files.items()):
        g = NpzGame(os.path.join(NPZ_PRO, k), names, dur=(gi.get(v["gid"]) or {}).get("dur"))
        for it, (s, l) in npz_metrics(g).items():
            add(it, s, l)
        po = prod_orders(g)
        low.append(float(len(po)))
        add("lowprob_picks", float(len(po)), float(len(po)))
    # trace: one record per stage-3 pro seat
    gids = {v["gid"] for v in files.values()}
    slots = {}
    for v in files.values():
        slots.setdefault(v["gid"], set()).add(str(v["slot"]))
    for gid in sorted(gids):
        p = os.path.join(REF, "trace", f"pro_{gid}.json")
        if os.path.isfile(p):
            for r in trace_metrics(p, only=slots[gid]):
                for it, (s, l) in r.items():
                    add(it, s, l)
    # rotation: the pro replays
    from bot import angle_tune as A
    from bot import imitate as I
    maps_dir = os.environ.get("WARROOM_MAPS_JSON", r"C:\Users\you\WarRoom\data\maps")
    starts, _ = A.map_starts(maps_dir, MAP)
    tid = {int(r[2]): r[0] for r in I._vocab_json("templates.json")}
    # only 8 of the 44 stage-3 games are among the local replays, so the rotation reference is every 3-oils pro replay (400 games, same map)
    for p in sorted(glob.glob(os.path.join(WRB, "data", "strata_3oils_replays", "*.rep.gz")))[:400]:
        if starts is not None:
            try:
                rr = rotation_metrics(p, starts, tid)
            except Exception:
                continue
            for r in rr:
                add("rot_facing_" + r["side"], r["face90"], r["face90"])
                add("rot_distance", *r["rot_distance"])
    os.makedirs(REF, exist_ok=True)
    json.dump(ref, open(path, "w"))
    return ref


# ===================================================================================================== hosts (ssh; never games on the PC)

def ssh(host, cmd, check=True, timeout=600):
    r = subprocess.run(["ssh", "-x", "-o", "BatchMode=yes", f"{USER}@{host}.example.org", cmd], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)
    if check and r.returncode:
        raise RuntimeError(f"ssh {host} {cmd[:80]}: {r.stderr[-300:]}")
    return r.stdout


def level_dir(level):
    return level.replace("+", "_")


def split_games(n, hosts):
    k = len(hosts)
    return {h: list(range(i * n // k, (i + 1) * n // k)) for i, h in enumerate(hosts)}


def done_games(host, tag, level):
    out = ssh(host, f"cat {HOME_GATE}/{tag}/{level_dir(level)}/res.jsonl 2>/dev/null", check=False)
    rows = [json.loads(x) for x in out.splitlines() if x.strip().startswith("{")]
    return {r["game"] for r in rows if not row_failed(r)}       # a never-played game is not done: a resume plays it again


def rc_count(host, tag, level):
    return int(ssh(host, f"grep -c '^rc=' {HOME_GATE}/{tag}/{level_dir(level)}/run.log 2>/dev/null || true", check=False).strip() or 0)


def lf_copy(src, dst_dir):
    """the hosts run bash and python: a CRLF checkout (core.autocrlf on Windows) is sent with LF line endings."""
    os.makedirs(dst_dir, exist_ok=True)
    dst = os.path.join(dst_dir, os.path.basename(src))
    with open(src, "rb") as f, open(dst, "wb") as g:
        g.write(f.read().replace(b"\r\n", b"\n"))
    return dst


def md5_local(path):
    import hashlib
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def plan_libs():
    """{name: (local path, md5)} of the plan libraries play draws from (PLAN_LIBS); a missing one is left out (play fails if it needs it)."""
    out = {}
    for name, (env, dflt) in PLAN_LIBS.items():
        p = os.environ.get(env, dflt)
        if os.path.isfile(p):
            out[name] = (p, md5_local(p))
        else:
            log(f"no local {name} ({p}): not pushed")
    return out


def lf_md5(path):
    """md5 of a file as lf_copy sends it (the md5 the host sees)."""
    import hashlib
    with open(path, "rb") as f:
        return hashlib.md5(f.read().replace(b"\r\n", b"\n")).hexdigest()


def gate_tools(src=TOOLS):
    """the tools/gate files the hosts get: GATE_TOOLS, and the LATER_TOOLS that src has."""
    return GATE_TOOLS + tuple(f for f in LATER_TOOLS if os.path.isfile(os.path.join(src, f)))


def tool_md5s(src=TOOLS):
    return {f: lf_md5(os.path.join(src, f)) for f in gate_tools(src)}


def libs_used(plan, z_rep):
    """the plan libraries a model's games and re-score read (imitate.play_library; plans_net.npz: a net-rule model's plan_for)."""
    if plan == "off":
        return ()
    return ("plans_v7.npz",) if (z_rep or "fixed") != "fixed" else ("plans.npz", "plans_net.npz")


def par_hosts(fn, hosts):
    """fn(host) for every host at once (the hosts are independent; the first error is raised after all have finished)."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=max(1, len(hosts))) as ex:
        for f in [ex.submit(fn, h) for h in hosts]:
            f.result()


def push_tools(hosts, model, tag, src=TOOLS, libs=None):
    """The gate's host scripts (from src: the working copy's tools/gate, or a --tree commit's), the model and the plan libraries (into the
    tag's own HOME_GATE/<tag>/plans: a tag keeps the files it started with) to every host, each md5-checked there; returns their md5s."""
    lf_dir = os.path.join(tempfile.gettempdir(), f"v7_gate_lf_{tag}")
    files = [lf_copy(os.path.join(src, f), lf_dir) for f in gate_tools(src)]
    tools = {os.path.basename(p): md5_local(p) for p in files}
    libs = plan_libs() if libs is None else libs
    model_md5 = md5_local(model)
    pl_dir = f"{HOME_GATE}/{tag}/plans"
    def one(h):
        ssh(h, f"mkdir -p {HOME_GATE}/tools {HOME_GATE}/models {pl_dir}")
        with keylock("tools", h):       # the tools dir is shared by every job: written only when it differs, one writer at a time
            have = dict(ln.split()[::-1] for ln in ssh(h, f"cd {HOME_GATE}/tools && md5sum {' '.join(tools)} 2>/dev/null", check=False).splitlines() if len(ln.split()) == 2)
            if have != tools:
                subprocess.run(["scp", "-q"] + files + [f"{USER}@{h}.example.org:{HOME_GATE}/tools/"], stdin=subprocess.DEVNULL, check=True)
                ssh(h, f"chmod +x {HOME_GATE}/tools/*.sh")
        if "mk_engine.sh" not in tools:     # an older post step runs edgetr's copy of edge_trace.py; a later one the copy next to host_gate.sh
            same = ssh(h, "md5sum /scratch/user/edgetr/edge_trace.py", check=False).split()[:1]
            if same != [tools["edge_trace.py"]]:
                raise RuntimeError(f"{h}: /scratch/user/edgetr/edge_trace.py differs from tools/gate/edge_trace.py")
        md = lambda p: ssh(h, f"md5sum {p} 2>/dev/null", check=False).split()[:1]
        got = dict(ln.split()[::-1] for ln in ssh(h, f"cd {HOME_GATE}/tools && md5sum {' '.join(tools)}", check=False).splitlines() if len(ln.split()) == 2)
        if got != tools:
            raise RuntimeError(f"{h}: the gate tools arrived different: {got} != {tools}")
        if md(f"{HOME_GATE}/models/{tag}.pt") != [model_md5]:
            cache = f"{HOME_GATE}/models/by_md5/{model_md5}.pt"       # a model already on the host (any tag) is copied host-side, not sent again
            with keylock("model", h, model_md5):
                if md(cache) != [model_md5]:
                    log(f"{h}: copying the model")
                    ssh(h, f"mkdir -p {HOME_GATE}/models/by_md5")
                    subprocess.run(["scp", "-q", model, f"{USER}@{h}.example.org:{cache}.tmp"], stdin=subprocess.DEVNULL, check=True)
                    ssh(h, f"mv {cache}.tmp {cache}")
            ssh(h, f"cp {cache} {HOME_GATE}/models/{tag}.pt")
            if md(f"{HOME_GATE}/models/{tag}.pt") != [model_md5]:
                raise RuntimeError(f"{h}: the model arrived different from {model}")
        for name, (p, m) in libs.items():
            if md(f"{pl_dir}/{name}") != [m]:
                cache = f"{HOME_GATE}/libcache/{m}"       # a library already on the host (any tag) is copied host-side, not sent again
                if md(cache) != [m]:
                    log(f"{h}: sending {name}")
                    ssh(h, f"mkdir -p {HOME_GATE}/libcache")
                    subprocess.run(["scp", "-q", p, f"{USER}@{h}.example.org:{cache}"], stdin=subprocess.DEVNULL, check=True)
                ssh(h, f"cp {cache} {pl_dir}/{name}")
                if md(f"{pl_dir}/{name}") != [m]:
                    raise RuntimeError(f"{h}: {name} arrived different from {p}")
    par_hosts(one, hosts)
    return {"tools": tools, "plans": {k: m for k, (_, m) in libs.items()}, "plan_paths": {k: p for k, (p, _) in libs.items()}, "model_md5": model_md5}


def build_tree(sha):
    with keylock("build", sha):
        r = BUILT.get(sha)
        if r and os.path.isfile(r[1]) and os.path.isfile(os.path.join(r[2], ".complete")):
            return r                    # jobs on one tree share the archive (rebuilding it under a job that is sending it would break the push)
        BUILT[sha] = _build_tree(sha)
        return BUILT[sha]


def _build_tree(sha):
    """--tree: one commit's code, git archive of TREE_PATHS (LF as committed), also unpacked here in tmp/v7_gate_tree_<sha12> (its tools/gate
    is what the hosts get, its zdiag_eval.py and bot run the plan-matters eval); returns (full sha, tar, local dir, {key file: md5})."""
    import hashlib
    import tarfile
    full = _git("rev-parse", "--verify", sha + "^{commit}", check=True).stdout.strip()
    short = full[:12]
    base = os.path.join(tempfile.gettempdir(), f"v7_gate_tree_{short}")
    tar = base + ".tar"
    _git("-c", "core.autocrlf=false", "archive", "--format=tar", "-o", tar, full, *TREE_PATHS, check=True)
    with tarfile.open(tar) as t:
        names = set(t.getnames())
        lacks = [k for k in TREE_KEY + tuple(f"tools/gate/{f}" for f in GATE_TOOLS) if k not in names]
        if lacks:
            raise RuntimeError(f"tree {short} lacks {', '.join(lacks)} (the gate runs them): a commit with the gate's code")
        want = {k: hashlib.md5(t.extractfile(k).read()).hexdigest() for k in TREE_KEY}
        crlf = [m.name for m in t.getmembers() if m.isfile() and m.name.endswith((".py", ".sh")) and b"\r\n" in t.extractfile(m).read()]
    if crlf:
        raise RuntimeError(f"tree {short}: CRLF line endings in {crlf[:5]} (the hosts run bash and python)")
    if not (os.path.isfile(os.path.join(base, ".complete")) and all(md5_local(os.path.join(base, k)) == m for k, m in want.items())):
        shutil.rmtree(base, ignore_errors=True)
        with tarfile.open(tar) as t:
            t.extractall(base)
        open(os.path.join(base, ".complete"), "w").close()
    return full, tar, base, want


def push_tree(hosts, full, tar, want):
    """build_tree's archive in TREES/<sha12> on every host, md5-checked on TREE_KEY and import-checked; returns the host dir (GATE_TREE).
    Jobs on one tree share the push: the first does it, the others wait on the same lock and then find it verified (~0 s)."""
    short = full[:12]
    dst = f"{TREES}/{short}"
    def one(h):
      with keylock("tree", h, short):
        if pushed_recently("tree", h, short):
            return
        def have():
            out = ssh(h, f"cd {dst} 2>/dev/null && md5sum {' '.join(TREE_KEY)} && test -f .complete && echo complete", check=False)
            got = dict(ln.split()[::-1] for ln in out.splitlines() if len(ln.split()) == 2)
            return got == want and "complete" in out
        if not have():
            log(f"{h}: tree {short} -> {dst}")
            ssh(h, f"mkdir -p {TREES} && rm -rf {dst}.tmp && mkdir -p {dst}.tmp")
            subprocess.run(["scp", "-q", tar, f"{USER}@{h}.example.org:{TREES}/{short}.tar"], stdin=subprocess.DEVNULL, check=True)
            ssh(h, f"tar xf {TREES}/{short}.tar -C {dst}.tmp && rm -f {TREES}/{short}.tar && touch {dst}.tmp/.complete && rm -rf {dst} && mv {dst}.tmp {dst}")
            if not have():
                raise RuntimeError(f"{h}: tree {short} arrived different from the archive")
        out = ssh(h, f"cd {dst} && PYTHONPATH={dst} {HOST_PY} -c 'import bot.refusal_count, bot.pro_length_eval, bot.imitate; print(\"imports ok\")' 2>&1", check=False, timeout=300)
        if "imports ok" not in out:
            raise RuntimeError(f"{h}: tree {short} does not import: {out[-400:]}")
        PUSHED[("tree", h, short)] = time.time()
    par_hosts(one, hosts)
    return dst


def hpar(h, par=0, table=HOST_PAR):
    return par or table.get(h, 11)


ADJ_ON = "--adjudicate --adjudicate-audit 0.1"


def with_adjudication(extra: str, off: bool, fresh: bool = True) -> str:
    """The refusal_count arguments with adjudication on (the default) or off.  fresh=False (a tag that already has a gate_provenance.json):
    the tag keeps what it started with, so one tag never mixes adjudicated and full games; only --no-adjudicate still strips it."""
    t = extra.split()
    if off:
        out, skip = [], False
        for x in t:
            if skip:
                skip = False
            elif x == "--adjudicate-audit":
                skip = True
            elif x not in ("--adjudicate", "--adjudicate-wins"):
                out.append(x)
        return " ".join(out)
    if "--adjudicate" in t or not fresh:
        return extra
    return (extra + " " + ADJ_ON).strip()


def settle_extra(extra: str, off: bool, saved, fresh: bool) -> str:
    """The extra a run uses: with_adjudication(), except that the SAME command line given again for a tag that already ran (a daemon restart resumes a job
    from its argv; a worker resubmits) gives the tag's saved extra, which has the adjudication arguments the first run added.  5 Nov: without this a
    resumed job died with 'was run with other extra' and `stop --keep` lost three jobs."""
    out = with_adjudication(extra, off, fresh=fresh)
    if not fresh and saved and with_adjudication(extra, off, fresh=True) == saved:
        return saved
    return out


def tree_supports_play_exe(tree_local):
    """True when the code the hosts run (a --tree commit's local copy, or the working copy when None) has a host_gate.sh that reads WARROOM_PLAY_EXE."""
    p = os.path.join(tree_local or ROOT, "tools", "gate", "host_gate.sh")
    try:
        with open(p, encoding="utf-8", errors="replace") as f:
            return "WARROOM_PLAY_EXE" in f.read()
    except OSError:
        return False


def play_exe_env(level, explicit="", tree_local=None):
    """The env prefix that names the play engine: --play-exe, else aggro6 (the default for every job: an adjudicated game then ends by the clean quit and keeps its
    .rep).  A job pinned to an older --tree whose host_gate.sh predates WARROOM_PLAY_EXE keeps the hosts' default (e1x), so its old protocol stays reproducible."""
    from bot import preflight as PF
    if not explicit and not tree_supports_play_exe(tree_local):
        if "aggro" in level:
            raise SystemExit(f"level {level} needs {PF.AGGRO_ENGINE}, but this --tree predates WARROOM_PLAY_EXE")
        return ""
    name = explicit or PF.AGGRO_ENGINE
    if name not in PF.PLAY_ENGINES:
        raise SystemExit(f"--play-exe {name!r} is not a play engine of preflight.PLAY_ENGINES {sorted(PF.PLAY_ENGINES)}")
    if "aggro" in level and name != PF.AGGRO_ENGINE and not ("_cheat" in level and name == PF.AGGRO7_ENGINE):      # (6 Nov) hard_aggro_cheatNN needs aggro7 (cheat_pct)
        raise SystemExit(f"level {level} needs {PF.AGGRO_ENGINE}, not {name}")
    return f"WARROOM_PLAY_EXE={name} "


def play_level(hosts, tag, level, n, par, extra, env="", hg=HG):
    """Start the games not yet in res.jsonl on each host (contiguous blocks of the seeds, sized by the host's slots), wait for all.
    env: "GATE_TREE=<dir> " (--tree) or ""; hg: the host_gate.sh to run (--tree: "bash <tree>/tools/gate/host_gate.sh")."""
    have = {h: done_games(h, tag, level) for h in hosts}
    missing = [g for g in range(n) if not any(g in v for v in have.values())]     # a game finished on ANY host is not played again
    plan = {h: [] for h in hosts}
    w = [hpar(h, par) for h in hosts]
    cut = [0] + [int(round(len(missing) * sum(w[:i + 1]) / sum(w))) for i in range(len(hosts))]
    for i, h in enumerate(hosts):
        plan[h] = missing[cut[i]:cut[i + 1]]
    started = {}
    for h in hosts:
        todo = plan[h]
        if not todo:
            continue
        before = rc_count(h, tag, level)
        ssh(h, f"rm -f {HOME_GATE}/{tag}/{level_dir(level)}/post.done", check=False)      # new games: the post step must run again
        cmd = (f"{env}setsid nohup nice -n 19 {hg} play {tag} {level} {HOME_GATE}/models/{tag}.pt {n} {hpar(h, par)} {','.join(map(str, todo))} {extra} "
               f"> {HOME_GATE}/{tag}_{h}_{level_dir(level)}.out 2>&1 < /dev/null & echo started")
        ssh(h, cmd)
        started[h] = before
        log(f"{h}: {level}: {len(todo)} games started")
    job = f"gate_{tag}_{level_dir(level)}"
    while started:
        time.sleep(45)
        try:                                            # the progress bar (bot/jobs.py): games of 0..n-1 in any host's res.jsonl
            got = set().union(*(done_games(h, tag, level) for h in hosts))
            jobs.update(job, f"gate {tag}: {level}", sum(g in got for g in range(n)), n, "games")
        except Exception as e:
            log(f"progress of {job} not read: {e}")
        for h in list(started):
            if rc_count(h, tag, level) > started[h]:
                started.pop(h)
                log(f"{h}: {level}: finished, {len(done_games(h, tag, level))} games")
    jobs.finish(job)


def dispatch_level(hosts, tag, level, n, par, extra, env="", hg=HG, partial=False, post=True):
    """--dispatch: the rung's games and (post=True) its post step as tasks of the central dispatcher (bot/gate_dispatch.py, bot/dispatch.py):
    every host pulls the next task, post tasks start as soon as a game is done, a slow tail task is backed up on an idle host.
    Returns {host: reason} of the failed hosts (as post_level)."""
    from bot import gate_dispatch as GD
    tg = hg.replace("host_gate.sh", "task_gate.sh")
    if "/trees/" in hg:         # --tree: an older commit has no task_gate.sh; the pushed tools do (push_tools: LATER_TOOLS)
        tg = f"bash {HOME_GATE}/tools/task_gate.sh"
    G = GD.GateDispatch(sys.modules[__name__], hosts, tag, level, n, extra, env, tg, post, par=par, log=log,
                        log_dir=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs", "dispatch"))
    job = f"gate_{tag}_{level_dir(level)}"
    t0 = time.time()
    rep = G.run(job=job)
    jobs.finish(job)
    log(f"dispatcher {level}: {rep['done']} tasks done, failed {rep['failed']}, {time.time() - t0:.0f} s")
    failed = G.finish() if post else {}
    if rep["failed"] and not partial:
        raise SystemExit(f"dispatcher: tasks failed: {rep['failed']}")
    if failed and not partial:
        raise SystemExit(f"the post step failed on {', '.join(failed)}: {failed}")
    return failed


def fixed_summary(hosts, tag, level, n, ssh_fn=None):
    """W/L/T over seeds 0..n-1 of the tag's level, one row per seed (first row of the first host in gate_dispatch.HOST_RANK: a rule fixed before any outcome)."""
    from bot.gate_dispatch import HOST_RANK
    run = ssh_fn or (lambda h, c: ssh(h, c, check=False))
    rank = {h: i for i, h in enumerate(HOST_RANK)}
    rows = {}
    for h in sorted(hosts, key=lambda x: (rank.get(x, len(rank)), x)):
        for ln in run(h, f"cat {HOME_GATE}/{tag}/{level_dir(level)}/res.jsonl 2>/dev/null").splitlines():
            if ln.strip().startswith("{"):
                try:
                    r = json.loads(ln)
                except ValueError:
                    continue
                if isinstance(r.get("game"), int) and r["game"] < n and not row_failed(r):
                    rows.setdefault(r["game"], r)
    w = sum(r.get("won") is True for r in rows.values())
    t = sum(r.get("won") is None for r in rows.values())
    return f"{tag} {level}: {len(rows)} of {n} seeds, W/L/T {w}/{len(rows) - w - t}/{t}"


def suspect_reason(out_root):
    """The text of <gate dir>/SUSPECT.txt, or "".  (5 Nov) Written for tags whose games were scored while adjudicated games failed the output check and were
    dropped (decided losses missing from the sample); cleared only by a re-score that counts them."""
    try:
        with open(os.path.join(out_root, "SUSPECT.txt"), encoding="utf-8") as f:
            return " ".join(f.read().split())
    except OSError:
        return ""


def cancel_line(sp, cap):
    """A cancelled SPRT (daemon restart, cancel) is not "INCONCLUSIVE at the N-game cap": sp.line() prints the games DONE as the cap (5 Nov: a job
    cancelled after 1 game read "at the 1-game cap" although the cap was 60)."""
    return f"SPRT CANCELLED (no verdict) after {sp.n} of {cap} games: W/L/T {sp.w}/{sp.l}/{sp.t}, LLR {sp.llr:+.2f}"


def sprt_level(hosts, tag, level, par, extra, env, hg, baseline, cap=60, alpha=0.1, beta=0.1, delta=0.15, wave=16, min_games=12, bats_dir="", label="", n_bats=4):
    """--sprt: Wald SPRT on the win rate (bot/sprt.py, time-out = loss), games in waves through the dispatcher, stopped at the decision or the cap.
    Returns the summary dict; with bats_dir, guarded replay bats (bot/replay_guard.py) of 2 wins and 2 losses."""
    from bot import gate_dispatch as GD, sprt as SP
    sp = SP.Sprt(baseline, delta, alpha, beta, cap, min_games)
    tg = hg.replace("host_gate.sh", "task_gate.sh")
    if "/trees/" in hg:
        tg = f"bash {HOME_GATE}/tools/task_gate.sh"
    G = GD.GateDispatch(sys.modules[__name__], hosts, tag, level, cap + GD.SPRT_SPARE, extra, env, tg, False, par=par, log=log,
                        log_dir=os.path.join(ROOT, "logs", "dispatch"), sprt=sp, wave=wave)
    t0 = time.time()
    rep = G.run(job=f"sprt_{tag}_{level_dir(level)}")
    secs = time.time() - t0
    cancelled = rep.get("state") == "cancelled" and not sp.decision
    line = (cancel_line(sp, cap) if cancelled else sp.line()) + f", {secs:.0f} s"
    log(line)
    out = {"decision": sp.decision, "verdict": sp.verdict(), "w": sp.w, "l": sp.l, "t": sp.t, "n": sp.n, "llr": sp.llr, "p0": sp.p0, "p1": sp.p1,
           "seconds": round(secs), "invalid": G.invalid, "cancelled": cancelled,
           "line": line, "bats": []}
    if bats_dir:
        out["bats"] = sprt_bats(hosts, tag, level, G, bats_dir, label or tag, n_bats)
    return out


def sprt_bats(hosts, tag, level, G, bats_dir, label, k=4):
    """bats of k/2 wins and k/2 losses (time-outs fill the losses) among the scored games: the .rep and its sidecar are fetched from the host
    that holds them and go through replay_guard.publish (PC headless replay, 0 mismatches, recorded end), so a bat is never written unchecked."""
    rows = [dict(r, host=G.owner[g]) for g, r in sorted(G.scored.items()) if ADJR.has_replay(r)]      # adjudicated games were killed: no .rep
    wins = [r for r in rows if r.get("won") is True]
    bad = [r for r in rows if r.get("won") is not True]
    bad.sort(key=lambda r: (r.get("won") is None, r.get("game")))       # decided losses first
    pick = wins[: k // 2] + bad[: k // 2]
    pick += [r for r in wins[k // 2:] + bad[k // 2:] if r not in pick][: k - len(pick)]
    tmp = os.path.join(WRB, "gate", tag, "sprt_" + level_dir(level))
    lines, n = [], 0
    os.makedirs(bats_dir, exist_ok=True)
    for r in pick:
        d = os.path.join(tmp, r["host"])
        os.makedirs(d, exist_ok=True)
        fetch(r["host"], f"{HOME_GATE}/{tag}/{level_dir(level)}", f"work/rc*[a-z]{r['game']}_*.rep work/rc*[a-z]{r['game']}_*.rep.wr.json", d)
        reps = game_files(os.path.join(d, "work"), r["game"], ".rep")
        if not reps:
            lines.append(f"g{r['game']}: replay not on {r['host']}, no bat")
            continue
        n += 1
        res = "WIN" if r.get("won") is True else "LOSS" if r.get("won") is False else "timeout"
        mins = int(round((r.get("length_s") or 0) / 60))
        lvl = re.split(r"[_+]", level)[0].capitalize()
        rname = f"{label}_sprt_{level_dir(level)}_g{r['game']}_{res}_{mins}min.rep"
        bname = f"{n}. {label} vs {lvl} AI g{r['game']} - {res} {mins}m.bat"
        why = replay_guard.publish(reps[0], rname, bats_dir, bname, ADJR.expected_end_s(r), need_sidecar=level != "easy")
        if why:
            n -= 1
            lines.append(f"g{r['game']} {res}: PC replay check failed ({why}), no bat")
        else:
            lines.append(f"g{r['game']} {res}: PC replay check ok -> {bname}")
    return lines


def post_level(hosts, tag, level, par, env="", hg=HG, partial=False, poll=45):
    """The post step (edge trace, engine re-simulation, re-score) on every host with replays of the rung, waited for. Each host's post.done
    says "post-done", or (host_gate.sh from 4 Nov on) "post-failed: <host>: <why>"; a host whose step ended without either has failed too.
    A failure stops the gate with each host's reason and the end of its post.log, unless partial (--partial-post: bot_values then scores
    the games that have their npz, trace and re-score, "k of n"). Returns {host: reason} of the failed hosts.
    (4 Nov: the wait read "post-done" only, which the old step wrote whether or not it had traced and re-simulated anything.)"""
    base = f"{HOME_GATE}/{tag}/{level_dir(level)}"
    hosts = [h for h in hosts if ssh(h, f"ls {base}/work/*.rep 2>/dev/null | head -1", check=False).strip()]

    def look(h):
        """(the step still running, post.done) in one ssh; None when the host did not answer. The processes are read before post.done
        (a step that ends between the two reads has written it); "[h]ost": the pattern does not match the shell running it."""
        out = ssh(h, f"pgrep -u {USER} -f '[h]ost_gate.sh post {re.escape(tag)} {re.escape(level)} ' > /dev/null && echo RUNNING; echo STATE; "
                     f"cat {base}/post.done 2>/dev/null", check=False)
        return None if "STATE" not in out else (out.startswith("RUNNING"), out.split("STATE", 1)[1].strip())
    for h in hosts:
        seen = look(h)
        if seen and "post-done" in seen[1]:
            continue
        if seen and seen[0]:                    # a step started before (a gate run stopped and started again): waited for, not doubled
            log(f"{h}: post-processing {level} is running already")
            continue
        ssh(h, f"rm -f {base}/post.done; {env}setsid nohup nice -n 19 {hg} post {tag} {level} {HOME_GATE}/models/{tag}.pt {hpar(h, par, HOST_POST)} "
               f">{HOME_GATE}/{tag}_{h}_post.out 2>&1 < /dev/null & echo started")
        log(f"{h}: post-processing {level} started")
    pending, failed = list(hosts), {}
    while pending:
        time.sleep(poll)
        for h in list(pending):
            seen = look(h)
            if seen is None:                    # ssh did not answer: asked again next round
                continue
            run, s = seen
            if "post-done" in s or "post-failed" in s or not run:
                pending.remove(h)
                if "post-done" not in s:
                    failed[h] = s if "post-failed" in s else (f"post-failed: {h}: the post step ended without writing post.done "
                                                              f"({HOME_GATE}/{tag}_{h}_post.out)")
                log(f"{h}: post-processing {level}: {failed.get(h, s)}")
    if failed:
        msg = "\n".join(f"{h}: {why}\n  {base}/post.log ends:\n    " + ssh(h, f"tail -n 6 {base}/post.log 2>/dev/null", check=False).strip().replace("\n", "\n    ")
                        for h, why in failed.items())
        if not partial:
            raise SystemExit(f"the post step failed on {', '.join(failed)}:\n{msg}\n(--partial-post: score the games that have their npz, "
                             f"trace and re-score, and say k of n)")
        log(f"WARNING (--partial-post): the post step failed on {', '.join(failed)}:\n{msg}")
    return failed


def fetch(h, base, files, into):
    """the files of a host's rung folder into the local folder `into` (tar over ssh; a file the host lacks is left out); ssh's rc."""
    cmd = f"cd {base} && tar cf - {files} 2>/dev/null"
    with subprocess.Popen(["ssh", "-x", "-o", "BatchMode=yes", f"{USER}@{h}.example.org", cmd], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE) as p:
        subprocess.run(["tar", "xf", "-", "-C", into], stdin=p.stdout, check=False)
    return p.returncode


def pull(hosts, tag, level, dest, fetch=fetch):
    """Each host's files of the rung into dest/<host>, in place of what an earlier pull left there (4 Nov: tar added to the folder, so
    a file the host no longer had, such as the re-score of a step that failed this time, stayed and was scored). A host ssh does not
    reach (rc 255) stops the gate and keeps its folder as it was."""
    for h in hosts:
        d = os.path.join(dest, h)
        new = d + ".pull"
        shutil.rmtree(new, ignore_errors=True)
        os.makedirs(new)
        base = f"{HOME_GATE}/{tag}/{level_dir(level)}"
        files = f"res.jsonl work/*.rep trace/*.json rs/npz rs/scored.jsonl rs/{COUNT} rs/index.json"
        if level != LADDER[0]:
            files = "res.jsonl"
        if fetch(h, base, files, new) == 255:
            shutil.rmtree(new, ignore_errors=True)
            raise SystemExit(f"pull of {tag} {level} from {h}: ssh did not connect (rc 255)")
        shutil.rmtree(d, ignore_errors=True)
        os.replace(new, d)


# ===================================================================================================== collect the bot's per-game values

def game_files(d, g, ext, prefix=""):
    """files of game g in folder d: <prefix>rc<level letters><g>_<hash><ext> (the level sets the letters: rce, rcmon, ...)."""
    pat = re.compile(rf"^{prefix}rc[a-z]+{g}_[0-9a-f]+{re.escape(ext)}$")
    return sorted(os.path.join(d, f) for f in os.listdir(d) if pat.match(f)) if os.path.isdir(d) else []


def _score_tag():
    """tools/score_tag.py, the one scorer of the gate rules (HOST_RANK, never-played rows, T = loss, SPRT in seed order)."""
    import importlib
    d = os.path.join(ROOT, "tools")
    if d not in sys.path:
        sys.path.insert(0, d)
    return importlib.import_module("score_tag")


def row_failed(r):
    """A res row of a game that never played (5 Nov: hosta v7 hard game 57, length_s 0, sent 0, was recorded and would have counted as a loss).
    The rule of bot.refusal_count.failed_why (tests/test_failed_row_5nov.py checks they agree); the row's own "failed" flag counts too."""
    return _score_tag().row_failed(r)      # tools/score_tag.py: the one rule (rows of refusal_count always carry "sent")


def read_rows(path):
    """The rows of a res.jsonl. A failed row is dropped when another row of the same game played (a rerun appends its row); a game whose
    only rows failed raises, listing them: a never-played game is not scored as a loss and not skipped silently."""
    rows = [json.loads(x) for x in open(path, encoding="utf-8") if x.strip().startswith("{")]
    ok = {r.get("game") for r in rows if not row_failed(r)}
    bad = [r for r in rows if row_failed(r) and r.get("game") not in ok]
    if bad:
        raise SystemExit(f"{path}: {len(bad)} game(s) never played (length_s < 60 or sent 0): "
                         + ", ".join(f"{r.get('level')} game {r.get('game')} (length_s {r.get('length_s')}, sent {r.get('sent')}, exit_code {r.get('exit_code')})" for r in bad)
                         + "; rerun them (host_gate.sh play ... ONLY=<games>) and delete the failed rows from res.jsonl")
    return [r for r in rows if not row_failed(r)]


def scored_games(dest):
    """{host: [game, ...]}: the games of a pulled rung that bot_values scores (each game's first res row, hosts in sorted order; a game
    with neither a result nor a length is not scored)."""
    out, seen = {}, set()
    for h in (sorted(os.listdir(dest)) if os.path.isdir(dest) else []):
        p = os.path.join(dest, h, "res.jsonl")
        if not os.path.isfile(p):
            continue
        res = [r for r in read_rows(p) if r.get("game") not in seen]
        seen |= {r.get("game") for r in res}
        out[h] = sorted(r["game"] for r in res if not (r.get("won") is None and not r.get("length_s")))
    return out


def rescore(d):
    """(the games g<N> of host folder d whose re-score is whole, their rows). Whole: rs/scored.count.json (rs_score.py writes it after
    its own check that every kept decision of every game has its row) names the game's file, and rs/scored.jsonl has that many rows
    of it. Rows without a count (an rs_score that did not finish, or code before 4 Nov) or fewer than it (a cut-short copy) are no
    re-score of the game. (4 Nov: any row of a game counted it as re-scored.)"""
    try:
        with open(os.path.join(d, "rs", COUNT), encoding="utf-8") as f:
            want = dict(json.load(f)["files"])
    except (OSError, ValueError, KeyError, TypeError):
        return set(), []
    by = {}
    sp = os.path.join(d, "rs", "scored.jsonl")
    if os.path.isfile(sp):
        for x in open(sp, encoding="utf-8", errors="replace"):
            try:
                r = json.loads(x)
                by.setdefault(r["file"], []).append(r)
            except (ValueError, KeyError, TypeError):
                continue                    # a cut-short line: its file has a row fewer than its count
    whole = [f for f, n in want.items() if len(by.get(f, ())) == n]
    return {f.split("_")[0] for f in whole}, [r for f in whole for r in by.get(f, ())]


def coverage(dest):
    """Per host: the scored games and those of them without what the post step makes from a game's replay: its engine re-simulation
    (rs/npz/g<N>_*.npz), its edge trace (trace/bot_rc*<N>_*.json) and its whole re-score (rescore)."""
    cov = {}
    for h, games in scored_games(dest).items():
        d = os.path.join(dest, h)
        rescored = rescore(d)[0]
        cov[h] = {"games": len(games),
                  "no_npz": [g for g in games if not glob.glob(os.path.join(d, "rs", "npz", f"g{g}_*.npz"))],
                  "no_trace": [g for g in games if not game_files(os.path.join(d, "trace"), g, ".json", "bot_")],
                  "no_rescore": [g for g in games if f"g{g}" not in rescored]}
    return cov


def check_coverage(cov, partial=False):
    """{'k', 'n', 'hosts', 'skip'}: k of the n scored games have all three (skip: {host: games without}). k < n stops the gate with each
    host's missing games, unless partial (--partial-post: the items are then over the k games, and the table says k of n).
    (4 Nov: bot_values scored whatever was there: hosta's and hostb's games had no npz or trace, and the npz and trace items
    were the other hosts' games alone, with nothing said.)"""
    skip = {h: sorted(set(c["no_npz"]) | set(c["no_trace"]) | set(c["no_rescore"])) for h, c in cov.items()}
    n = sum(c["games"] for c in cov.values())
    k = n - sum(len(v) for v in skip.values())
    out = {"k": k, "n": n, "hosts": cov, "skip": {h: v for h, v in skip.items() if v}, "partial": bool(partial)}
    if k < n:
        lines = [f"  {h}: {len(v)} of {cov[h]['games']} games lack: " + "; ".join(f"{w[3:]} {len(cov[h][w])} {cov[h][w][:8]}" for w in ("no_npz", "no_trace", "no_rescore") if cov[h][w])
                 for h, v in skip.items() if v]
        if not partial:
            raise SystemExit(f"post coverage: {k} of {n} scored games have their npz, trace and re-score:\n" + "\n".join(lines) +
                             "\n(the post step's post.log on those hosts says why; --partial-post scores the k games and says k of n)")
        log(f"WARNING (--partial-post): the items are over {k} of {n} games:\n" + "\n".join(lines))
    return out


def bot_values(dest, level, partial=False):
    """({item: {'strict': [...], 'lenient': [...]}} over the games of a rung, from the pulled files; the result rows; the coverage).
    Every scored game has its npz, trace and re-score (check_coverage), or with partial the items are over the games that have them."""
    cov = check_coverage(coverage(dest), partial)
    names = vocab()
    vals, rows = {}, []

    def add(item, s, l):
        e = vals.setdefault(item, {"strict": [], "lenient": []})
        e["strict"].append(s)
        e["lenient"].append(l)
    from bot import angle_tune as A
    from bot import imitate as I
    starts, _ = A.map_starts(os.environ.get("WARROOM_MAPS_JSON", r"C:\Users\you\WarRoom\data\maps"), MAP)
    tid = {int(r[2]): r[0] for r in I._vocab_json("templates.json")}
    seen = set()
    for h in sorted(os.listdir(dest)):
        d = os.path.join(dest, h)
        if not os.path.isfile(os.path.join(d, "res.jsonl")):
            continue
        res = [r for r in read_rows(os.path.join(d, "res.jsonl")) if r.get("game") not in seen]
        seen |= {r.get("game") for r in res}
        rows += [dict(r, host=h) for r in res]
        low = {}                                # this host's re-score only: a game's row, npz and trace are this host's (4 Nov: one dict
        rescored, rrows = rescore(d)            # over all hosts added a game's rows from every host that had played it)
        for r in rrows:
            p8 = r["pt8"] * (r["pm8"] if r["pm8"] == r["pm8"] else 1.0)
            p1 = r["pt1"] * (r["pm1"] if r["pm1"] == r["pm1"] else 1.0)
            sel = ((r["type"] == "construct" and "Barracks" in (r["tmpl"] or "") and r["own_barracks"] >= 1) or
                   (r["type"] == "sell" and any(k in u for u in r["units"] for k in ("Barracks", "WarFactory", "SupplyCenter"))))
            if sel:
                e = low.setdefault(r["file"].split("_")[0], [0, 0])
                e[0] += bool(p8 < 0.10 or p1 < 0.10)
                e[1] += bool(p8 < 0.10 and p1 < 0.10)
        for r in res:
            if r.get("won") is None and not r.get("length_s"):
                continue
            g = r["game"]
            if g in cov["skip"].get(h, ()):     # --partial-post: a game without its npz, trace or re-score is left out of every item
                continue
            npz = glob.glob(os.path.join(d, "rs", "npz", f"g{g}_*.npz"))
            if npz:
                ng = NpzGame(npz[0], names, dur=r.get("length_s"))
                for it, (s, l) in npz_metrics(ng).items():
                    add(it, s, l)
                if f"g{g}" in rescored:
                    e = low.get(f"g{g}", [0, 0])
                    add("lowprob_picks", float(e[0]), float(e[1]))
            for tp in game_files(os.path.join(d, "trace"), g, ".json", "bot_"):
                for rr in trace_metrics(tp):
                    for it, (s, l) in rr.items():
                        add(it, s, l)
            for rp in game_files(os.path.join(d, "work"), g, ".rep"):
                try:
                    for rr in rotation_metrics(rp, starts, tid):
                        add("rot_facing_" + rr["side"], rr["face90"], rr["face90"])
                        add("rot_distance", *rr["rot_distance"])
                except Exception as e:
                    log(f"rotation of {rp}: {e!r}")
    return vals, rows, cov


# ===================================================================================================== special items

def wilson(k, n):
    if not n:
        return (float("nan"), float("nan"))
    p, z = k / n, 1.96
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (c - h, c + h)


def ladder_items(rows_by_level, n_games):
    """win rates: the first n_games seeds of a rung (the 70%-over-60 rule); time-outs: every game played in every rung."""
    out = {}
    names = {"easy": "win_easy", "medium_nocheat+oil": "win_medium", "hard_nocheat+oil": "win_hard"}
    to_all = to_n = 0
    prev_ok = True
    for lv in LADDER:
        all_rows = rows_by_level.get(lv)
        rows = [r for r in all_rows if r.get("game", 0) < n_games] if all_rows else all_rows
        key = names[lv]
        if not rows:
            out[key] = {"verdict": "FAIL", "why": "NOT RUN" + ("" if prev_ok else f" (the rung before is under {WIN_RULE:.0%})")}
            prev_ok = False
            continue
        w = sum(r.get("won") is True for r in rows)
        to = sum(r.get("won") is None and bool(r.get("length_s")) for r in rows)
        nr = sum(r.get("won") is None and not r.get("length_s") for r in rows)
        to_all += sum(r.get("won") is None and bool(r.get("length_s")) for r in all_rows)
        to_n += len(all_rows)
        ok = len(rows) >= n_games and w / n_games >= WIN_RULE
        out[key] = {"verdict": "PASS" if ok else "FAIL", "wins": w, "n": len(rows), "timeouts": to, "no_game": nr, "mean": w / max(1, len(rows)),
                    "ci": wilson(w, len(rows)), "why": f"{w}/{len(rows)}, time-outs {to}" + (f", adjudicated {ADJR.tally(rows)['decided']} decided / {ADJR.tally(rows)['stalemate']} stalemate" if any(ADJR.kind(r) for r in rows) else "")}
        prev_ok = ok
    out["timeouts"] = {"verdict": "PASS" if to_all == 0 and to_n else "FAIL", "timeouts": to_all, "n": to_n, "ci": wilson(to_all, to_n),
                       "why": f"{to_all} time-outs in {to_n} games (all rungs played)"}
    return out


def plan_matters(path):
    """zdiag_eval's per-row output: plan-next top-1 per condition on the held-out games, bootstrap over games."""
    if not os.path.isfile(path):
        return {"verdict": "FAIL", "why": "NOT RUN (no zdiag_held.npz)"}
    z = np.load(path)
    cond = list(z["cond"])
    fid, j, inp, lp, hit = z["fid"][:, 0], z["j"][:, 0], z["in_plan"][:, 0].astype(bool), z["lp"], z["hit"].astype(float)
    sel = inp & (j < 100) & ~np.isnan(lp[:, 0])
    ix = {c: cond.index(c) for c in ("own", "shuffled", "off")}
    files = np.unique(fid[sel])
    rng = np.random.default_rng(0)

    def top1(c, fs):
        m = sel & np.isin(fid, fs)
        return float(hit[m, ix[c]].mean())
    own, sh, off = (top1(c, files) for c in ("own", "shuffled", "off"))
    d_off, d_sh = [], []
    for _ in range(300):
        fs = rng.choice(files, len(files))
        w = np.bincount(np.searchsorted(files, fs), minlength=len(files)).astype(float)
        m = sel & np.isin(fid, files)
        wr = w[np.searchsorted(files, fid[m])]
        t = lambda c: float((hit[m, ix[c]] * wr).sum() / wr.sum())
        d_off.append(t("own") - t("off"))
        d_sh.append(t("own") - t("shuffled"))
    lo_off, lo_sh = float(np.percentile(d_off, 2.5)), float(np.percentile(d_sh, 2.5))
    strict = own >= 0.90 and own - off >= 0.10 and own - sh >= 0.20 and lo_off > 0 and lo_sh > 0
    lenient = lo_off > 0 and lo_sh > 0
    return {"verdict": "PASS" if strict and lenient else "FAIL", "own": own, "shuffled": sh, "off": off, "lo_own_off": lo_off, "lo_own_shuffled": lo_sh,
            "n_rows": int(sel.sum()), "n_games": int(len(files)), "lenient_ok": lenient, "strict_ok": strict,
            "why": f"plan-next top-1 own {own:.3f} / shuffled {sh:.3f} / off {off:.3f} on {sel.sum()} rows of {len(files)} games; "
                   f"own-off lower bound {lo_off:+.3f}, own-shuffled {lo_sh:+.3f}"}


def carryover(model):
    r = subprocess.run([sys.executable, os.path.join(ROOT, "tests", "test_feature_carryover.py"), model], capture_output=True, text=True, cwd=ROOT)
    fails = [x for x in (r.stdout + r.stderr).splitlines() if re.search(r"\bFAIL", x)]
    return {"verdict": "PASS" if r.returncode == 0 else "FAIL", "why": f"{len(fails)} FAIL lines" + ("".join(": " + x.strip()[:90] for x in fails[:3]))}


def pro_length_items(path):
    """tow_11/13/15 and upg_radar_13 from bot.pro_length_eval measure --json: survival-conditioned, bot v pros at the same t."""
    keys = {"tow_11": ("11", "TOW"), "tow_13": ("13", "TOW"), "tow_15": ("15", "TOW"), "upg_radar_13": ("13", "Upgrade_AmericaRadar")}
    if not os.path.isfile(path):
        return {k: {"verdict": "FAIL", "why": "NOT RUN (bot.pro_length_eval measure.json missing)"} for k in keys}
    rep = json.load(open(path))
    out = {}
    for key, (t, up) in keys.items():
        tab = (rep["tables"].get(t) or {}).get("by_t")
        if not tab:
            out[key] = {"verdict": "FAIL", "why": f"NOT RUN (no t={t} table)"}
            continue
        b, p = tab["bot (handed over, alive at t)"], tab["pros all (alive at t)"]
        uname = "Upgrade_AmericaTOWMissile" if up == "TOW" else up
        res = {}
        for var in ("strict", "lenient"):
            kb, kp = b[var][uname], p[var][uname]
            arr = lambda k, n: np.array([1] * k + [0] * (n - k))
            res[var] = judge(arr(kb, b["n"]), arr(kp, p["n"]), "bin", "two", PL_DELTA, min_n=10)
        out[key] = dict(res["strict"], lenient=res["lenient"], verdict="PASS" if res["strict"]["verdict"] == res["lenient"]["verdict"] == "PASS" else "FAIL")
    return out


# ===================================================================================================== report

def f3(v, kind):
    return f"{v:+.1%}" if kind == "bin" else f"{v:+.3g}"


def fmt(v, kind):
    return f"{v:.0%}" if kind == "bin" else f"{v:.2f}"


def run_items(bvals, ref, n_cap=N_CAP_GAMES):
    out = {}
    dt = design_table(ref, n_cap)
    for it, spec in ITEMS.items():
        if spec["kind"] not in ("num", "bin") or it not in bvals and it not in ref:
            continue
        b, p = bvals.get(it, {"strict": [], "lenient": []}), ref.get(it, {"strict": [], "lenient": []})
        s = judge(b["strict"], p["strict"], spec["kind"], spec["d"], dt[it]["strict"]["delta"]) if it in dt else judge([], [], spec["kind"], spec["d"])
        l = judge(b["lenient"], p["lenient"], spec["kind"], spec["d"], dt[it]["lenient"]["delta"]) if it in dt else judge([], [], spec["kind"], spec["d"])
        out[it] = dict(s, lenient=l, verdict="PASS" if s["verdict"] == l["verdict"] == "PASS" else "FAIL")
    return out


def table(results):
    lines = [f"{'item':20s} {'verdict':7s} {'bot strict [95% CI] (n)':30s} {'bot lenient':12s} {'pros strict [CI] (n)':28s} {'pros lenient':12s} rule"]
    for it, spec in ITEMS.items():
        r = results.get(it)
        if r is None:
            r = {"verdict": "FAIL", "why": "NOT MEASURED"}
        k = spec["kind"]
        if "mean" in r and k in ("num", "bin"):
            lo, hi = r["ci"]
            bs = f"{fmt(r['mean'], k)} [{fmt(lo, k)}, {fmt(hi, k)}] ({r['n_bot']})"
            pc = r.get("pro_ci", (float("nan"),) * 2)
            ps = f"{fmt(r['pro_mean'], k)} [{fmt(pc[0], k)}, {fmt(pc[1], k)}] ({r['n_pro']})" if "pro_mean" in r else "-"
            lr = r.get("lenient", {})
            bl = fmt(lr["mean"], k) if "mean" in lr else "-"
            pl = fmt(lr["pro_mean"], k) if "pro_mean" in lr else "-"
            rule = {"max": "bot-pros upper90 < +d", "min": "bot-pros lower90 > -d", "two": "bot-pros 90%CI in +-d"}[spec["d"]]
            if "ci90" in r:
                lo90, hi90 = r["ci90"]
                rule += f": diff {f3(r['diff'], k)} CI90 [{f3(lo90, k)}, {f3(hi90, k)}] d={f3(r['delta'], k)}"
            lines.append(f"{it:20s} {r['verdict']:7s} {bs:30s} {bl:12s} {ps:28s} {pl:12s} {rule}")
        else:
            lines.append(f"{it:20s} {r['verdict']:7s} {r.get('why', '')}")
    return "\n".join(lines)


# ===================================================================================================== replay bats (CRC verified)

def pick_for_bats(rows, k=12):
    """up to k games of the first rung: the failures (time-outs, losses) first, then wins spread over the lengths."""
    rows = [r for r in rows if ADJR.has_replay(r)]      # adjudicated games were killed: no .rep
    bad = [r for r in rows if r.get("won") is not True]
    win = sorted([r for r in rows if r.get("won") is True], key=lambda r: r.get("length_s") or 0)
    pick = bad[: k // 2]
    need = k - len(pick)
    if win and need:
        pick += [win[int(i * (len(win) - 1) / max(1, need - 1))] for i in range(need)]
    seen, out = set(), []
    for r in pick:
        if r["game"] not in seen:
            seen.add(r["game"])
            out.append(r)
    return out


def verify_and_bats(hosts, tag, level, dest, rows, bats_dir, model_label):
    pick = pick_for_bats(rows)
    # the CRC check runs on the idle VERIFY_HOST: the replays are sent there first
    vw = f"{HOME_GATE}/{tag}/{level_dir(level)}/work"
    ssh(VERIFY_HOST, f"mkdir -p {vw}")
    for r in pick:
        for rp in game_files(os.path.join(dest, r["host"], "work"), r["game"], ".rep") + game_files(os.path.join(dest, r["host"], "work"), r["game"], ".rep.wr.json"):
            subprocess.run(["scp", "-q", rp, f"{USER}@{VERIFY_HOST}.example.org:{vw}/"], stdin=subprocess.DEVNULL, check=False)
    ok = {}
    out = ssh(VERIFY_HOST, f"{HG} verify {tag} {level} x " + " ".join(str(r["game"]) for r in pick), check=False, timeout=3600)
    for ln in out.splitlines():
        m = re.match(r"g(\d+) (\S+) rc=(\d+) time=(?:Game Time: )?(\S*) mismatch=(\d+)", ln)
        if m:
            for r in pick:
                if r["game"] == int(m.group(1)):
                    ok[(r["host"], r["game"])] = (m.groups(), ln)
    os.makedirs(bats_dir, exist_ok=True)
    rep_dir = os.path.join(TRAINER, "UserData", "Replays")
    lines = []
    n = 0
    for r in pick:
        v = ok.get((r["host"], r["game"]))
        reps = game_files(os.path.join(dest, r["host"], "work"), r["game"], ".rep")
        if not v or not reps:
            lines.append(f"g{r['game']}: not verified, no bat")
            continue
        g, rc, tm, mm = v[0][1:], v[0][2], v[0][3], int(v[0][4])
        cur, tot = (tm.split("/") + [""])[:2] if "/" in tm else (tm, "")
        if mm != 0 or rc != "0" or not tm:
            lines.append(f"g{r['game']}: CRC check failed ({v[1]}), no bat")
            continue
        n += 1
        res = "WIN" if r.get("won") is True else "LOSS" if r.get("won") is False else "time-out"
        mins = int(round((r.get("length_s") or 0) / 60))
        rname = f"{model_label}_gate_{level_dir(level)}_g{r['game']}_{res.replace('-', '')}_{mins}min.rep"
        # (4 Nov) the .rep AND its .wr.json sidecar go to the PC, and the PC's own headless replay must reach the recorded end with 0 mismatches
        # before the bat exists (bot/replay_guard.py); the bats played without the sidecar showed a CRC mismatch at 51 s.
        lvl = re.split(r"[_+]", level)[0].capitalize()
        bname = f"{n}. {model_label} vs {lvl} AI g{r['game']} - {res} {mins}m.bat"
        why = replay_guard.publish(reps[0], rname, bats_dir, bname, ADJR.expected_end_s(r), need_sidecar=level != "easy")
        if why:
            n -= 1
            lines.append(f"g{r['game']}: PC replay check failed ({why}), no bat")
            continue
        lines.append(f"g{r['game']}: host CRC ok ({tm}), PC replay check ok -> {bname}")
    return lines


# ===================================================================================================== main

def pro_length(tag, games, par, fs, h=None, env="", wait=True, hg=HG):
    """bot.pro_length_eval (kept as it is) on a host whose /scratch/user/pld holds the source games (hostc, hostd, hostb); its measure --json
    is pulled after.  Started once: a run of this tag already going on the host is waited for, not started again.  wait=False only starts it."""
    h = h or PL_HOST
    done = lambda: "post-done" in ssh(h, f"cat {HOME_GATE}/{tag}/pl/pl.done 2>/dev/null", check=False)
    if done():
        log(f"{h}: pro-length eval already done")
        return
    running = ssh(h, f"pgrep -u {USER} -f '[h]ost_gate.sh pl {tag} ' || true", check=False).split()     # [h]: not this ssh's own shell
    if running:
        log(f"{h}: pro-length eval of {tag} already running (pid {' '.join(running)}): not started again")
    else:
        ssh(h, f"test -d /scratch/user/pld/src && test -f /scratch/user/pld/index.json")      # the take-over data must be on this host
        ssh(h, f"{env}setsid nohup nice -n 19 {hg} pl {tag} - {HOME_GATE}/models/{tag}.pt {games} {par} {fs} > {HOME_GATE}/{tag}_pl.out 2>&1 < /dev/null & echo started")
        log(f"{h}: pro-length take-over eval started ({games} games, {par} at once)")
    while wait and not done():
        time.sleep(60)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m bot.v7_gate", description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", help="checkpoint (.pt) to test")
    ap.add_argument("--tag", default="", help="short name (default: the model's folder or file name)")
    ap.add_argument("--hosts", default=HOSTS_DEFAULT)
    ap.add_argument("--games", type=int, default=0, help="games on the first rung (default: planned_games = 80%% power for every share item; later rungs play 60)")
    ap.add_argument("--parallel", type=int, default=0, help="games at once per host (default HOST_PAR: hosta 32, hostb 20, hostc 11, hostd 11)")
    ap.add_argument("--bats-dir", default="", help="folder for the CRC-verified bats (default: watch/<date> <tag> gate)")
    ap.add_argument("--stage", default="all", help="all | play | post | measure | report  (measure/report read what is already pulled)")
    ap.add_argument("--extra", default="", help="extra refusal_count arguments, e.g. a Policy flag A/B")
    ap.add_argument("--no-adjudicate", action="store_true", help="adjudication is ON by default (user, 4 Nov: refusal_count --adjudicate --adjudicate-audit 0.1, docs/ADJUDICATION.md); this turns it off")
    ap.add_argument("--no-plan", action="store_true", help="games without a plan (refusal_count --no-plan): only for the plan-matters comparison "
                                                            "and the 4 Nov no-plan v6 baseline; the gate plays with a plan by default")
    ap.add_argument("--tree", default="", help="a commit (sha, branch, HEAD): every host runs its code (git archive in /scratch/user/gate/trees)")
    ap.add_argument("--pl-games", type=int, default=30, help="pro-length take-over games (0 = not run)")
    ap.add_argument("--pl-F", default="600", help="hand-over moments, s")
    ap.add_argument("--pl-host", default=PL_HOST, help="host of the take-over eval: one with /scratch/user/pld (hostc, hostd, hostb)")
    ap.add_argument("--pl-par", type=int, default=8, help="take-over games at once")
    ap.add_argument("--no-plan-eval", action="store_true")
    ap.add_argument("--no-open", action="store_true")
    ap.add_argument("--no-bats", action="store_true")
    ap.add_argument("--list", action="store_true", help="print the item table and exit")
    ap.add_argument("--power", action="store_true", help="print delta and the games needed per item (80%% power) and exit")
    ap.add_argument("--n-cap", type=int, default=N_CAP_GAMES, help="games per model the gate will play; items needing more get a wider delta")
    ap.add_argument("--rebuild-ref", action="store_true")
    ap.add_argument("--dispatch", action="store_true", help="games and post step through the central pull dispatcher (bot/dispatch.py) instead of the static split")
    ap.add_argument("--sprt", action="store_true", help="early-stopping gate: Wald SPRT on the win rate of --level (time-out = loss), games in waves "
                                                         "through the dispatcher, stops at the decision or --sprt-cap games; needs --baseline")
    ap.add_argument("--baseline", type=float, default=None, help="--sprt: the baseline win rate (H0: p = baseline; H1: p = baseline + --sprt-delta)")
    ap.add_argument("--level", default=LADDER[-1], help="--sprt: the opponent level (default hard_nocheat+oil)")
    ap.add_argument("--play-exe", default="", help="the play engine on the hosts (WARROOM_PLAY_EXE), a name from preflight.PLAY_ENGINES; default: the aggro6 build for a hard_aggro level, else the hosts' default")
    ap.add_argument("--fixed-n", type=int, default=0, help="play seeds 0..N-1 of --level only (not SPRT, no ladder, no post): the seeds the tag already has are kept, "
                    "the rest are played by the dispatcher; prints W/L/T over the N rows (one row per seed, bot.gate_dispatch.HOST_RANK rule)")
    ap.add_argument("--host-par", default="", help="(5 Nov) --sprt: game slots per host, 'hosta=44,hostb=20,...' (gate_dispatch.game_caps); "
                                                  "the hosts not named keep --parallel or HOST_PAR")
    ap.add_argument("--sprt-cap", type=int, default=60)
    ap.add_argument("--sprt-min-games", type=int, default=12, help="--sprt: no PASS/FAIL decision before this many valid games")
    ap.add_argument("--sprt-delta", type=float, default=0.15)
    ap.add_argument("--sprt-alpha", type=float, default=0.1)
    ap.add_argument("--sprt-beta", type=float, default=0.1)
    ap.add_argument("--sprt-wave", type=int, default=16, help="games in flight at once across the hosts")
    ap.add_argument("--partial-post", action="store_true", help="go on when the post step failed on a host or games lack their npz, trace or "
                                                                 "re-score: the items are over the k games that have them, the table says k of n")
    a = ap.parse_args(argv)
    if a.power:
        n, t = planned_games(pro_reference(), a.n_cap)
        print(f"games per model: {n} (cap {a.n_cap})")
        for it, e in t.items():
            for w, d in e.items():
                print(f"{it:20s} {w[:1]} n_pro={d['n_pro']:3d} sd={d['sd']:.3f} spread={d['spread']:.3f} nominal={d['nominal']:.3f} delta={d['delta']:.3f} "
                      f"pro90half={d['pro_ci_half']:.3f} pro_limited={int(d['pro_limited'])} widened={int(d['widened'])} "
                      f"games@nominal={d['games_nominal']:.0f} games={d['games']:.0f}")
        return 0
    if a.list:
        for k, s in ITEMS.items():
            print(f"{k:20s} {s['d']:4s} {s['t']}  [{s['src']}]\n{'':25s}strict: {s['strict']}; lenient: {s['lenient']}")
        return 0
    if not a.model:
        ap.error("--model is required")
    model = os.path.abspath(a.model)
    tag = a.tag or (os.path.basename(os.path.dirname(model)) if os.path.basename(model) == "last.pt" else os.path.splitext(os.path.basename(model))[0])
    hosts = a.hosts.split(",")
    out_root = os.path.join(WRB, "gate", tag)
    os.makedirs(out_root, exist_ok=True)
    rows_by_level, dests = {}, {}
    n_first = a.games or planned_games(pro_reference(force=a.rebuild_ref), a.n_cap)[0]
    log(f"games on the first rung: {n_first} (80% power for every share item at its delta); later rungs {LADDER_GAMES}")
    extra = (a.extra + " --no-plan").strip() if a.no_plan and "--no-plan" not in a.extra.split() else a.extra
    env, hg = "", HG
    prov_path = os.path.join(out_root, "gate_provenance.json")
    old_prov = json.load(open(prov_path)) if os.path.isfile(prov_path) else None
    prov = old_prov
    if old_prov:                        # a later stage of a tag keeps its tree and take-over host unless they are given
        if not a.tree and old_prov.get("tree"):
            a.tree = old_prov["tree"]
            log(f"{tag}: its tree {a.tree[:12]} (gate_provenance.json)")
        if a.pl_host == PL_HOST and old_prov.get("pl_host"):
            a.pl_host = old_prov["pl_host"]
        if not a.extra and not a.no_plan and old_prov.get("extra"):
            extra = old_prov["extra"]
            log(f"{tag}: its refusal_count arguments '{extra}' (gate_provenance.json)")
    extra = settle_extra(extra, a.no_adjudicate, (old_prov or {}).get("extra"), old_prov is None)
    if extra != (old_prov or {}).get("extra") and old_prov is not None and a.stage in ("all", "play", "post"):
        log(f"{tag}: refusal_count arguments now '{extra}'")
    if a.stage in ("all", "play", "post"):
        head = _git("rev-parse", "HEAD").stdout.strip()
        dirty = len(_git("status", "--porcelain", "--untracked-files=no").stdout.splitlines())
        prov = {"model": model, "tag": tag, "extra": extra, "plan": "off" if "--no-plan" in extra.split() else "on", "hosts": hosts,
                "pl_host": a.pl_host, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "tree": None, "tree_dir": None, "tree_md5": None,
                "local_head": head, "local_modified_files": dirty}
        cfg = {}
        try:
            import torch
            cfg = torch.load(model, map_location="cpu", weights_only=False).get("cfg", {}) or {}
        except Exception as e:          # the gate itself does not need the cfg; the warnings below do
            log(f"cfg of {model} not read: {e}")
        prov["z_rep"] = cfg.get("z_rep") or "fixed"
        # everything checked BEFORE anything is pushed (a refused tag keeps its hosts' files as they were)
        tree = build_tree(a.tree) if a.tree else None
        src = os.path.join(tree[2], "tools", "gate") if tree else TOOLS
        libs = plan_libs()
        used = libs_used(prov["plan"], prov["z_rep"])
        missing = [k for k in used if k not in libs]
        if missing:
            raise SystemExit(f"the games (z_rep {prov['z_rep']}, plan {prov['plan']}) read {', '.join(missing)}, and there is none to push "
                             f"({', '.join(PLAN_LIBS[k][0] for k in missing)})")
        if old_prov:                    # a tag is one setting: its games, re-score and take-over eval all ran the same code, plans and model
            now = {"tree": tree[0] if tree else None, "plan": prov["plan"], "extra": extra, "tools": tool_md5s(src),
                   "plans": {k: libs[k][1] for k in used}, "model_md5": md5_local(model)}
            was = dict(old_prov, plans={k: m for k, m in (old_prov.get("plans") or {}).items() if k in used})
            diff = [k for k in now if was.get(k) != now[k]]
            if diff:
                raise SystemExit(f"{tag} was run with other {', '.join(diff)} ({prov_path}): use a new --tag, or the same settings")
        if tree:
            prov["tree"], prov["tree_local"], prov["tree_md5"] = tree[0], tree[2], tree[3]
            prov["tree_dir"] = push_tree(list(dict.fromkeys(hosts + [a.pl_host])), tree[0], tree[1], tree[3])
        prov.update(push_tools(list(dict.fromkeys(hosts + [a.pl_host, VERIFY_HOST])), model, tag, src, libs))
        prov["plans_used"] = list(used)
        if "plans_v7.npz" in used:
            if cfg.get("plans_v7_md5") and cfg["plans_v7_md5"] != libs["plans_v7.npz"][1]:
                log(f"WARNING: the model was trained with plans_v7 md5 {cfg['plans_v7_md5']}, play uses {libs['plans_v7.npz'][1]} "
                    f"({libs['plans_v7.npz'][0]})")
            prov["cfg_plans_v7_md5"] = cfg.get("plans_v7_md5")
        with open(prov_path, "w") as f:
            json.dump(prov, f, indent=1)
    if (prov or {}).get("tree_dir"):    # the tag's tree: its code is what the hosts import and its host_gate.sh what they run
        env = f"GATE_TREE={prov['tree_dir']} "
        hg = f"bash {prov['tree_dir']}/tools/gate/host_gate.sh"
    env += play_exe_env(a.level, a.play_exe, (prov or {}).get("tree_local"))
    if a.fixed_n:
        dispatch_level(hosts, tag, a.level, a.fixed_n, a.parallel, extra, env, hg, False, post=False)
        print(fixed_summary(hosts, tag, a.level, a.fixed_n))
        return 0
    if a.sprt:
        if a.baseline is None:
            ap.error("--sprt needs --baseline")
        bd = "" if a.no_bats else (a.bats_dir or os.path.join(WRB, "watch", f"{time.strftime('%Y-%m-%d')} {tag} sprt"))
        par = a.parallel
        if a.host_par:
            par = {h: int(n) for h, n in (kv.split("=") for kv in a.host_par.split(","))}
            par.update({h: a.parallel or HOST_PAR.get(h, 11) for h in hosts if h not in par})
        r = sprt_level(hosts, tag, a.level, par, extra, env, hg, a.baseline, a.sprt_cap, a.sprt_alpha, a.sprt_beta, a.sprt_delta,
                       a.sprt_wave, min_games=a.sprt_min_games, bats_dir=bd, label=tag)
        why = suspect_reason(out_root)
        if why:                         # no verdict of a tag with a SUSPECT.txt may be reported or registered as it stands
            r["suspect"], r["line"] = why, f"SUSPECT ({why}): " + r["line"]
        with open(os.path.join(out_root, f"sprt_{level_dir(a.level)}.json"), "w") as f:
            json.dump(r, f, indent=1)
        print(r["line"])
        for ln in r["bats"]:
            print("  bat: " + ln)
        return 0
    pl_thread = None
    if a.pl_games and a.stage == "play":        # started next to the games, not waited for (stage all / post waits for it)
        pro_length(tag, a.pl_games, a.pl_par, a.pl_F, a.pl_host, env, wait=False, hg=hg)
    if a.pl_games and a.stage in ("all", "post"):
        pl_thread = threading.Thread(target=pro_length, args=(tag, a.pl_games, a.pl_par, a.pl_F, a.pl_host, env, True, hg), daemon=True)
        pl_thread.start()
    prev_ok = True
    for lv in LADDER:
        dest = os.path.join(out_root, level_dir(lv))
        dests[lv] = dest
        n_lv = n_first if lv == LADDER[0] else LADDER_GAMES
        if a.dispatch and a.stage == "all" and prev_ok:
            dispatch_level(hosts, tag, lv, n_lv, a.parallel, extra, env, hg, a.partial_post, post=(lv == LADDER[0]))
        elif a.stage in ("all", "play") and prev_ok:
            play_level(hosts, tag, lv, n_lv, a.parallel, extra, env, hg)
        if a.stage in ("all", "post") and lv == LADDER[0] and not (a.dispatch and a.stage == "all"):
            post_level(hosts, tag, lv, a.parallel and 3, env, hg, a.partial_post)
        if a.stage in ("all", "play", "post", "measure"):
            if prev_ok:
                pull(hosts, tag, lv, dest)
        rows, seen = [], set()
        for h in (sorted(os.listdir(dest)) if os.path.isdir(dest) else []):
            p = os.path.join(dest, h, "res.jsonl")
            if os.path.isfile(p):
                new = [r for r in read_rows(p) if r.get("game") not in seen]
                seen |= {r.get("game") for r in new}
                rows += [dict(r, host=h) for r in new]
        if rows:
            rows_by_level[lv] = rows
        w = sum(r.get("won") is True for r in rows if r.get("game", 0) < LADDER_GAMES)
        prev_ok = bool(rows) and sum(r.get("game", 0) < LADDER_GAMES for r in rows) >= LADDER_GAMES and w / LADDER_GAMES >= WIN_RULE
    if a.stage == "play":
        return 0
    if pl_thread:
        pl_thread.join()
    if a.stage in ("all", "post", "measure"):
        pl_host = (prov or {}).get("pl_host") or a.pl_host
        subprocess.run(["scp", "-q", f"{USER}@{pl_host}.example.org:{HOME_GATE}/{tag}/pl/measure.json", os.path.join(out_root, "pl_measure.json")], stdin=subprocess.DEVNULL, check=False)
    ref = pro_reference(force=a.rebuild_ref)
    bvals, _, cov = bot_values(dests[LADDER[0]], LADDER[0], a.partial_post) if rows_by_level.get(LADDER[0]) else ({}, [], None)
    results = run_items(bvals, ref, a.n_cap)
    results["_coverage"] = cov
    results.update(ladder_items(rows_by_level, LADDER_GAMES))
    pz = os.path.join(out_root, "plan", "zdiag_held.npz")
    if not a.no_plan_eval and not os.path.isfile(pz) and a.stage in ("all", "measure") and not pc_gpu_free():
        log(f"GeneralsOnline is open: plan_matters (zdiag_eval on the PC GPU) is not run; once it is closed: --stage measure --tag {tag}")
    elif not a.no_plan_eval and not os.path.isfile(pz) and a.stage in ("all", "measure"):
        ztree = (prov or {}).get("tree_local") or ROOT           # --tree: the commit's zdiag_eval.py and bot (its local copy)
        zenv = dict(os.environ, GATE_MODEL=model, GATE_OUT=os.path.dirname(pz), GATE_TREE=ztree)
        os.makedirs(os.path.dirname(pz), exist_ok=True)
        subprocess.run([GPU_PY, os.path.join(ztree, "tools", "gate", "zdiag_eval.py"), "--set", "held", "--chunk", "3"], env=zenv, check=False)
    results["plan_matters"] = plan_matters(pz)
    results["feature_carryover"] = carryover(model)
    results.update(pro_length_items(os.path.join(out_root, "pl_measure.json")))
    txt = table(results)
    fails = [k for k in ITEMS if results.get(k, {}).get("verdict") != "PASS"]
    part = bool(cov) and cov["k"] < cov["n"]           # --partial-post: a measurement of part of the games is no gate verdict
    summary = (f"\n{len(ITEMS) - len(fails)} PASS, {len(fails)} FAIL of {len(ITEMS)} items; model {model}\n"
               f"GATE: {'INCOMPLETE' if part else 'PASS' if not fails else 'FAIL'}")
    if cov:
        summary += (f"\npost coverage: {cov['k']} of {cov['n']} games have their npz, trace and re-score"
                    + (f" (--partial-post: the items from the replays are over those {cov['k']} games)" if part else ""))
    print(txt + summary)
    with open(os.path.join(out_root, "gate_result.json"), "w") as f:
        json.dump(dict(results, _provenance=prov), f, indent=1, default=str)
    with open(os.path.join(out_root, "gate_table.txt"), "w", encoding="utf-8") as f:
        f.write(txt + summary + "\n")
    if a.stage == "all" and not a.no_bats and rows_by_level.get(LADDER[0]):
        day = datetime.date.today().isoformat()
        bats = a.bats_dir or os.path.join(WRB, "watch", f"{day} {tag} gate")
        lines = verify_and_bats(hosts, tag, LADDER[0], dests[LADDER[0]], rows_by_level[LADDER[0]], bats, tag)
        print("\n".join(lines))
        if not a.no_open and os.path.isdir(bats):
            os.startfile(bats)
    return 0 if not fails and not part else 1


if __name__ == "__main__":
    sys.exit(main())
