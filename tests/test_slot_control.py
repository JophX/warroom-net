"""The slot controller (bot/roll.py SlotController; DESIGN_NOTES 3 Nov "staleness = match actors to the learner") on a synthetic run, no game, no
file from a run: 3 hosts of different speed, a learner slower than the actors at full slots, game lengths mixed 5-40 min (the longest are
time-outs), the staleness cap of 2 updates, finish-order taking of a quota per iteration.

(a) it converges: games arriving per iteration are within 15% of the games learned after a few iterations (the baseline without the controller
    arrives with ~2x the games the learner can use);
(b) the stale-drop share falls to ~0 (the baseline drops most games) and the time-out share among learned games equals their share among played
    games (no length bias; the baseline learns a different mix);
(c) it never kills a running game: every game that starts ends, with the wall time its length and its host's speed give; the runner (roll.py run) reads
    roll/SLOTS only as "start no game above it".

    python tests/test_slot_control.py      (or: python -m pytest tests/test_slot_control.py)
"""
from __future__ import annotations

import heapq
import os
import random
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from bot import roll  # noqa: E402

CEIL = {"i": 44, "s": 30, "p": 24}          # slots per host
SPEED = {"i": 1.0, "s": 1.6, "p": 0.8}      # wall minutes per game minute
QUOTA, CAP, LEARN_PER_GAME, LEARN_FIXED = 44, 2, 60.0, 60.0      # games per iteration, --max-staleness, learner seconds per kept game / per iteration
TIMEOUT_MIN = 40.0


def length(rng: random.Random) -> float:
    return TIMEOUT_MIN if rng.random() < 0.25 else rng.uniform(5.0, 35.0)      # minutes of game play; 25% run to the time-out


def simulate(control: bool, iters: int = 70, seed: int = 1) -> dict:
    rng = random.Random(seed)
    ctl = roll.SlotController(CEIL) if control else None
    eff = dict(CEIL)
    t, v, gid = 0.0, 0, 0
    run: list = []            # heap of (t_end, gid, host, v, len_min, t_start)
    live = {h: 0 for h in CEIL}
    queue: list = []          # finished games in finish order
    cnt = {"started": 0, "ended": 0}
    all_fin: list = []

    def fill(now: float) -> None:
        nonlocal gid
        for h in CEIL:
            while live[h] < eff[h]:
                ln = length(rng)
                gid += 1
                cnt["started"] += 1
                live[h] += 1
                heapq.heappush(run, (now + ln * 60 * SPEED[h] * (1 + 0.1 * rng.random()), gid, h, v, ln, now))

    def advance(to: float) -> None:
        while run and run[0][0] <= to:
            te, g, h, vv, ln, ts = heapq.heappop(run)
            live[h] -= 1
            cnt["ended"] += 1
            rec = {"t_done": te, "t_start": ts, "host": h, "v": vv, "len": ln, "to": ln >= TIMEOUT_MIN}
            queue.append(rec)
            all_fin.append(rec)
            fill(te)

    fill(0.0)
    t_prev, n_fin_prev = 0.0, 0
    rows = []
    for it in range(iters):
        while len(queue) < QUOTA:      # take() blocks until the quota is finished
            if not run:
                raise AssertionError("no game running and the quota is not reached")
            advance(run[0][0])
        t = max(t, queue[QUOTA - 1]["t_done"])
        sel, queue[:] = queue[:QUOTA], queue[QUOTA:]
        arrived = len(all_fin) - n_fin_prev      # games finished since the last take (pool.arrived)
        n_fin_prev = len(all_fin)
        drop = [r for r in sel if it - r["v"] > CAP]
        kept = [r for r in sel if it - r["v"] <= CAP]
        learn_s = LEARN_FIXED + LEARN_PER_GAME * len(kept)
        iter_s = t - t_prev
        t_prev = t
        advance(t + learn_s)
        t += learn_s
        if ctl is not None:
            walls: dict = {}
            for r in sel:
                walls.setdefault(r["host"], []).append(r["t_done"] - r["t_start"])
            eff = ctl.update(len(kept), learn_s, iter_s, walls, len(drop), arrived)
            fill(t)
        v = it + 1
        rows.append({"arr": arrived, "n_learned": len(kept), "drop": len(drop), "kept": kept, "eff": dict(eff), "live": dict(live)})
    return {"rows": rows, "all_fin": all_fin, "started": cnt["started"], "ended": cnt["ended"], "running": len(run)}


def summary(sim: dict, last: int = 40) -> dict:
    rows = sim["rows"][-last:]
    arr = [r["arr"] for r in rows]
    nl = [r["n_learned"] for r in rows]
    learned = [g for r in rows for g in r["kept"]]
    t0 = min(g["t_done"] for g in learned)
    window = [g for g in sim["all_fin"] if g["t_done"] >= t0]      # played (finished) in the same window
    return {"arrivals_mean": sum(arr) / len(arr), "n_learned_mean": sum(nl) / len(nl),
            "worst_ratio": max(abs(a - n) / max(1, n) for a, n in zip(arr, nl)),
            "drop_share": sum(r["drop"] for r in rows) / (QUOTA * len(rows)),
            "timeout_learned": sum(g["to"] for g in learned) / len(learned),
            "timeout_played": sum(g["to"] for g in window) / len(window),
            "slots_last": rows[-1]["eff"], "live_last": rows[-1]["live"]}


def test_converges_and_unbiased() -> None:
    simon, simoff = simulate(True), simulate(False)
    on, off = summary(simon), summary(simoff)
    print("controller on :", {k: (round(x, 3) if isinstance(x, float) else x) for k, x in on.items()})
    print("controller off:", {k: (round(x, 3) if isinstance(x, float) else x) for k, x in off.items()})
    for i in range(0, 14):
        r = simon["rows"][i]
        print(f"  it {i:2d}: arrivals {r['arr']:3d} learned {r['n_learned']:3d} dropped {r['drop']:3d} slots {r['eff']}")
    rows = simon["rows"][10:]
    arr, nl = sum(r["arr"] for r in rows) / len(rows), sum(r["n_learned"] for r in rows) / len(rows)
    # (a) a few iterations in, arrivals within 15% of the games learned (a mean over the window: single iterations scatter with the games' lengths)
    assert abs(arr - nl) <= 0.15 * nl, (arr, nl)
    assert abs(on["arrivals_mean"] - on["n_learned_mean"]) <= 0.15 * on["n_learned_mean"]
    assert off["arrivals_mean"] > 1.4 * off["n_learned_mean"], "the baseline is not over-supplied: the test would show nothing"
    # (b) drops ~0 against the baseline's; no length bias
    assert on["drop_share"] < 0.05 and off["drop_share"] > 0.4, (on["drop_share"], off["drop_share"])
    assert abs(on["timeout_learned"] - on["timeout_played"]) < 0.03, (on["timeout_learned"], on["timeout_played"])
    assert abs(off["timeout_learned"] - off["timeout_played"]) > abs(on["timeout_learned"] - on["timeout_played"]), "the baseline shows the bias"
    for h, n in on["slots_last"].items():
        assert 1 <= n <= CEIL[h]


def test_never_kills() -> None:
    sim = simulate(True)
    assert sim["started"] == sim["ended"] + sim["running"], "a running game vanished"
    over = [r for r in sim["rows"] if any(r["live"][h] > r["eff"][h] for h in CEIL)]
    print(f"iterations with more games running than the target (draining, none killed): {len(over)} of {len(sim['rows'])}")
    for g in sim["all_fin"]:      # every ended game ran its full length on its host
        assert g["t_done"] - g["t_start"] >= g["len"] * 60 * SPEED[g["host"]] - 1e-6


def test_runner_limit_file() -> None:
    with tempfile.TemporaryDirectory() as d:
        assert roll.read_slot_limit(d) > 10 ** 6                       # no file: no limit
        with open(os.path.join(d, "SLOTS"), "w") as f:
            f.write("0")
        assert roll.read_slot_limit(d) == 1                            # never below 1
        with open(os.path.join(d, "SLOTS"), "w") as f:
            f.write("17")
        assert roll.read_slot_limit(d) == 17


def test_controller_arithmetic() -> None:
    c = roll.SlotController({"a": 40, "b": 20})
    assert c.update(10, 100.0, 100.0, {}) == {"a": 40, "b": 20}       # no wall time yet: the ceilings
    t = c.update(10, 100.0, 100.0, {"a": [600.0] * 5, "b": [1200.0] * 5})
    assert t == {"a": 40, "b": 20}, t                                  # rate 0.1 > capacity 40/600 + 20/1200 = 0.0833: ceilings
    c = roll.SlotController({"a": 40, "b": 20})
    t = c.update(5, 100.0, 100.0, {"a": [600.0] * 5, "b": [1200.0] * 5})
    assert t == {"a": 24, "b": 12}, t                                  # f = 0.05 / 0.0833 = 0.6 of each ceiling


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
