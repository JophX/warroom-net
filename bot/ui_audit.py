"""UI-legality audit on real players' orders (31 Oct: "illegal moves should not be possible, full stop").

Every order a top player gave in a replay was given with the real mouse and keyboard, so it is UI-legal by construction. This runs
those orders through the trainer's structural guard (WarRoomLegal.cpp, built into WarRoomTrainer_ui.exe) in a dry run
(WARROOM_UI_AUDIT=1: the guard also runs when the messages go to a sink). Any order the guard refuses ("ui: <reason>" in the
gate record's `why`) is a FALSE REFUSAL of the guard (or a label that does not describe the gesture): the number to drive to 0.
It does not measure the other direction (an illegal order allowed); the regression cases in bot/ui_regress.py do.

    python -m bot.ui_audit --games 12 --parallel 3
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import gate_engine as G, ladder, obs_spec as S  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m bot.ui_audit")
    ap.add_argument("--games", type=int, default=12)
    ap.add_argument("--parallel", type=int, default=3)
    ap.add_argument("--data", default=G.DATA)
    ap.add_argument("--exe", default="WarRoomTrainer_ui.exe")
    ap.add_argument("--skip", type=int, default=0, help="games to skip (a different sample)")
    ap.add_argument("--step", type=int, default=1, help="take every step-th game")
    args = ap.parse_args(argv)
    G.EXE = os.path.join(ladder.TRAINER, args.exe)
    os.environ["WARROOM_UI_AUDIT"] = "1"
    work = os.path.join(G.OUT, "ui_audit")
    os.makedirs(work, exist_ok=True)
    files = sorted(glob.glob(os.path.join(args.data, "*.npz")))
    games = sorted({os.path.basename(f).split("_")[0] for f in files})[args.skip::args.step][: args.games]
    todo = [f for f in files if os.path.basename(f).split("_")[0] in set(games)]
    res = []
    with ThreadPoolExecutor(args.parallel) as ex:
        futs = [ex.submit(G.one_game, f, work) for f in todo]
        for fu in as_completed(futs):
            try:
                res.append(fu.result())
            except Exception as e:  # noqa: BLE001
                print("failed:", e, flush=True)
    tot, bad = Counter(), Counter()
    why = defaultdict(Counter)
    examples = {}
    detail = Counter()
    for r in res:
        for d, rec in zip(r.get("decs", []), r.get("recs", [])):
            pass
        for rec in r.get("recs", []):
            if rec.get("g") != 2:
                continue
            name = S.ORDERS[rec["type"]]
            tot[name] += 1
            w = rec.get("why", "")
            if w.startswith("ui: "):
                bad[name] += 1
                why[name][w[4:].split(" | ")[0]] += 1
                detail[(name, w[4:])] += 1
                examples.setdefault((name, w[4:]), (r["game"], rec["f"]))
    print(f"{len(res)} player-games, {sum(tot.values())} pro orders dry-run through the guard")
    print(f"{'order':26s} {'orders':>7s} {'refused':>8s}  reasons")
    for name, n in tot.most_common():
        print(f"{name:26s} {n:7d} {bad[name]:8d}  {dict(why[name])}")
    print("total refused", sum(bad.values()), f"({100 * sum(bad.values()) / max(1, sum(tot.values())):.2f}%)")
    for (name, w), n in detail.most_common(60):
        g, f = examples[(name, w)]
        print(f"{n:4d} {name}: {w}   (e.g. game {g} frame {f})")


if __name__ == "__main__":
    main()
