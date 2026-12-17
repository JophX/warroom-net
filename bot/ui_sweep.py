"""Parity sweep of the UI-legality mask against the guard, on real game states (31 Oct, the rule).

For N real states (pro replay frames, extraction mode) the trainer (WarRoomTrainer_ui.exe, WARROOM_LEGAL_SWEEP) takes every own object
and every order type, sends the order through the real dispatch path in a dry run (guard on), and compares the verdict with the
legal block it wrote into the observation (what Python reads):
  SOUND violation  the guard lets the order through but the mask says no   (the bot could never draw a legal order)   target 0
  TIGHT gap        the mask says yes but the guard refuses the same order   (the bot would draw an illegal order)     target 0
  PAIR-*           the same for (actor, target, type) against the per-target mask (legal_tgt)
Also the cost per observation (ms_build: building the legal block).

    python -m bot.ui_sweep --games 6 --every 20
"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import gate_engine as G, ladder  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m bot.ui_sweep")
    ap.add_argument("--games", type=int, default=6)
    ap.add_argument("--parallel", type=int, default=3)
    ap.add_argument("--every", type=int, default=20, help="sweep every n-th extracted frame")
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--exe", default="WarRoomTrainer_ui.exe")
    args = ap.parse_args(argv)
    from concurrent.futures import ThreadPoolExecutor, as_completed
    G.EXE = os.path.join(ladder.TRAINER, args.exe)
    work = os.path.join(G.OUT, "ui_sweep")
    os.makedirs(work, exist_ok=True)
    for f in glob.glob(os.path.join(work, "sweep_*.jsonl")):
        os.remove(f)
    counter = itertools.count()
    real_run = subprocess.run

    def run(cmd, **kw):
        env = dict(kw.get("env") or os.environ)
        env.update({"WARROOM_LEGAL": "1", "WARROOM_UI_AUDIT": "1", "WARROOM_LEGAL_SWEEP_EVERY": str(args.every),
                    "WARROOM_LEGAL_SWEEP": os.path.join(work, f"sweep_{next(counter)}.jsonl")})
        kw["env"] = env
        return real_run(cmd, **kw)

    G.subprocess.run = run
    files = sorted(glob.glob(os.path.join(G.DATA, "*.npz")))
    games = sorted({os.path.basename(f).split("_")[0] for f in files})[args.skip::args.step][: args.games]
    todo = [f for f in files if os.path.basename(f).split("_")[0] in set(games)]
    with ThreadPoolExecutor(args.parallel) as ex:
        for fu in as_completed([ex.submit(G.one_game, f, work) for f in todo]):
            try:
                fu.result()
            except Exception as e:  # noqa: BLE001
                print("failed:", e, flush=True)
    tot = dict(states=0, obj_tests=0, obj_sound=0, obj_tight=0, obj_other=0, pair_tests=0, pair_sound=0, pair_tight=0)
    ms_build, ms_sweep, rows, examples, regress = [], [], [], [], []
    size_acc, size_ill = {}, {}
    for f in glob.glob(os.path.join(work, "sweep_*.jsonl")):
        for line in open(f, encoding="utf-8"):
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "size" in d:
                for tok in d["size"].split():
                    t_, a_, i_ = map(int, tok.split(":"))
                    size_acc[t_] = size_acc.get(t_, 0) + a_
                    size_ill[t_] = size_ill.get(t_, 0) + i_
                continue
            if "regress" in d:
                regress.append(d)
                continue
            tot["states"] += 1
            for k in list(tot)[1:]:
                tot[k] += d[k]
            ms_build.append(d["ms_build"])
            rows.append(d["rows"])
            if d["examples"]:
                examples.append((d["f"], d["examples"]))
    print(tot)
    from collections import Counter
    for (name, ok), n in sorted(Counter((d["regress"], d["pass"]) for d in regress).items()):
        print(f"  REGRESS {'PASS' if ok else 'FAIL'} x{n}: {name}")
    if ms_build:
        ms_build.sort()
        print(f"legal block cost per observation: mean {sum(ms_build) / len(ms_build):.2f} ms, median {ms_build[len(ms_build) // 2]:.2f}, "
              f"p95 {ms_build[int(len(ms_build) * .95)]:.2f}, max {ms_build[-1]:.2f} ms; rows per state mean {sum(rows) / len(rows):.0f}")
    from bot import obs_spec as S
    if size_acc:
        print("what the stack accepted before the guard (same order, guard off) and how much of it the UI would not allow:")
        for t_ in sorted(size_acc, key=lambda k: -size_ill.get(k, 0)):
            print(f"  {S.ORDERS[t_]:24s} accepted {size_acc[t_]:7d}   not UI-legal {size_ill[t_]:6d}  ({100 * size_ill[t_] / size_acc[t_]:.1f}%)")
    seen = set()
    for fr, ex_ in examples:
        for piece in ex_.split("; "):
            if piece and piece not in seen and len(seen) < 40:
                seen.add(piece)
                print("  ", piece, "(frame", fr, ")")


if __name__ == "__main__":
    main()
