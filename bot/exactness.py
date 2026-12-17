"""Does the trainer still replay GeneralsOnline games exactly? (the M0 gate's second half; M3 maps versions by it)

War Room's measuring job (warroom/statefx.py) has replayed ~1,800 games to 8:10 and stored, per game, whether our
build drifted from it. This replays a sample of those games again with the current build, the same way, and
compares game by game: an engine change that only touches the trainer must leave every verdict as it was.

    python -m bot.exactness --exact 60 --drift 20 --parallel 8
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from warroom import trainer  # noqa: E402

STORE = r"C:\WarRoomBot\Trainer\UserData\WarRoom\statefx.json"
PRO_REPLAYS = r"D:\WarRoomEngine\wrdata\builds\replays"    # the test copy of the top players' replays
MEASURE_S = 490                                            # as the measuring job replays them
OUT = r"D:\WarRoomEngine\bot\exactness"


def sample(n_exact: int, n_drift: int, seed: int) -> list[tuple[str, str, bool]]:
    """(key, replay path, drifted before) for top players' games whose replay is still on disk."""
    with open(STORE, encoding="utf-8") as f:
        games = json.load(f)["games"]
    exact, drift = [], []
    for key, rec in games.items():
        if not key.startswith("pro_"):
            continue
        path = os.path.join(PRO_REPLAYS, key[4:] + ".rep.gz")
        if not os.path.isfile(path):
            continue
        if rec.get("error") == "drifted from the replay":
            drift.append((key, path, True))
        elif not rec.get("error"):
            exact.append((key, path, False))
    rng = random.Random(seed)
    return rng.sample(exact, min(n_exact, len(exact))) + rng.sample(drift, min(n_drift, len(drift)))


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m bot.exactness")
    p.add_argument("--exact", type=int, default=60)
    p.add_argument("--drift", type=int, default=20)
    p.add_argument("--parallel", type=int, default=8)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args(argv)
    games = sample(args.exact, args.drift, args.seed)
    t0 = time.time()

    def one(g):
        key, path, before = g
        try:
            st = trainer.replay_state(path, f"m0x_{key}", stop_s=MEASURE_S, every=600, idle=True)
            return key, before, bool(st.get("mismatch")), None
        except Exception as e:
            return key, before, None, f"{type(e).__name__}: {e}"[:160]

    with ThreadPoolExecutor(max_workers=args.parallel) as ex:
        rows = list(ex.map(one, games))
    tally = Counter((before, now) for _, before, now, err in rows if err is None)
    errors = [(k, err) for k, _, _, err in rows if err]
    changed = [k for k, before, now, err in rows if err is None and before != now]
    os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, time.strftime("exactness_%Y%m%d_%H%M%S.json"))
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"rows": rows, "changed": changed, "errors": errors}, f, indent=1)
    print(f"{len(rows)} games in {time.time() - t0:.0f} s")
    print(f"exact before -> exact now: {tally[(False, False)]}, -> drifted now: {tally[(False, True)]}")
    print(f"drifted before -> drifted now: {tally[(True, True)]}, -> exact now: {tally[(True, False)]}")
    print(f"verdicts changed: {len(changed)} {changed[:10]}; errors: {len(errors)} {errors[:3]}")
    print(out)


if __name__ == "__main__":
    sys.exit(main())
