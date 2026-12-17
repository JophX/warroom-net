"""M1 throughput and legality gates: many games through the bridge at once.

N trainers run hidden lockstep games (the test bot against Easy, different seeds and maps), one Python process
answers all of them round-robin. Reports aggregate frames per second through the bridge and every refused order
by reason (from each game's bridge log line). Gates: >= 8,000 frames/s with 10 workers; zero refused orders
over 2M frames for a policy that respects the masks.

    python -m bot.bench --workers 10 --minutes 6
"""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import bridge as B, ladder  # noqa: E402

LOG = os.path.join(ladder.TRAINER, "UserData", "WarRoom", "bridge.log")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m bot.bench")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--minutes", type=float, default=6)
    ap.add_argument("--exe", default=os.path.join(ladder.TRAINER, "WarRoomTrainer.exe"))
    ap.add_argument("--seed", type=int, default=1000)
    args = ap.parse_args(argv)
    out = os.path.join(ladder.OUT, "bench")
    os.makedirs(out, exist_ok=True)
    log_start = os.path.getsize(LOG) if os.path.isfile(LOG) else 0
    procs, envs = [], []
    factions = ["FactionAmerica", "FactionChina", "FactionGLA"]
    for i in range(args.workers):
        tag = f"bench{i}"
        d = {"title": "bench", "map": ladder.MAPS[i % len(ladder.MAPS)], "faction": "FactionAmerica", "observer": True,
             "end_on_win": True, "max_s": args.minutes * 60, "seed": args.seed + i, "you_slot": 0, "holograms": False,
             "steps": [], "session": os.path.join(out, f"{tag}.session.json"),
             "bots": [{"slot": 1, "faction": factions[i % 3], "start": 0, "color": 2}],
             "ais": [{"slot": 2, "level": "easy", "faction": factions[(i + 1) % 3], "start": 1, "color": 1}]}
        dp = os.path.join(out, f"{tag}.drill.json")
        with open(dp, "w", encoding="utf-8") as f:
            json.dump(d, f)
        procs.append(subprocess.Popen([args.exe, "-wrdrill", dp, "-nologo", "-win", "-xres", "800", "-yres", "600",
                                       "-wrhidden", "-noaudio", "-wrfast", "-wrgym", tag], cwd=ladder.TRAINER,
                                      creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS))
    for i in range(args.workers):
        envs.append(B.Env(f"bench{i}"))
    names = B.templates()
    rngs = [random.Random(args.seed + i) for i in range(args.workers)]
    first = [None] * args.workers
    last = [0] * args.workers
    done = [False] * args.workers
    decisions = 0
    t0 = None
    import struct
    while not all(done):
        progressed = False
        for i, env in enumerate(envs):
            if done[i]:
                continue
            h = env.header()
            if h["obs_seq"] == env.seen:
                if procs[i].poll() is not None:
                    done[i] = True
                continue
            obs = env.observe(alive=lambda: procs[i].poll() is None)
            progressed = True
            if obs is None:
                done[i] = True
                continue
            f = obs.header["frame"]
            if first[i] is None:
                first[i] = (f, time.time())
                t0 = t0 or time.time()
            last[i] = f
            env.act(B.random_policy(obs, rngs[i], names))
            decisions += 1
        if not progressed:
            time.sleep(0.0005)
    wall = time.time() - t0
    for p in procs:
        p.wait(timeout=120)
    frames = sum(last[i] - (first[i][0] if first[i] else 0) for i in range(args.workers))
    with open(LOG, encoding="utf-8") as f:
        f.seek(log_start)
        everything = f.read().splitlines()
        lines = [l for l in everything if l.startswith("env bench")]
        details = [l for l in everything if l.startswith("  ")]
    reasons = Counter()
    for l in lines:
        for part in l.split(":", 1)[1].split():
            pass
        for k, v in [kv.rsplit("=", 1) for kv in l.split(": ", 1)[1].replace("can't ", "cant_").replace("no units", "no_units")
                     .replace("bad target", "bad_target").replace("outside the map", "outside_map").split()]:
            reasons[k] += int(v)
    print(f"{args.workers} games, {frames:,} frames in {wall:.0f} s: {frames / wall:,.0f} frames/s through the bridge; "
          f"{decisions:,} decisions ({decisions / wall:,.0f}/s)")
    print("orders:", dict(reasons))
    for l in details[:20]:
        print(l)


if __name__ == "__main__":
    sys.exit(main())
