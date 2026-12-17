"""Does the same game come out the same on the PC and on hosta (Plan v2, P1)? One checkpoint, one seed, on the CPU on both
machines; every decision is logged with a hash of what the game showed and of what the model ordered.

    python -m bot.parity_check run --model <checkpoint> --out <decisions.jsonl> [--decisions 1000]
    python -m bot.parity_check compare <pc.jsonl> <hosta.jsonl>

The two hashes separate the causes. A different view hash means the game itself came out differently (Windows against
Wine); the same view with different orders means the model did (torch builds, CPU instruction sets).
"""
import argparse
import dataclasses
import hashlib
import json
import os
import sys
import time

import numpy as np

from bot import bridge as B
from bot import d2_video as D2
from bot import ladder
from bot.imitate import Policy, map_name_of


def view_hash(obs) -> str:
    h = hashlib.md5()
    h.update(np.asarray(obs.ids).tobytes())
    h.update(np.asarray(obs.entities).tobytes())
    return h.hexdigest()[:16]


def orders_hash(orders: list) -> tuple[str, str]:
    text = json.dumps([dataclasses.asdict(o) for o in orders], sort_keys=True, default=float)
    return hashlib.md5(text.encode()).hexdigest()[:16], ",".join(o.type for o in orders)


def run(args) -> int:
    os.makedirs(args.work, exist_ok=True)
    g = args.game
    script = [json.loads(x)["full"] for x in open(args.orders, encoding="utf-8")] if args.orders else None
    policy = None if script else Policy(args.model, device="cpu", seed=g, temperature=args.temperature, map_name=map_name_of(D2.VENDETTA)).act
    drill = {"title": "parity", "map": D2.VENDETTA, "faction": "FactionAmerica", "observer": True, "end_on_win": True,
             "max_s": 2400, "seed": 2000 + args.seed_offset + g, "you_slot": 0, "holograms": False, "steps": [],
             "session": os.path.join(args.work, "parity.session.json"),
             "bots": [{"slot": 1, "faction": "FactionAmerica", "start": g % 2, "color": 2}],
             "ais": [{"slot": 2, "level": args.level, "faction": ["FactionGLA", "FactionChina", "FactionAmerica"][g % 3], "start": 1 - g % 2, "color": 1}]}
    proc, env = B.start_trainer(drill, os.path.join(args.work, "parity.drill.json"), f"parity{os.getpid()}")
    n, t0 = 0, time.time()
    try:
        with open(args.out, "w", encoding="utf-8") as f:
            while n < args.decisions:
                obs = env.observe(timeout_s=600, alive=lambda: proc.poll() is None)
                if obs is None:
                    break
                if script and n >= len(script):
                    break
                orders = [B.Order(**o) for o in script[n]] if script else policy(obs)
                oh, types = orders_hash(orders)
                f.write(json.dumps({"n": n, "frame": obs.header["frame"], "view": view_hash(obs), "orders": oh, "types": types,
                                    "full": [dataclasses.asdict(o) for o in orders]}, default=float) + "\n")
                f.flush()
                env.act(orders)
                n += 1
    finally:
        if proc.poll() is None:
            proc.kill()
    print(f"{n} decisions in {time.time() - t0:.0f} s -> {args.out}")
    return 0


def compare(a: str, b: str) -> int:
    ra, rb = ([json.loads(x) for x in open(p, encoding="utf-8")] for p in (a, b))
    both = min(len(ra), len(rb))
    print(f"{len(ra)} and {len(rb)} decisions; comparing {both}")
    for i in range(both):
        x, y = ra[i], rb[i]
        if x["frame"] != y["frame"] or x["view"] != y["view"]:
            print(f"GAME differs first at decision {i}: frame {x['frame']} / {y['frame']}, view {x['view']} / {y['view']}")
            return 1
        if x["orders"] != y["orders"]:
            print(f"MODEL differs first at decision {i}, frame {x['frame']}: {x['types']} / {y['types']} (same view)")
            print(json.dumps(x.get("full"))[:600])
            print(json.dumps(y.get("full"))[:600])
            return 1
    print(f"identical over {both} decisions (last frame {ra[both - 1]['frame'] if both else 0})")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bot.parity_check")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", default="")
    r.add_argument("--out", required=True)
    r.add_argument("--work", default=os.path.join(ladder.ROOT, "eval", "parity"))
    r.add_argument("--decisions", type=int, default=1000)
    r.add_argument("--orders", default="", help="play another run's orders instead of the model: then any difference is the game's")
    r.add_argument("--game", type=int, default=0)
    r.add_argument("--level", default="easy")
    r.add_argument("--seed-offset", type=int, default=100)
    r.add_argument("--temperature", type=float, default=0.8)
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    args = ap.parse_args(argv)
    return run(args) if args.cmd == "run" else compare(args.a, args.b)


if __name__ == "__main__":
    sys.exit(main())
