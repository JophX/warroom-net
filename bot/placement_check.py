"""How often the dispatcher's placement search moves a building, and how far (29 Oct).

The dispatcher moves a building it can't place where asked to the nearest legal spot on rings around it. This runs pro
games in dry-run (the orders are encoded and checked against the replay's own state, not sent) and reads, for every
construct order, how far the search moved it: grid mode (cell + sub-cell centre, as the model clicked before 29 Oct)
and offset mode (with the offset heads: what a perfect model sends).

    python -m bot.placement_check --games 60 --parallel 6
"""
import argparse
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from bot import jobs
from bot.imitate import OT

WORK = os.environ.get("WARROOM_PLACE_WORK", r"C:\WarRoomBot\eval\placement")      # (hosta: /scratch/user/placement)


def one(npz: str, k: int) -> dict:
    from bot import gate_engine as G
    work = os.path.join(WORK, f"w{k}")
    os.makedirs(work, exist_ok=True)
    out = {}
    for mode in ("dry", "dry_offset"):
        r = G.one_game(npz, work, proof=mode)
        out[mode] = [x.get("moved", -1.0) for x in r.get("recs", []) if x.get("g") == 2 and x.get("type") == OT["construct"]]
        if r.get("state") and os.path.isfile(r["state"]):
            os.remove(r["state"])
    return {"file": os.path.basename(npz), **out}


def main(argv=None):
    from bot.interface_proof import pick_varied
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=r"C:\WarRoomBot\data\all_maps_v4")
    ap.add_argument("--games", type=int, default=60)
    ap.add_argument("--parallel", type=int, default=6)
    ap.add_argument("--out", default=os.path.join(WORK, "placement.jsonl"))
    a = ap.parse_args(argv)
    os.makedirs(WORK, exist_ok=True)
    files = pick_varied(a.data, a.games)
    rows = []
    with ProcessPoolExecutor(a.parallel) as ex, open(a.out, "w", encoding="utf-8") as fo:
        futs = [ex.submit(one, f, k % a.parallel) for k, f in enumerate(files)]
        for n, fu in enumerate(as_completed(futs)):
            r = fu.result()
            rows.append(r)
            fo.write(json.dumps(r) + "\n")
            fo.flush()
            jobs.update("placement", "Placement search: how far it moves buildings", n + 1, len(files), "games")
    jobs.finish("placement")
    for mode in ("dry", "dry_offset"):
        mv = [m for r in rows for m in r[mode]]
        c = Counter("as asked" if m == -1 else "no legal spot" if m == -2 else "moved" for m in mv)
        moved = np.array([m for m in mv if m >= 0])
        print(f"{mode:10s} {len(mv)} construct orders: {dict(c)}"
              + (f"; moved: median {np.median(moved):.0f}, p90 {np.percentile(moved, 90):.0f}, max {moved.max():.0f} units; "
                 f"<= 4: {np.mean(moved <= 4):.0%}, <= 10: {np.mean(moved <= 10):.0%}" if len(moved) else ""))


if __name__ == "__main__":
    main()
