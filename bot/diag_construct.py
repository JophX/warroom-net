"""Why the bot builds duplicates: at every construct order, what it could already see.

    venv\\Scripts\\python -m bot.diag_construct --model D:\\WarRoomEngine\\bot\\models\\d2C\\best.pt --games 4

For each construct order: the template, how many of it the bot already had (finished / under construction), how
many of its workers had a job, and whether the worker it chose was already on a job (a new order pulls it off).
The same table from top players' replays shows what they do in the same situations.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import bridge as B, d2_video as D2, obs_spec as S  # noqa: E402
from bot.eval_opening import frames_npz  # noqa: E402

E = S.ENTITY.index
CONSTRUCT = S.ORDERS.index("construct")


def situation(ent, ids, units, tmpl, names):
    own = ent[:, E("relation")] == 0
    st = own & (ent[:, E("structure")] == 1)
    same = st & (ent[:, E("template")] == tmpl)
    done = int((same & (ent[:, E("built")] >= 1)).sum())
    building = int((same & (ent[:, E("built")] < 1)).sum())
    workers = own & (ent[:, E("worker")] == 1) & (ent[:, E("structure")] == 0)
    busy = int((workers & (ent[:, E("building")] > 0)).sum())
    chosen_busy = any(0 <= u < len(ent) and ent[u, E("building")] > 0 for u in units)
    return {"tmpl": names[tmpl][0] if tmpl >= 0 else "?", "had": done, "under_construction": building,
            "workers": int(workers.sum()), "busy": busy, "pulled_off_job": chosen_busy}


def summarize(rows, label):
    n = len(rows)
    if not n:
        print(label, "no construct orders")
        return
    pulled = sum(r["pulled_off_job"] for r in rows)
    dup = sum(r["under_construction"] > 0 for r in rows)
    print(f"{label}: {n} construct orders; worker pulled off a job {pulled} ({pulled / n:.0%}); "
          f"same building already under construction {dup} ({dup / n:.0%})")
    c = Counter((r["tmpl"].replace("America", ""), r["had"], r["under_construction"]) for r in rows)
    print("   (building, already had, already under construction): " +
          ", ".join(f"{k}: {v}" for k, v in c.most_common(12)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=r"D:\WarRoomEngine\bot\models\d2C\best.pt")
    ap.add_argument("--games", type=int, default=4)
    args = ap.parse_args(argv)
    names = B.templates()
    # top USA players: every construct order in the first 4:30
    pro = []
    for p in sorted(glob.glob(os.path.join(D2.DATA, "*.npz"))):
        d = np.load(p)
        if int(d["scalars"][0][S.SCALAR.index("faction")]) != D2.USA:
            continue
        for i, (f, ent, ids) in enumerate(frames_npz(d)):
            if d["type"][i] == CONSTRUCT and d["tmpl"][i] >= 0:
                pro.append(situation(ent, ids, [u for u in d["units"][i] if u >= 0], int(d["tmpl"][i]), names))
    summarize(pro, "TOP USA PLAYERS")
    out = r"D:\WarRoomEngine\bot\tmp\diag_construct"
    os.makedirs(out, exist_ok=True)
    bot = []
    for g in range(args.games):
        drill = {"title": "diag", "map": D2.VENDETTA, "faction": "FactionAmerica", "observer": True, "end_on_win": True,
                 "max_s": 270, "seed": 1000 + g, "you_slot": 0, "holograms": False, "steps": [],
                 "session": os.path.join(out, f"g{g}.session.json"),
                 "bots": [{"slot": 1, "faction": "FactionAmerica", "start": g % 2, "color": 2}],
                 "ais": [{"slot": 2, "level": "easy", "faction": "FactionGLA", "start": 1 - g % 2, "color": 1}]}
        for f, obs, orders, _ in D2.play(drill, out, f"dc{g}", False, args.model, seed=g):
            o = orders[0]
            if o.type == "construct" and o.tmpl >= 0:
                bot.append(situation(obs.entities, obs.ids, o.units, o.tmpl, names))
    summarize(bot, "BOT")


if __name__ == "__main__":
    sys.exit(main())
