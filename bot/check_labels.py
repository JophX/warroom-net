"""Label check on an extraction (28 Oct): before any training, every order type's labels must be there and must agree
with what the bot's own view says it can do.

    python -m bot.check_labels <extraction folder>

Per order type: how many; the share with each label it needs (units, target, point, template, power); the share
where the bot's order mask allows the type the player chose (a 0 there means the model could never copy that order);
for special powers, the share where the view shows the player owning that power, and owning it ready.
"""
from __future__ import annotations

import glob
import os
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import obs_spec as S  # noqa: E402
from bot.imitate import ENTITY_TARGET, POINT, POWERS, SCIENCE, TEMPLATE, WEAPON_SLOT  # noqa: E402

OT = {n: i for i, n in enumerate(S.ORDERS)}
NEEDS_UNITS = {OT[n] for n in S.ORDERS} - {OT[n] for n in ("noop", "buy_science", "cancel_construct")} - POWERS
TMPL = TEMPLATE | {OT["queue_upgrade"], OT["cancel_unit"], OT["cancel_upgrade"]}
ARG = POWERS | SCIENCE | WEAPON_SLOT


def main(folder: str):
    c = defaultdict(Counter)
    bad = defaultdict(list)
    files = sorted(glob.glob(os.path.join(folder, "*.npz")))
    for p in files:
        d = np.load(p)
        for i, t in enumerate(d["type"].astype(int)):
            g = c[t]
            g["n"] += 1
            ok_mask = bool(d["order_mask"][i][t])
            g["mask allows"] += ok_mask
            if not ok_mask and len(bad[t]) < 3:
                bad[t].append(f"{os.path.basename(p)} row {i} frame {int(d['frame'][i])}")
            if t in NEEDS_UNITS:
                g["needs units"] += 1
                g["has units"] += bool((d["units"][i] >= 0).any())
            if t in ENTITY_TARGET:
                g["needs target"] += 1
                g["has target"] += d["target"][i] >= 0
            if t in POINT:
                g["needs point"] += 1
                g["has point"] += d["x"][i] > -0.5
            if t in TMPL:
                g["needs template"] += 1
                g["has template"] += d["tmpl"][i] >= 0
            if t in ARG:
                g["needs power"] += 1
                pw = int(d["power"][i])
                g["has power"] += pw >= 0
                if t in POWERS and pw >= 0:
                    r = float(d["powers"][i][pw])
                    g["power owned"] += r >= 0
                    g["power ready"] += r >= 0.999
                if t in SCIENCE and pw >= 0:
                    g["science buyable"] += bool(d["sciences"][i][pw])
    pct = lambda a, b: f"{a / b:6.1%}" if b else "     -"
    print(f"{len(files)} player-games")
    print(f"  {'order':22s} {'n':>7s} {'mask ok':>8s} {'units':>7s} {'target':>7s} {'point':>7s} {'templ':>7s} {'power':>7s} {'owned':>7s} {'ready':>7s} {'buyable':>8s}")
    for t, g in sorted(c.items(), key=lambda kv: -kv[1]["n"]):
        print(f"  {S.ORDERS[t]:22s} {g['n']:7d} {pct(g['mask allows'], g['n']):>8s} {pct(g['has units'], g['needs units']):>7s} "
              f"{pct(g['has target'], g['needs target']):>7s} {pct(g['has point'], g['needs point']):>7s} "
              f"{pct(g['has template'], g['needs template']):>7s} {pct(g['has power'], g['needs power']):>7s} "
              f"{pct(g['power owned'], g['has power'] if t in POWERS else 0):>7s} {pct(g['power ready'], g['has power'] if t in POWERS else 0):>7s} "
              f"{pct(g['science buyable'], g['has power'] if t in SCIENCE else 0):>8s}")
    for t, ex in bad.items():
        print(f"  mask refuses {S.ORDERS[t]}: e.g. {ex}")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
