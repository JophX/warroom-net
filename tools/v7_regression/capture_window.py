# Game logic runs 60 frames per second; every frame -> second conversion here divides by 60.
"""Zero-income games (5 Nov, docs/V7_REGRESSION.md round 2): at each of the bot's decisions, the engine's own state of the Capture
Building button (the bot's observation, re-simulated by rs_extract into the pros' npz format; buttons.STATES), so a mask or decode
bug (button available, order never possible) is told apart from a learned choice (button available, the bot did something else).

    python capture_window.py NPZ_DIR [zero game ids, comma separated]

Per game: when the button was first 'available' (affordable, legal), how many decisions the bot took while it was and what types,
when it turned 'no_money', when the upgrade was owned; and whether queue_upgrade was in the order mask at those decisions.
"""
import collections
import glob
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from bot import obs_spec as S  # noqa: E402
from bot import buttons as BT  # noqa: E402

CAPTURE = 80                  # Upgrade_InfantryCaptureBuilding in the upgrades vocabulary (UserData/WarRoom/upgrades.json)
d = sys.argv[1]
zero = {int(x) for x in sys.argv[2].split(",")} if len(sys.argv) > 2 else set()
QU = S.ORDERS.index("queue_upgrade")
for f in sorted(glob.glob(os.path.join(d, "g*.npz")), key=lambda x: int(re.findall(r"\d+", os.path.basename(x))[0])):
    g = int(re.findall(r"\d+", os.path.basename(f))[0])
    z = np.load(f, allow_pickle=True)
    t = z["frame"] / 60
    k = (z["btn_kind"] == BT.KINDS["upgrade"]) & (z["btn_idx"] == CAPTURE)
    st = np.where(k.any(1), (z["btn_state"] * k).max(1), 0)
    have = z["upgrades"][:, CAPTURE] > 0
    typ = [S.ORDERS[int(x)] for x in z["type"]]
    av = [i for i in np.nonzero(st == BT.CODE["available"])[0] if not have[i]]
    nm = np.nonzero(st == BT.CODE["no_money"])[0]
    qu_open = sum(int(z["order_mask"][i, QU]) for i in av)
    tc = collections.Counter(typ[i] for i in av)
    print(f"g{g:<3d}{'ZERO' if g in zero else '    '} available {len(av):3d} decisions from {t[av[0]] if av else None!s:>6} s "
          f"(queue_upgrade in mask at {qu_open}); types then {dict(tc.most_common(5))}; no_money from "
          f"{round(t[nm[0]]) if len(nm) else None}; owned from {round(t[np.nonzero(have)[0][0]]) if have.any() else None}")
