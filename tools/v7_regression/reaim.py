# Game logic runs 60 frames per second (memory: warroom-frames-gdb); every frame -> second conversion here divides by 60.
"""Per-unit re-command rate of move orders (bot game npz from rs_extract, or pro training npz): for each kept move, the time
since the same unit's previous order. usage: reaim.py GLOB [--keep] [--max N]"""
import sys, glob, collections
import numpy as np

pat = sys.argv[1]
use_keep = "--keep" in sys.argv
mx = int(sys.argv[sys.argv.index("--max") + 1]) if "--max" in sys.argv else 10 ** 9
if use_keep:
    sys.path.insert(0, r"C:\Users\you\WarRoom_v7")
    from bot import imitate as I
MOVE = 1  # obs_spec.ORDERS index of move (checked below against the file's labels when names are known)
gaps, prev_move, nm, dist = [], 0, 0, []
uniq_share = []
files = sorted(glob.glob(pat))[:mx]
for f in files:
    d = np.load(f, allow_pickle=True)
    if "side" in d.files and str(d["side"]) not in ("USA", "America"):
        continue
    typ, fr, ids, en = d["type"].astype(int), d["frame"].astype(int), d["ids"], d["ent_n"]
    off = np.concatenate([[0], np.cumsum(en)])
    U = d["units"]
    keep = np.ones(len(typ), bool)
    if use_keep:
        keep, _ = I.keep_rows(d, typ, upgrades=True)
        keep &= ~I.repeat_rows(d, typ, keep)
    last = {}
    mv_units = []
    for r in np.nonzero(keep)[0]:
        if typ[r] == 0:
            continue
        us = [int(ids[off[r] + x]) for x in U[r] if 0 <= x < en[r]]
        if typ[r] == MOVE:
            nm += 1
            g = [fr[r] - last[u][0] for u in us if u in last]
            if g:
                gaps.append(min(g) / 60)
                prev_move += any(last[u][1] == MOVE for u in us if u in last and fr[r] - last[u][0] <= 90)
            mv_units += us
        for u in us:
            last[u] = (fr[r], typ[r])
    if mv_units:
        c = collections.Counter(mv_units)
        uniq_share.append(max(c.values()) / len(mv_units))
g = np.array(gaps)
print(f"{pat}: files {len(files)} moves {nm}; same unit re-ordered within 0.5 s {np.mean(g <= 0.5) * len(g) / nm:.2f}, within 1.5 s {np.mean(g <= 1.5) * len(g) / nm:.2f}; "
      f"its last order a move within 1.5 s {prev_move / nm:.2f}; most-moved unit's share of a game's move-unit slots (median) {np.median(uniq_share):.2f}")
