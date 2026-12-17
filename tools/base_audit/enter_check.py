"""Q4/Q2: enter orders against the extraction's own observations (the replay state), pros and bot alike.
For every enter row: the target's template, whether the target's 'contained' count rises within 10 s (the load took),
whether the target is already full-looking (contained >= capacity seen for that template), the ordered units' templates,
whether the same units were ordered to enter the same target in the last 10 s (a re-issue), and the game minute.
usage: python enter_check.py OUT.json DIR_OR_GLOB [--names FILE ...]   (npz files: pro e1x names or bot extraction files)"""
import os, sys, json, glob, collections
os.environ.setdefault("WARROOM_LOAD_PROCS", "0")
sys.path.insert(0, os.environ.get("WARROOM_TREE", r"C:\Users\you\WarRoom_v7_retrain"))
import numpy as np
from bot import obs_spec as S
from bot.imitate import E, units_of
names = [r[0] for r in json.load(open(os.environ.get("WARROOM_TEMPLATES", r"C:\WarRoomBot\Trainer\UserData\WarRoom\templates.json")))]
ENTER, RALLY = S.ORDERS.index("enter"), S.ORDERS.index("rally_point")
WIN = 600
out_path, src = sys.argv[1], sys.argv[2]
files = sorted(glob.glob(src)) if any(c in src for c in "*?") else sorted(glob.glob(os.path.join(src, "*.npz")))
if "--names" in sys.argv:
    keep = set(open(sys.argv[sys.argv.index("--names") + 1]).read().split())
    files = [f for f in files if os.path.basename(f) in keep]
rows = []
for f in files:
    d = np.load(f)
    typ, fr, tgt, ids = d["type"], d["frame"], d["target"], d["ids"]
    n = d["ent_n"]; off = np.concatenate([[0], np.cumsum(n)])
    ent, et = d["ent"], d["ent_tmpl"]
    U = units_of(d)
    cidx, ridx = E("contained"), E("relation")
    last = {}
    for r in np.nonzero(typ == ENTER)[0]:
        k = int(tgt[r])
        if not (0 <= k < n[r]):
            rows.append(dict(f=os.path.basename(f), t=float(fr[r]) / 60, tg=None)); continue
        tid = int(ids[off[r] + k]); c0 = float(ent[off[r] + k, cidx])
        cmax, seen = c0, False
        for q in range(r + 1, len(typ)):
            if fr[q] - fr[r] > WIN:
                break
            j = np.nonzero(ids[off[q]:off[q + 1]] == tid)[0]
            if len(j):
                seen = True; cmax = max(cmax, float(ent[off[q] + j[0], cidx]))
        us = [int(x) for x in U[r] if 0 <= x < n[r]]
        uid = frozenset(int(ids[off[r] + x]) for x in us)
        prev = last.get((uid, tid))
        last[(uid, tid)] = fr[r]
        rows.append(dict(f=os.path.basename(f), t=float(fr[r]) / 60, tg=names[int(et[off[r] + k])], own=int(round(float(ent[off[r] + k, ridx]))) == 0,
                         c0=c0, rise=bool(cmax > c0), seen=bool(seen), nu=len(us), ut=sorted({names[int(et[off[r] + x])] for x in us}),
                         reissue=bool(prev is not None and fr[r] - prev <= WIN)))
json.dump(rows, open(out_path, "w"))
R = [r for r in rows if r.get("tg")]
car = collections.Counter(r["tg"] for r in R)
games = len(files)
mins = sum(float(np.load(f)["frame"].max()) for f in files) / 3600
print(f"{games} files, {mins:.0f} game-minutes; enter rows {len(rows)} ({len(rows) / max(mins, 1e-9) * 10:.2f} per 10 min), with a target {len(R)}")
print("targets:", car.most_common(6))
for lab, sel in (("all", R), ("Humvee", [r for r in R if r["tg"].endswith("Humvee")]), ("Chinook", [r for r in R if r["tg"].endswith("Chinook")])):
    if sel:
        print(f"  {lab}: n {len(sel)}; load rose within 10 s {np.mean([r['rise'] for r in sel]):.2f}; target seen again {np.mean([r['seen'] for r in sel]):.2f}; "
              f"re-issue (same units, same target, <10 s) {np.mean([r['reissue'] for r in sel]):.2f}; units/order {np.mean([r['nu'] for r in sel]):.2f}; "
              f"target held >= 1 already {np.mean([r['c0'] >= 1 for r in sel]):.2f}")
