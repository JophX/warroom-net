"""Capture Building in the borrowed plan (plan v2 at play) and in the outcome of every game of a gate tag.
For each seed (first host in HOST_RANK with a valid row): the plan the game played ([gid, name] in its res row), looked up in the
tag's plans_v7.npz: does the plan hold Upgrade_InfantryCaptureBuilding (zv_op 3, zv_idx 80), at which entry, at which pro time,
after how many unit entries; and the game's outcome, length, and how many queue_upgrade orders it sent (sent_by_type).
Also the library as a whole (USA plans on the scope map).
usage: python plan_capture.py TAGDIR   (TAGDIR = base_audit/bot/<tag>: <host>/res.jsonl and plans_v7.npz)"""
import os, sys, json, ast
import numpy as np
D = sys.argv[1]
RANK = ("hostc", "hostd", "hosta", "hostb")
CAP = 80
L = np.load(os.path.join(D, "plans_v7.npz"), allow_pickle=True)
key = {(str(g), str(n)): i for i, (g, n) in enumerate(zip(L["gid"], L["name"]))}


def cap_info(i):
    op, ix, t = L["zv_op"][i], L["zv_idx"][i], L["zv_t"][i]
    j = np.nonzero((op == 3) & (ix == CAP))[0]
    if not len(j):
        return None
    j = int(j[0])
    return dict(pos=j, t=float(t[j]), units_before=int(np.sum(op[:j] == 2)), builds_before=int(np.sum(op[:j] == 1)))


rows = {}
for h in RANK:
    p = os.path.join(D, h, "res.jsonl")
    if not os.path.exists(p):
        continue
    for l in open(p):
        if not l.strip().startswith("{"):
            continue
        r = json.loads(l)
        if r.get("failed") or (r.get("length_s") or 0) < 60 or not r.get("sent"):
            continue
        rows.setdefault(int(r["game"]), r)
out = []
for g, r in sorted(rows.items()):
    pl = r.get("plan")
    i = key.get((str(pl[0]), str(pl[1]))) if pl else None
    ci = cap_info(i) if i is not None else None
    sb = r.get("sent_by_type") or {}
    if isinstance(sb, str):
        sb = ast.literal_eval(sb)
    out.append(dict(g=g, plan=pl, found=i is not None, cap=ci, won=bool(r.get("won")), T=r.get("won") is None, len=r.get("length_s"),
                    qu=int(sb.get("queue_upgrade", 0)), adj=r.get("adjudicated")))
n = len(out)
hascap = [o for o in out if o["cap"]]
print(f"{D}: {n} games; plan found in the library {sum(o['found'] for o in out)}; plan holds Capture Building {len(hascap)}/{n}")
if hascap:
    print(f"   capture entry: position median {np.median([o['cap']['pos'] for o in hascap]):.0f}, pro time median {np.median([o['cap']['t'] for o in hascap]):.0f} s, "
          f"unit entries before it median {np.median([o['cap']['units_before'] for o in hascap]):.0f} "
          f"(0: {sum(o['cap']['units_before'] == 0 for o in hascap)}, 1: {sum(o['cap']['units_before'] == 1 for o in hascap)}, 2: {sum(o['cap']['units_before'] == 2 for o in hascap)}, 3+: {sum(o['cap']['units_before'] >= 3 for o in hascap)})")
for lab, sel in (("plan has it", hascap), ("plan lacks it", [o for o in out if not o["cap"]])):
    if sel:
        print(f"   {lab}: {len(sel)} games, won {np.mean([o['won'] for o in sel]):.2f}, no queue_upgrade sent at all {sum(o['qu'] == 0 for o in sel)}, "
              f"short losses (< 600 s, not won) {sum((not o['won']) and (o['len'] or 0) < 600 for o in sel)}")
# the library: USA seats on the scope map
m = (L["side"] == "USA") & (L["map"] == "!1v1 cxn 3 oils")
ci = [cap_info(i) for i in np.nonzero(m)[0]]
print(f"library: USA plans on '!1v1 cxn 3 oils' {m.sum()}, with Capture Building {sum(c is not None for c in ci)}; "
      f"unit entries before it: {np.bincount([min(c['units_before'], 4) for c in ci if c], minlength=5).tolist()} (0,1,2,3,4+); "
      f"pro time median {np.median([c['t'] for c in ci if c]):.0f} s")
json.dump(out, open(os.path.join(D, "plan_capture.json"), "w"))
