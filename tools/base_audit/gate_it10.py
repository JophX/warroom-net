"""it10 offline gate. usage: gate_it10.py NAME PRO.npz OWN.npz [OWN2.npz ...] [--adj move=1.39]
 1 P(t | prev t) on own states within 1.3x of the same model's value on pro states (guard, rally, queue_unit, attack_move + buy_science, move, enter)
 2 Capture Building >= 0.20 of Barracks choices on own states (barracks table 'all' row; pros 0.22)
 3 pro-state NLL within 0.03 of v7's 0.771, on adjusted logits (raw + adj) for a logit-adjusted arm
 4 delay argmax median on pro states within 48..88 frames (v7 68, label 78)"""
import sys, numpy as np
sys.path.insert(0, r"C:\Users\you\WarRoom\tools\base_audit")
args = [x for x in sys.argv[1:]]
adj = {}
if "--adj" in args:
    i = args.index("--adj"); k, v = args[i + 1].split("="); adj[k] = float(v); del args[i:i + 2]
import os
def withprev(d, f):
    d = dict(d); d["prev_real"] = np.load(f, allow_pickle=True)["prev"]; assert len(d["prev_real"]) == len(d["p"]); return d
REFP = "C:/WarRoomBot/base_audit/pro/v7_none.npz"
name, pro = args[0], withprev(np.load(args[1], allow_pickle=True), REFP)
owns = [withprev(np.load(f, allow_pickle=True), f.replace("it10a_order", "v7_none").replace("it10b_order+gap", "v7_none")) for f in args[2:]]
O = list(pro["order_types"]); TY = ["move", "guard_position", "rally_point", "queue_unit", "attack_move", "buy_science", "enter"]
def ptp(d, t):
    k = O.index(t); m = d["prev_real"] == k
    return float(d["p"][m, k].mean()) if m.sum() else float("nan"), int(m.sum())
print(f"== {name}")
print("1. P(t | prev t) T1: own / pro-state (ratio)")
for i, d in enumerate(owns):
    row = []
    for t in TY:
        a, na = ptp(d, t); b, nb = ptp(pro, t)
        row.append(f"{t} {a:.3f}/{b:.3f} ({a / b:.2f}x)")
    print(f"  own{i}: " + "; ".join(row))
t = pro["type"]; p = pro["p"]
lp = np.log(np.clip(p, 1e-12, 1))
nll_raw = float(-lp[np.arange(len(t)), t].mean()); acc = float((p.argmax(1) == t).mean())
la = lp.copy()
for k, v in adj.items():
    la[:, O.index(k)] += v
la -= np.log(np.exp(la - la.max(1, keepdims=True)).sum(1, keepdims=True)) + la.max(1, keepdims=True)
nll_adj = float(-la[np.arange(len(t)), t].mean()); acc_adj = float((la.argmax(1) == t).mean())
print(f"3. pro-state type NLL raw {nll_raw:.4f} acc {acc:.4f}; adjusted {nll_adj:.4f} acc {acc_adj:.4f}  (v7 0.7715 / 0.746; limit {0.7715 + 0.03:.3f})")
print(f"4. delay on pro states: argmax median {np.median(pro['d_arg']):.0f}, expected median {np.median(pro['d_exp']):.0f}, label median {np.median(pro['d_lab']):.0f} (window 48..88)")
# 2. Capture Building share of Barracks choices on own states (own_vs_pro.barracks_next, 'all' row and the (0,3+) cell)
import io, contextlib, re
from own_vs_pro import barracks_next
for i, d in enumerate(owns):
    d = dict(d); d["O"] = O
    for k in ("sel", "tm_col", "fid", "frame", "type", "p", "up_lab", "cap_owned", "cap_queued", "ptm_q_sel", "pu_cap_f"):
        pass
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        barracks_next([d], [f"own{i}"], early=0)
    rows = [l for l in buf.getvalue().splitlines() if l.startswith("| all") or l.startswith("| 0, 3+")]
    print("2. Barracks table (Ranger / MD / Capture; label | model) own%d:" % i)
    for r in rows:
        print("   " + r)
