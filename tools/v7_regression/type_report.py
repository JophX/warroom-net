"""Report on type_eval.py outputs: per-type recall/precision (argmax), the play marginal (sampled at T 0.8, expected),
P(move | previous kept order) predicted v label, units per order, delay. usage: type_report.py A.npz [B.npz ...]"""
import sys
import numpy as np

TYPES = ["move", "attack_object", "attack_move", "queue_unit", "construct", "rally_point", "enter", "evacuate", "stop",
         "guard_position", "sell", "power_at_object", "power_at_location", "queue_upgrade", "waypoint", "noop"]
for path in sys.argv[1:]:
    z = np.load(path)
    ot = list(z["order_types"]); T = {n: i for i, n in enumerate(ot)}
    typ, prev, p = z["type"], z["prev"], z["p"].astype(np.float64)
    p08 = p ** (1 / 0.8); p08 /= p08.sum(1, keepdims=True)
    am = p.argmax(1)
    n = len(typ)
    print(f"== {path}: {n} held-out rows; type acc {np.mean(am == typ):.3f}; NLL {-np.mean(np.log(np.maximum(p[np.arange(n), typ], 1e-9))):.3f}")
    print(f"  {'type':18s} {'label':>6s} {'play T.8':>8s} {'argmax':>7s} {'recall':>7s} {'prec':>6s}")
    for t in TYPES:
        if t not in T: continue
        i = T[t]; lab = typ == i; pr = am == i
        if lab.sum() + pr.sum() == 0: continue
        print(f"  {t:18s} {lab.mean():6.3f} {p08[:, i].mean():8.3f} {pr.mean():7.3f} {(pr & lab).sum() / max(1, lab.sum()):7.3f} {(pr & lab).sum() / max(1, pr.sum()):6.3f}")
    mv = T["move"]
    for cond, sel in (("prev=move", prev == mv), ("prev=other", (prev != mv))):
        print(f"  P(move | {cond}): label {np.mean(typ[sel] == mv):.3f}  model T.8 {p08[sel, mv].mean():.3f}  (n {sel.sum()})")
    for t in ("move", "attack_object", "enter", "guard_position"):
        sel = (typ == T[t]) & (z["u_lab"] > 0)
        if sel.sum() and "first_in" in z.files:
            multi = sel & (z["u_lab"] > 1)
            fi, fl, ug = z["first_in"][multi], z["first_low"][multi], z["u_greedy"][multi]
            print(f"  {t} multi-unit labels ({multi.sum()}): greedy first pick in the set {np.mean(fi == 1):.2f}, = its lowest row {np.mean(fl == 1):.2f}; "
                  f"greedy units if first = lowest {ug[fl == 1].mean():.2f}, if in set not lowest {ug[(fi == 1) & (fl == 0)].mean():.2f}, label {z['u_lab'][multi].mean():.2f}")
        if sel.sum() and "u_set" in z.files:
            print(f"  {t} set decode (no ascending rule): units greedy {z['u_set'][sel].mean():.2f}, sampled T.8 {z['u_set_s'][sel].mean():.2f}; "
                  f"F1 to the label: ascending {z['f1_asc'][sel].mean():.3f}, set {z['f1_set'][sel].mean():.3f}")
        if sel.sum():
            print(f"  units per {t:14s}: label {z['u_lab'][sel].mean():.2f} (single {np.mean(z['u_lab'][sel] == 1):.2f})  greedy {z['u_greedy'][sel].mean():.2f}  sampled T.8 {z['u_samp'][sel].mean():.2f} (single {np.mean(z['u_samp'][sel] == 1):.2f})")
    d_lab, d_pred = z["d_lab"].astype(float), z["d_pred"].astype(float)
    print(f"  delay frames: label median {np.median(d_lab):.0f}, mean {d_lab.mean():.0f}; argmax median {np.median(d_pred):.0f}, mean {d_pred.mean():.0f}")
