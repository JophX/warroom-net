"""Base-model audit tables from heads_eval.py outputs (pure numpy, CPU).
usage:
  python report.py calib A.npz [--bias 1.39] [--temp 0.8]       type calibration overall and by phase, recall/precision, per game
  python report.py cond A.npz [B.npz ...]                          P(t | prev t), label v predicted, per file (ablations side by side)
  python report.py heads A.npz                                    units, target, template, upgrade, delay heads by type
  python report.py econ A.npz                                     capture upgrade, Dozers, Supply Center: label v predicted
Play setting = T 0.8 and the move logit lowered by --bias (A+B 1.39), applied to the stored T-1 probabilities exactly
(softmax(l/T) is proportional to p^(1/T))."""
import sys, argparse
import numpy as np

PH = [(0, 3), (3, 8), (8, 15), (15, 1e9)]
FOCUS = ["move", "attack_object", "attack_move", "guard_position", "stop", "queue_unit", "construct", "queue_upgrade",
         "rally_point", "enter", "evacuate", "exit", "sell", "power_at_object", "power_at_location", "power", "buy_science",
         "repair", "cancel_unit", "waypoint", "get_repaired", "noop"]


def load(p):
    z = np.load(p, allow_pickle=True)
    d = {k: z[k] for k in z.files}
    d["O"] = list(d["order_types"])
    return d


def play(p, O, bias=0.0, temp=1.0):
    q = np.asarray(p, np.float64).copy()
    if bias:
        q[:, O.index("move")] *= np.exp(-bias)
    if temp != 1.0:
        q = np.power(np.clip(q, 1e-30, None), 1.0 / temp) * (q > 0)
    return q / q.sum(1, keepdims=True)


def phase(d):
    m = d["frame"] / 3600.0
    return [((m >= a) & (m < b)) for a, b in PH]


def calib(d, bias, temp):
    O, t = d["O"], d["type"].astype(int)
    P1 = play(d["p"], O)
    Pp = play(d["p"], O, bias, temp)
    n = len(t)
    am = P1.argmax(1)
    print(f"rows {n}, files {len(np.unique(d['fid']))}; acc {np.mean(am == t):.3f}; NLL {-np.mean(np.log(P1[np.arange(n), t] + 1e-12)):.3f}")
    ph = phase(d)
    hdr = "| type | label share | pred T1 | pred play | recall | precision | " + " | ".join(f"{a}-{b if b < 1e8 else ''} min label / play" for a, b in PH) + " |"
    print(hdr); print("|" + "---|" * (hdr.count("|") - 1))
    for ty in FOCUS:
        k = O.index(ty)
        lab = (t == k)
        rec = np.mean(am[lab] == k) if lab.any() else float("nan")
        pre = np.mean(t[am == k] == k) if (am == k).any() else float("nan")
        cells = [f"{lab[m].mean():.3f} / {Pp[m, k].mean():.3f}" for m in ph]
        print(f"| {ty} | {lab.mean():.4f} | {P1[:, k].mean():.4f} | {Pp[:, k].mean():.4f} | {rec:.2f} | {pre:.2f} | " + " | ".join(cells) + " |")
    print("phase rows:", [int(m.sum()) for m in ph])
    # reliability: label rate within bins of the T-1 predicted probability (a calibrated head: rate = bin mean)
    bins = [0, 0.02, 0.1, 0.3, 0.6, 1.01]
    print("reliability (T 1): per bin of predicted P(t): mean predicted / label rate (rows)")
    for ty in ("move", "attack_object", "guard_position", "queue_unit", "construct", "queue_upgrade", "rally_point", "enter", "sell", "evacuate"):
        k = O.index(ty)
        q = P1[:, k]
        cells = []
        ece = 0.0
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (q >= lo) & (q < hi)
            if m.sum():
                cells.append(f"{q[m].mean():.3f}/{np.mean(t[m] == k):.3f} ({m.sum()})")
                ece += m.sum() / n * abs(q[m].mean() - np.mean(t[m] == k))
        print(f"  {ty}: ECE {ece:.4f}; " + "; ".join(cells))


def per_game(d, bias, temp, types=("enter", "rally_point", "sell", "queue_upgrade", "attack_object", "guard_position")):
    """expected (sum of play probabilities) v label count per game, median over games, and the ratio of totals"""
    O, t = d["O"], d["type"].astype(int)
    Pp = play(d["p"], O, bias, temp)
    f = d["fid"]
    for ty in types:
        k = O.index(ty)
        lab = np.array([np.sum(t[f == g] == k) for g in np.unique(f)])
        ex = np.array([Pp[f == g, k].sum() for g in np.unique(f)])
        print(f"{ty}: label per game median {np.median(lab):.1f} mean {lab.mean():.2f}; expected median {np.median(ex):.1f} mean {ex.mean():.2f}; ratio of totals {ex.sum() / max(lab.sum(), 1):.2f}")


def cond(ds, names, types=("move", "attack_object", "guard_position", "queue_unit", "rally_point", "enter", "attack_move", "stop", "sell")):
    """P(next = t | prev = t): label rate and mean predicted (T1) for each file; also P(t | prev other)."""
    print("| t | label P(t|prev t) | " + " | ".join(names) + " | label P(t|prev other) | " + " | ".join(names) + " |")
    print("|" + "---|" * (3 + 2 * len(names)))
    d0 = ds[0]
    O = d0["O"]
    for ty in types:
        k = O.index(ty)
        t, pr = d0["type"].astype(int), d0["prev"].astype(int)
        s, o = pr == k, (pr != k)
        c1 = [f"{d['p'][s, k].mean():.3f}" for d in ds]
        c2 = [f"{d['p'][o, k].mean():.3f}" for d in ds]
        print(f"| {ty} | {np.mean(t[s] == k):.3f} (n {s.sum()}) | " + " | ".join(c1) + f" | {np.mean(t[o] == k):.3f} | " + " | ".join(c2) + " |")


def heads(d):
    O, t = d["O"], d["type"].astype(int)
    print("| type | n | units label | units any sampled | any greedy | asc sampled | P(label target) | target top-1 tmpl match | P(label tmpl) | delay label median | delay exp median |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for ty in ("move", "attack_object", "attack_move", "guard_position", "enter", "rally_point", "queue_unit", "construct", "queue_upgrade", "sell", "stop", "evacuate", "repair"):
        k = O.index(ty)
        s = t == k
        if not s.any():
            continue
        u = s & (d["u_lab"] > 0)
        g = s & ~np.isnan(d["pg"])
        tm = s & ~np.isnan(d["pm"])
        fmt = lambda x: f"{x:.2f}" if x == x else "-"
        print(f"| {ty} | {s.sum()} | {fmt(d['u_lab'][u].mean() if u.any() else np.nan)} | {fmt(d['u_any_s'][u].mean() if u.any() else np.nan)} | "
              f"{fmt(d['u_any_g'][u].mean() if u.any() else np.nan)} | {fmt(d['u_asc_s'][u].mean() if u.any() else np.nan)} | "
              f"{fmt(d['pg'][g].mean() if g.any() else np.nan)} | {fmt(np.mean(d['tg_lab'][g] == d['tg_arg'][g]) if g.any() else np.nan)} | "
              f"{fmt(np.nanmean(d['pm'][tm]) if tm.any() else np.nan)} | {np.median(d['d_lab'][s]):.0f} | {np.median(d['d_exp'][s]):.0f} |")


def econ(d, bias, temp, names=None):
    O, t = d["O"], d["type"].astype(int)
    Pp = play(d["p"], O, bias, temp)
    f, fr = d["fid"], d["frame"]
    qu, qup, con = O.index("queue_upgrade"), O.index("queue_unit"), O.index("construct")
    # Capture Building: label = a queue_upgrade row whose upgrade is 80
    cap_lab = (t == qu) & (d["up_lab"] == 80)
    games = np.unique(f)
    got = [g for g in games if cap_lab[f == g].any()]
    t_cap = [fr[(f == g) & cap_lab].min() / 60 for g in got]
    print(f"capture upgrade bought in {len(got)}/{len(games)} games, first at median {np.median(t_cap) if t_cap else float('nan'):.0f} s")
    # the model's per-decision chance of ordering it before it is owned or queued, over the first 120 s
    pre = (~d["cap_owned"]) & (~d["cap_queued"]) & (fr < 7200)
    pc = Pp[:, qu] * d["pu_cap"]
    print(f"decisions before the upgrade (owned/queued no, < 120 s): {pre.sum()}; mean P(capture order) play {pc[pre].mean():.3f}; "
          f"label rate {np.mean(cap_lab[pre]):.3f}; mean P(queue_upgrade) {Pp[pre, qu].mean():.3f}, mean P(capture | upgrade) {d['pu_cap'][pre].mean():.3f}")
    # per game: P(never ordering the capture upgrade in the decisions before it was ordered) = prod(1 - pc)
    nev = []
    for g in games:
        m = (f == g) & pre
        nev.append(np.prod(1 - pc[m]) if m.any() else np.nan)
    nev = np.array(nev)
    print(f"per game, P(no capture order in its pre-upgrade decisions) under the model (teacher forced): median {np.nanmedian(nev):.3f}, "
          f"mean {np.nanmean(nev):.3f}, games over 0.5: {np.nansum(nev > 0.5)}/{np.sum(~np.isnan(nev))}")
    if "ptm_sel" in d:
        sel = list(d["sel"])
        for kind, ty, items in (("queue_unit", qup, ("VehicleDozer", "InfantryRanger", "InfantryMissileDefender", "VehicleHumvee", "VehicleChinook", "TankCrusader", "TankPaladin")),
                                ("construct", con, ("SupplyCenter", "Barracks", "PowerPlant", "WarFactory", "FireBase", "PatriotBattery", "StrategyCenter", "SupplyDropZone", "ParticleCannonUplink", "Airfield"))):
            s = t == ty
            ids = dict(zip(sel, d["sel_id"]))
            print(f"{kind} ({s.sum()} label rows): template share label / mean predicted (P(label tmpl) {np.nanmean(d['pm'][s]):.3f})")
            for x in items:
                if x not in ids:
                    continue
                j = sel.index(x)
                print(f"   {x}: {np.mean(d['tm_col'][s] == j):.3f} / {d['ptm_sel'][s, j].mean():.3f}  "
                      f"(expected orders per game {np.sum(Pp[:, ty] * d['ptm_sel'][:, j]) / len(games):.2f} v label {np.sum((t == ty) & (d['tm_col'] == j)) / len(games):.2f})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd"); ap.add_argument("files", nargs="+")
    ap.add_argument("--bias", type=float, default=1.39); ap.add_argument("--temp", type=float, default=0.8)
    a = ap.parse_args()
    ds = [load(f) for f in a.files]
    if a.cmd == "calib":
        calib(ds[0], a.bias, a.temp); per_game(ds[0], a.bias, a.temp)
    elif a.cmd == "cond":
        cond(ds, [f.split("/")[-1].split("\\")[-1].replace(".npz", "") for f in a.files])
    elif a.cmd == "heads":
        heads(ds[0])
    elif a.cmd == "econ":
        econ(ds[0], a.bias, a.temp)
