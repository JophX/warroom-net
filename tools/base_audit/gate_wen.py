"""it12 offline gate for Wen et al.'s TCA fine-tunes, as pre-registered in docs/WEN_TCA.md (5 Nov), before any TCA run.

Inputs: heads_eval.py outputs (merge_shards.py's canonical order) of the model X and the reference v7 on the same three sets:
  PRO  the 63 held-out pro games (every decision);  OWN  the 35 v7ab139_c games (every decision);
  A6   the 300 rb_v7ab139_hard_a6 games, first 40 decisions (--prefix 40).
A. must not break: TV vs v7 <= 0.06 (own, pro); move / attack_object / stop shares within +-20% of v7's; P(t|t) for move,
   attack_object, attack_move within +-0.06 of v7's (n > 50); delay median within +-10%; pro type NLL <= v7 + 0.03; pro
   template / upgrade / target NLL <= v7 + 0.05. guard_position's share is exempt (the target).
B. must improve: (1) P(t | prev t) on own states <= 1.3x the same model's on pro states for guard_position, rally_point,
   attack_move, buy_science and the MD -> MD streak; (2) the first Barracks choice on A6: MD share's paired change vs v7 < 0
   (95% bootstrap CI over games below 0); (3) capture share of own-state Barracks choices >= v7's - 0.02.
Game gate only if A passes and B1 or B2 passes. Exit 0 = PASS (A and (B1 or B2) and B3), 1 = FAIL.
R1 (added 5 Nov after the rally audit, docs/BASE_MODEL_AUDIT.md sec. 9; reported beside the pre-registered verdict, not in
   it): the model's P(rally | prev rally) on rows with a gap under 48 frames, own states / the same model's pro states, <= 1.3x
   (v7: own 0.77 v pro 0.40 under 12 frames). Its game twin, rally orders overwritten within 2 s under 20%, is a game metric.
usage: gate_wen.py NAME --x PRO OWN A6 --ref PRO OWN A6 [--ctl CTLNAME PRO OWN A6] [--templates templates.json] [--json OUT]"""
import sys, json, argparse
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--x", nargs=3, required=True)
ap.add_argument("--ref", nargs=3, required=True)
ap.add_argument("--ctl", nargs=4, default=None)
ap.add_argument("--templates", default=r"C:\WarRoomBot\Trainer\UserData\WarRoom\templates.json")
ap.add_argument("--json", default="")
a = ap.parse_args()
TNAMES = [r[0] for r in json.load(open(a.templates))]
MD_ITEMS = np.array([1 + i for i, n in enumerate(TNAMES) if n.endswith("AmericaInfantryMissileDefender")])


def ld(f):
    return dict(np.load(f, allow_pickle=True))


def same_rows(x, r, what):
    for k in ("fid", "frame", "type"):
        if len(x[k]) != len(r[k]) or not np.array_equal(x[k], r[k]):
            raise SystemExit(f"{what}: rows differ from the reference's in {k} (same set, merge_shards order?)")


def nll(v):
    v = v[np.isfinite(v)]
    return float(-np.mean(np.log(np.clip(v, 1e-9, 1)))) if len(v) else float("nan")


def stats(d):
    O = list(d["order_types"])
    p, t, prev = d["p"], d["type"].astype(int), d["prev"].astype(int)
    qn, qu = O.index("queue_unit"), O.index("queue_upgrade")
    sel = list(d["sel"])
    M = sel.index("InfantryMissileDefender")
    s = {"n": int(len(t)), "type_nll": nll(p[np.arange(len(t)), t]), "delay_med": float(np.median(d["d_exp"]))}
    s["tmpl_nll"] = nll(np.where(d["tm_lab"] >= 0, d["pm"], np.nan))
    s["upg_nll"] = nll(np.where(d["up_lab"] >= 0, d["pu"], np.nan))
    s["target_nll"] = nll(d["pg"])
    s["share"] = {o: float(p[:, k].mean()) for k, o in enumerate(O)}
    s["ptt"] = {}
    for k, o in enumerate(O):
        m = prev == k
        s["ptt"][o] = (float(p[m, k].mean()) if m.any() else float("nan"), int(m.sum()), float((t[m] == k).mean()) if m.any() else float("nan"))
    if "prev_item" in d:          # MD -> MD: the previous kept order queued an MD; P(queue_unit MD) now
        m = (prev == qn) & np.isin(d["prev_item"], MD_ITEMS)
        pmd = p[:, qn] * d["ptm_q_sel"][:, M]
        lab = (t == qn) & (d["tm_col"] == M)
        s["ptt"]["MD->MD"] = (float(pmd[m].mean()) if m.any() else float("nan"), int(m.sum()), float(lab[m].mean()) if m.any() else float("nan"))
    # the Barracks choices (own_vs_pro.barracks_next's 'all' row): label Ranger/Pathfinder or MD queue_unit, or the Capture
    # Building upgrade, before capture is owned or queued; the model's renormalised R / MD / Capture
    R, PF = sel.index("InfantryRanger"), sel.index("InfantryPathfinder")
    col = d["tm_col"]
    isR, isM = (t == qn) & np.isin(col, [R, PF]), (t == qn) & (col == M)
    cap = (t == qu) & (d["up_lab"] == 80)
    dec = (isR | isM | cap) & ~d["cap_owned"].astype(bool) & ~d["cap_queued"].astype(bool)
    pr = p[:, qn] * (d["ptm_q_sel"][:, R] + d["ptm_q_sel"][:, PF]); pm = p[:, qn] * d["ptm_q_sel"][:, M]; pc = p[:, qu] * d["pu_cap_f"]
    z = pr + pm + pc + 1e-12
    s["barracks"] = {"n": int(dec.sum()), "model": [float(np.mean((v / z)[dec])) for v in (pr, pm, pc)],
                     "label": [float(isR[dec].mean()), float(isM[dec].mean()), float(cap[dec].mean())]}
    return s


def first_choice(d):
    """Per game, the first Barracks decision (first_choice.py's rule): the model's renormalised R / MD / Capture there."""
    O = list(d["order_types"]); qu, qn = O.index("queue_upgrade"), O.index("queue_unit"); sel = list(d["sel"])
    R, M, PF = sel.index("InfantryRanger"), sel.index("InfantryMissileDefender"), sel.index("InfantryPathfinder")
    t, col, f, fr = d["type"], d["tm_col"], d["fid"], d["frame"]
    dec = ((t == qn) & np.isin(col, [R, PF])) | ((t == qn) & (col == M)) | ((t == qu) & (d["up_lab"] == 80))
    m = np.zeros(len(t), bool)
    for g in np.unique(f):
        i = np.where((f == g) & dec)[0]
        if len(i):
            m[i[np.argmin(fr[i])]] = True
    pr = d["p"][:, qn] * (d["ptm_q_sel"][:, R] + d["ptm_q_sel"][:, PF]); pm = d["p"][:, qn] * d["ptm_q_sel"][:, M]
    pc = d["p"][:, qu] * d["pu_cap_f"]; z = pr + pm + pc + 1e-12
    return m, np.stack([pr / z, pm / z, pc / z], 1)


def ci(x, rng):
    b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(4000)]
    return [float(v) for v in np.percentile(b, [2.5, 97.5])]


X = [ld(f) for f in a.x]
REF = [ld(f) for f in a.ref]
for x, r, w in zip(X, REF, ("pro", "own", "a6")):
    same_rows(x, r, w)
CTL = None
if a.ctl:
    CTL = [ld(f) for f in a.ctl[1:]]
    for c, r, w in zip(CTL, REF, ("pro", "own", "a6")):
        same_rows(c, r, w)
S = {"x": [stats(d) for d in X[:2]], "ref": [stats(d) for d in REF[:2]]}
if CTL:
    S["ctl"] = [stats(d) for d in CTL[:2]]
fails, notes, out = [], [], {"name": a.name, "x": a.x, "ref": a.ref, "ctl": a.ctl}
print(f"# it12 offline gate: {a.name} (reference v7{'; control ' + a.ctl[0] if a.ctl else ''})")
# ---- A
print("\n## A. must not break")
print("| set | TV vs v7 | delay median v7 / x | type NLL v7 / x | move share v7 / x | attack_object | stop | guard (exempt) |")
print("|---|---|---|---|---|---|---|---|")
for j, st in enumerate(("pro", "own")):
    x, r = X[j], REF[j]
    tv = float(0.5 * np.abs(x["p"] - r["p"]).sum(1).mean())
    sx, sr = S["x"][j], S["ref"][j]
    out[f"{st}_tv"] = tv
    if tv > 0.06:
        fails.append(f"A1 {st} TV {tv:.3f} > 0.06")
    dm = sx["delay_med"] / sr["delay_med"] - 1
    if abs(dm) > 0.10:
        fails.append(f"A4 {st} delay median {dm:+.2f}")
    for ty in ("move", "attack_object", "stop"):
        if sr["share"][ty] > 0.01 and abs(sx["share"][ty] / sr["share"][ty] - 1) > 0.20:
            fails.append(f"A2 {st} {ty} share {sx['share'][ty] / sr['share'][ty] - 1:+.2f}")
    for ty in ("move", "attack_object", "attack_move"):
        (px, n, _), (pr_, _, _) = sx["ptt"][ty], sr["ptt"][ty]
        if n > 50 and abs(px - pr_) > 0.06:
            fails.append(f"A3 {st} P({ty}|{ty}) {px - pr_:+.3f}")
    print(f"| {st} | {tv:.3f} | {sr['delay_med']:.0f} / {sx['delay_med']:.0f} | {sr['type_nll']:.4f} / {sx['type_nll']:.4f} | "
          + " | ".join(f"{sr['share'][ty]:.3f} / {sx['share'][ty]:.3f}" for ty in ("move", "attack_object", "stop", "guard_position")) + " |")
sx, sr = S["x"][0], S["ref"][0]
if sx["type_nll"] > sr["type_nll"] + 0.03:
    fails.append(f"A5 pro type NLL {sx['type_nll']:.4f} > v7 {sr['type_nll']:.4f} + 0.03")
for h in ("tmpl_nll", "upg_nll", "target_nll"):
    if sx[h] > sr[h] + 0.05:
        fails.append(f"A6 pro {h} {sx[h]:.3f} > v7 {sr[h]:.3f} + 0.05")
print(f"\npro head NLL v7 / x: template {sr['tmpl_nll']:.3f} / {sx['tmpl_nll']:.3f}; upgrade {sr['upg_nll']:.3f} / {sx['upg_nll']:.3f}; "
      f"target {sr['target_nll']:.3f} / {sx['target_nll']:.3f}" + (f"; control {a.ctl[0]}: type {S['ctl'][0]['type_nll']:.4f}, "
      f"template {S['ctl'][0]['tmpl_nll']:.3f}, upgrade {S['ctl'][0]['upg_nll']:.3f}" if CTL else ""))
a_pass = not fails
# ---- B1
print("\n## B1. P(t | prev t): own states / the same model's pro states (<= 1.3x); labels: pros' rate on pro states")
print("| t | pro label | v7 pro | v7 own | v7 ratio | x pro | x own | x ratio | n own |" + (" ctl ratio |" if CTL else ""))
print("|---|---|---|---|---|---|---|---|---|" + ("---|" if CTL else ""))
b1 = []
for ty in ("guard_position", "rally_point", "attack_move", "buy_science", "MD->MD"):
    if ty not in S["x"][0]["ptt"]:
        notes.append(f"B1 {ty}: no prev_item in the inputs (heads_eval --dump-h)")
        continue
    (xp, _, lab), (xo, no, _) = S["x"][0]["ptt"][ty], S["x"][1]["ptt"][ty]
    (rp, _, _), (ro, _, _) = S["ref"][0]["ptt"][ty], S["ref"][1]["ptt"][ty]
    rx, rr = xo / xp, ro / rp
    b1.append(rx <= 1.3)
    if rx > 1.3:
        fails.append(f"B1 {ty} own/pro {rx:.2f}x > 1.3")
    cr = ""
    if CTL:
        (cp, _, _), (co, _, _) = S["ctl"][0]["ptt"][ty], S["ctl"][1]["ptt"][ty]
        cr = f" {co / cp:.2f}x |"
    out[f"b1_{ty}"] = {"x_ratio": rx, "v7_ratio": rr, "x_own": xo, "x_pro": xp}
    print(f"| {ty} | {lab:.3f} | {rp:.3f} | {ro:.3f} | {rr:.2f}x | {xp:.3f} | {xo:.3f} | {rx:.2f}x | {no} |" + cr)
b1_pass = bool(b1) and all(b1)
# ---- B2
rng = np.random.default_rng(0)
m, cx = first_choice(X[2])
m_r, cr_ = first_choice(REF[2])
if not np.array_equal(m, m_r):
    raise SystemExit("a6 set: the first-decision rows differ between x and v7")
md, md_r = cx[m, 1], cr_[m, 1]
dmd = md - md_r
lo, hi = ci(dmd, rng)
b2_pass = hi < 0
out["b2"] = {"n": int(m.sum()), "x": cx[m].mean(0).tolist(), "v7": cr_[m].mean(0).tolist(), "md_change": float(dmd.mean()), "ci": [lo, hi]}
ctl_s = ""
if CTL:
    _, cc = first_choice(CTL[2])
    ctl_s = f"; control {a.ctl[0]} R/MD/Cap " + " / ".join(f"{v:.3f}" for v in cc[m].mean(0)) + f" (MD change {float((cc[m, 1] - md_r).mean()):+.3f})"
print(f"\n## B2. first Barracks choice on A6 own states (n {m.sum()} games): v7 R/MD/Cap " + " / ".join(f"{v:.3f}" for v in cr_[m].mean(0))
      + f"; x " + " / ".join(f"{v:.3f}" for v in cx[m].mean(0)) + f"; MD change {dmd.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] (pros 0.44)" + ctl_s)
if not b2_pass:
    fails.append(f"B2 MD change {dmd.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]: CI not below 0")
# ---- B3
bx, br = S["x"][1]["barracks"], S["ref"][1]["barracks"]
b3_pass = bx["model"][2] >= br["model"][2] - 0.02
print(f"\n## B3. own-state Barracks choices (n {bx['n']}): label R/MD/Cap " + " / ".join(f"{v:.2f}" for v in bx["label"])
      + "; v7 " + " / ".join(f"{v:.3f}" for v in br["model"]) + "; x " + " / ".join(f"{v:.3f}" for v in bx["model"])
      + (f"; control " + " / ".join(f"{v:.3f}" for v in S["ctl"][1]["barracks"]["model"]) if CTL else ""))
if not b3_pass:
    fails.append(f"B3 capture {bx['model'][2]:.3f} < v7 {br['model'][2]:.3f} - 0.02")
ok = a_pass and (b1_pass or b2_pass) and b3_pass


def rally_burst(d, gmax=48):
    """P(rally | prev rally, gap < gmax frames): the model's mean probability and the label rate, and n."""
    O = list(d["order_types"])
    k = O.index("rally_point")
    m = (d["prev"].astype(int) == k) & (d["gap"] < gmax)
    if not m.any():
        return float("nan"), float("nan"), 0
    return float(d["p"][m, k].mean()), float((d["type"][m].astype(int) == k).mean()), int(m.sum())


r1 = {}
if "gap" in X[0] and "gap" in X[1]:
    for nm, D in (("x", X), ("v7", REF)) + ((("ctl", CTL),) if CTL else ()):
        po, lo_, no = rally_burst(D[1])
        pp, lp, np_ = rally_burst(D[0])
        r1[nm] = {"own": po, "pro": pp, "ratio": po / pp if pp > 0 else float("nan"), "n_own": no, "n_pro": np_, "label_pro": lp}
    r1["pass"] = bool(r1["x"]["ratio"] <= 1.3)
    print("\n## R1 (rally audit, reported). P(rally | prev rally, gap < 48 frames): own / pro states, model")
    for nm in [k for k in ("x", "v7", "ctl") if k in r1]:
        v = r1[nm]
        print(f"  {nm}: own {v['own']:.3f} (n {v['n_own']}), pro {v['pro']:.3f} (n {v['n_pro']}; pro label {v['label_pro']:.3f}): {v['ratio']:.2f}x")
    print(f"  R1 {'PASS' if r1['pass'] else 'FAIL'} (<= 1.3x)")
else:
    notes.append("R1: no gap in the inputs")
out.update(fails=fails, notes=notes, a_pass=a_pass, b1_pass=b1_pass, b2_pass=b2_pass, b3_pass=b3_pass, gate="PASS" if ok else "FAIL",
           r1=r1, stats={k: v for k, v in S.items()})
print(f"\nA {'PASS' if a_pass else 'FAIL'}; B1 {'PASS' if b1_pass else 'FAIL'}; B2 {'PASS' if b2_pass else 'FAIL'}; B3 {'PASS' if b3_pass else 'FAIL'}")
print("GATE:", "PASS (game gate next)" if ok else "FAIL")
for f in fails:
    print(" -", f)
for n_ in notes:
    print(" note:", n_)
if a.json:
    json.dump(out, open(a.json, "w"), indent=1, default=float)
sys.exit(0 if ok else 1)
