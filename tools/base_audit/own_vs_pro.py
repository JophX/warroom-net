"""Q1/Q2: the same model's choice probabilities on pro states (heads_eval --set pro) and on its own states (--set bot), side by side.
usage:
  python own_vs_pro.py types PRO.npz OWN.npz [--bias 1.39]            marginals: label/bot share, mean T1 and play-setting P
  python own_vs_pro.py ablate BASE.npz ABL.npz [ABL2.npz ...]          mean P(t) and P(t | prev t) under input ablations
  python own_vs_pro.py capture PRO.npz OWN.npz [--bias 1.39]           Capture Building: (a)-(c) of the operator's question
  python own_vs_pro.py enter PRO.npz OWN.npz [--bias 1.39]             enter: states, P(enter) by state, history channel
Play setting: T 0.8 and the move logit -bias, applied exactly to the stored T-1 probabilities (report.play)."""
import sys, argparse
import numpy as np
sys.path.insert(0, __file__.rsplit("\\", 1)[0] if "\\" in __file__ else __file__.rsplit("/", 1)[0])
from report import load, play


def CAPF(d):
    """P(capture | upgrade): the upgrade head conditioned on queue_upgrade (pu_cap_f) when the file has it"""
    return d['pu_cap_f'] if 'pu_cap_f' in d else d['pu_cap_av']

TY = ["move", "attack_object", "attack_move", "guard_position", "stop", "queue_unit", "construct", "queue_upgrade", "rally_point",
      "enter", "evacuate", "sell", "power_at_object", "power_at_location", "buy_science", "noop"]


def types(P, B, bias):
    O = P["O"]
    print("| type | pro label share | pro P T1 | pro P play | bot sent share | bot-state P T1 | bot-state P play | P(t|prev t) pro label | pro P T1 | bot sent | bot-state P T1 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    pp, bp = play(P["p"], O, bias, 0.8), play(B["p"], O, bias, 0.8)
    for ty in TY:
        k = O.index(ty)
        sp, sb = P["prev"] == k, B["prev"] == k
        print(f"| {ty} | {np.mean(P['type'] == k):.4f} | {P['p'][:, k].mean():.4f} | {pp[:, k].mean():.4f} | {np.mean(B['type'] == k):.4f} | "
              f"{B['p'][:, k].mean():.4f} | {bp[:, k].mean():.4f} | {np.mean(P['type'][sp] == k):.3f} | {P['p'][sp, k].mean():.3f} | "
              f"{np.mean(B['type'][sb] == k) if sb.any() else float('nan'):.3f} | {B['p'][sb, k].mean() if sb.any() else float('nan'):.3f} |")
    print(f"rows: pro {len(P['type'])}, bot {len(B['type'])}; bot mean log P(sent type) T1 {np.mean(np.log(B['p'][np.arange(len(B['type'])), B['type']] + 1e-12)):.3f}")


def ablate(ds, names):
    O = ds[0]["O"]
    print("| type | " + " | ".join(f"{n} P(t)" for n in names) + " | " + " | ".join(f"{n} P(t|prev t)" for n in names) + " |")
    print("|---|" + "---|" * (2 * len(ds)))
    pr = ds[0]["prev"]          # the recorded previous order (the ablated runs blank the input, not this record)
    for ty in TY:
        k = O.index(ty)
        s = pr == k
        print(f"| {ty} | " + " | ".join(f"{d['p'][:, k].mean():.4f}" for d in ds) + " | " + " | ".join(f"{d['p'][s, k].mean():.3f}" for d in ds) + " |")


def capture(P, B, bias):
    O = P["O"]; qu = O.index("queue_upgrade")
    for lab, d in (("pro", P), ("bot", B)):
        pp = play(d["p"], O, bias, 0.8)
        f, fr, t = d["fid"], d["frame"] / 60, d["type"]
        av = (d["cap_btn"] == 1) & ~d["cap_owned"] & ~d["cap_queued"]
        bought = (t == qu) & (d["up_lab"] == 80)
        # per-decision chance at play: P(queue_upgrade) x P(capture | upgrade, masked to available upgrades)
        pc_play = pp[:, qu] * CAPF(d)
        pc_t1 = d["p"][:, qu] * CAPF(d)
        w = av & (fr >= 30) & (fr < 45)
        print(f"== {lab}: decisions with the button available, not owned/queued: {av.sum()} ({len(np.unique(f[av]))} games); in 30-45 s: {w.sum()}")
        for nm, m in (("all available", av), ("30-45 s", w)):
            if m.any():
                print(f"   {nm}: label/sent rate of the capture order {np.mean(bought[m]):.3f}; mean P(capture order) T1 {pc_t1[m].mean():.3f}, play {pc_play[m].mean():.3f}; "
                      f"P(queue_upgrade) T1 {d['p'][m, qu].mean():.3f}; P(capture | upgrade, available-masked) {np.nanmean(CAPF(d)[m]):.3f}; "
                      f"P(queue_unit) {d['p'][m, O.index('queue_unit')].mean():.3f}, P(construct) {d['p'][m, O.index('construct')].mean():.3f}")
        # per game: decisions while available before cash < 1000 and the cumulative chance to order it in them
        cum, nd, got = [], [], 0
        for g in np.unique(f[av]):
            m = np.nonzero((f == g) & av)[0]
            m = m[np.argsort(fr[m])]
            first_poor = np.nonzero(d["money"][m] < 1000)[0]
            mm = m[:first_poor[0]] if len(first_poor) else m
            nd.append(len(mm))
            cum.append(1 - np.prod(1 - pc_play[mm]) if len(mm) else 0.0)
            got += int(bought[(f == g)].any())
        cum, nd = np.array(cum), np.array(nd)
        print(f"   per game ({len(cum)}): decisions while available and cash >= 1000: median {np.median(nd):.0f} [{np.percentile(nd, 10):.0f}-{np.percentile(nd, 90):.0f}]; "
              f"P(order it in them) at play, teacher forced: median {np.median(cum):.3f}, mean {cum.mean():.3f}, games under 0.5 {np.sum(cum < 0.5)}; "
              f"games that did buy it {got}/{len(np.unique(f))}")
        # what each available decision chose instead (labels / the bot's sent orders)
        import collections
        c = collections.Counter(O[int(x)] for x in t[av & ~bought])
        print("   chosen instead (available, not bought):", c.most_common(6))


def enter(P, B, bias):
    O = P["O"]; e = O.index("enter")
    for lab, d in (("pro", P), ("bot", B)):
        pp = play(d["p"], O, bias, 0.8)
        t = d["type"]
        print(f"== {lab}: rows {len(t)}; enter share {np.mean(t == e):.4f}; mean P(enter) T1 {d['p'][:, e].mean():.4f}, play {pp[:, e].mean():.4f}")
        conds = [("idle infantry in view >= 1", d["n_inf_idle"] >= 1), ("idle inf >= 4", d["n_inf_idle"] >= 4),
                 ("carrier in view", d["n_carrier"] >= 1), ("idle inf >= 1 & carrier", (d["n_inf_idle"] >= 1) & (d["n_carrier"] >= 1)),
                 ("prev = enter", d["prev"] == e), ("infantry whose last order was enter >= 1", d["inf_lt_enter"] >= 1),
                 ("no idle inf, carrier", (d["n_inf_idle"] == 0) & (d["n_carrier"] >= 1))]
        for nm, m in conds:
            if m.any():
                print(f"   {nm}: state share {m.mean():.3f}; enter rate {np.mean(t[m] == e):.3f}; mean P(enter) T1 {d['p'][m, e].mean():.3f}, play {pp[m, e].mean():.3f}")


def capture_by_units(ds, names, bias=1.39):
    """P(Capture Building order) on decisions with the button available (not owned or queued), by how many infantry units the
    game had queued so far (queue_unit rows whose template is Ranger / Missile Defender / Pathfinder), and by prev = queue_unit.
    ds[0] gives the records (labels, prev, frames); every ds gives its P (the same rows under another input ablation)."""
    d0 = ds[0]; O = d0["O"]; qu, qn = O.index("queue_upgrade"), O.index("queue_unit")
    sel = list(d0["sel"]); inf_cols = [sel.index(x) for x in ("InfantryRanger", "InfantryMissileDefender", "InfantryPathfinder") if x in sel]
    f, fr, t = d0["fid"], d0["frame"], d0["type"]
    order = np.lexsort((fr, f))
    ninf = np.zeros(len(t), int)
    is_inf_q = (t == qn) & np.isin(d0["tm_col"], inf_cols)
    for g in np.unique(f):
        idx = order[f[order] == g]
        c = np.cumsum(is_inf_q[idx]) - is_inf_q[idx]          # queued before this decision
        ninf[idx] = c
    av = (d0["cap_btn"] == 1) & ~d0["cap_owned"] & ~d0["cap_queued"]
    bought = (t == qu) & (d0["up_lab"] == 80)
    print("| infantry queued so far | decisions | label/sent rate | " + " | ".join(f"P {n} T1" for n in names) + " | prev=queue_unit share |")
    print("|---|---|---|" + "---|" * len(ds) + "---|")
    for lo, hi, lab in ((0, 1, "0"), (1, 2, "1"), (2, 3, "2"), (3, 99, "3+")):
        m = av & (ninf >= lo) & (ninf < hi)
        if m.any():
            print(f"| {lab} | {m.sum()} | {np.mean(bought[m]):.3f} | " + " | ".join(f"{(d['p'][m, qu] * CAPF(d)[m]).mean():.3f}" for d in ds)
                  + f" | {np.mean(d0['prev'][m] == qn):.2f} |")
    for lab, m in (("prev = queue_unit", av & (d0["prev"] == qn)), ("prev other", av & (d0["prev"] != qn))):
        if m.any():
            print(f"| {lab} | {m.sum()} | {np.mean(bought[m]):.3f} | " + " | ".join(f"{(d['p'][m, qu] * CAPF(d)[m]).mean():.3f}" for d in ds) + " | |")


def cross(ds, names, bias=1.39):
    """states x models: each file is one model scored on one state set (pro, or a tag's own games)."""
    print("| states / model | P(enter) play | P(rally) play | P(guard) play | P(attack_object) play | P(move) play | P(move|prev move) T1 | P(queue_unit|prev qu) T1 | P(rally|prev rally) T1 | delay exp (frames) | units/enter any | units/attack any | units/move any |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for d, n in zip(ds, names):
        O = d["O"]; pp = play(d["p"], O, bias, 0.8); k = O.index
        c = lambda a, b: d["p"][d["prev"] == k(a), k(b)].mean()
        u = lambda ty: d["u_any_s"][(d["type"] == k(ty)) & (d["u_lab"] > 0)].mean()
        print(f"| {n} | {pp[:, k('enter')].mean():.4f} | {pp[:, k('rally_point')].mean():.4f} | {pp[:, k('guard_position')].mean():.4f} | "
              f"{pp[:, k('attack_object')].mean():.4f} | {pp[:, k('move')].mean():.3f} | {c('move', 'move'):.3f} | {c('queue_unit', 'queue_unit'):.3f} | "
              f"{c('rally_point', 'rally_point'):.3f} | {d['d_exp'].mean():.0f} | {u('enter'):.2f} | {u('attack_object'):.2f} | {u('move'):.2f} |")


def barracks_next(ds, names, bias=1.39, early=0):
    """The pros' (or the bot's) next Barracks production choice given what was queued so far in the game, and the model's at
    the same decisions. Decisions: rows whose label is queue_unit of an infantry template or the Capture Building upgrade,
    before the upgrade is owned or queued. State: (Rangers, Missile Defenders) queued so far (Pathfinders counted with
    Rangers), capped at 3. Model: P(queue_unit) x P(template | queue_unit) and P(queue_upgrade) x P(capture | upgrade,
    available-masked), both heads conditioned on their own type (pu_cap_f, ptm_q_sel), renormalised over the options.
    early > 0: only decisions before that many seconds."""
    d0 = ds[0]; O = d0["O"]; qu, qn = O.index("queue_upgrade"), O.index("queue_unit")
    sel = list(d0["sel"]); R, M, PF = sel.index("InfantryRanger"), sel.index("InfantryMissileDefender"), sel.index("InfantryPathfinder")
    f, fr, t, col = d0["fid"], d0["frame"], d0["type"], d0["tm_col"]
    isR = (t == qn) & np.isin(col, [R, PF]); isM = (t == qn) & (col == M)
    cap = (t == qu) & (d0["up_lab"] == 80)
    nR = np.zeros(len(t), int); nM = np.zeros(len(t), int)
    order = np.lexsort((fr, f))
    for g in np.unique(f):
        idx = order[f[order] == g]
        nR[idx] = np.cumsum(isR[idx]) - isR[idx]; nM[idx] = np.cumsum(isM[idx]) - isM[idx]
    dec = (isR | isM | cap) & ~d0["cap_owned"] & ~d0["cap_queued"]
    if early:
        dec &= fr < early * 60
    hdr = "| Rangers, MDs queued so far | n | label: Ranger / MD / Capture | " + " | ".join(f"{n}: Ranger / MD / Capture" for n in names) + " |"
    print(hdr); print("|---|---|---|" + "---|" * len(ds))
    tot = {n: np.zeros(3) for n in names}; tl = np.zeros(3)
    for a in range(4):
        for b_ in range(4):
            m = dec & (np.minimum(nR, 3) == a) & (np.minimum(nM, 3) == b_)
            if m.sum() < 5:
                continue
            lab = np.array([np.mean(isR[m]), np.mean(isM[m]), np.mean(cap[m])])
            cells = []
            for d, n in zip(ds, names):
                pr = d["p"][m, qn] * (d["ptm_q_sel"][m, R] + d["ptm_q_sel"][m, PF]); pm = d["p"][m, qn] * d["ptm_q_sel"][m, M]
                pc = d["p"][m, qu] * d["pu_cap_f"][m]
                z = pr + pm + pc + 1e-12
                v = np.array([np.mean(pr / z), np.mean(pm / z), np.mean(pc / z)])
                tot[n] += v * m.sum()
                cells.append(" / ".join(f"{x:.2f}" for x in v))
            tl += lab * m.sum()
            print(f"| {a if a < 3 else '3+'}, {b_ if b_ < 3 else '3+'} | {m.sum()} | " + " / ".join(f"{x:.2f}" for x in lab) + " | " + " | ".join(cells) + " |")
    m = dec
    cells = []
    for d, n in zip(ds, names):
        pr = d["p"][m, qn] * (d["ptm_q_sel"][m, R] + d["ptm_q_sel"][m, PF]); pm = d["p"][m, qn] * d["ptm_q_sel"][m, M]
        pc = d["p"][m, qu] * d["pu_cap_f"][m]; z = pr + pm + pc + 1e-12
        cells.append(" / ".join(f"{x:.2f}" for x in (np.mean(pr / z), np.mean(pm / z), np.mean(pc / z))))
    print(f"| all | {m.sum()} | {np.mean(isR[m]):.2f} / {np.mean(isM[m]):.2f} / {np.mean(cap[m]):.2f} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd"); ap.add_argument("files", nargs="+"); ap.add_argument("--bias", type=float, default=1.39)
    ap.add_argument("--early", type=float, default=0)
    a = ap.parse_args()
    ds = [load(f) for f in a.files]
    nm = [f.replace(chr(92), "/").split("/")[-1].replace(".npz", "") for f in a.files]
    if a.cmd == "types":
        types(ds[0], ds[1], a.bias)
    elif a.cmd == "ablate":
        ablate(ds, nm)
    elif a.cmd == "capture":
        capture(ds[0], ds[1], a.bias)
    elif a.cmd == "cross":
        cross(ds, nm, a.bias)
    elif a.cmd == "barracks":
        barracks_next(ds, nm, a.bias, a.early)
    elif a.cmd == "capunits":
        capture_by_units(ds, nm, a.bias)
    elif a.cmd == "enter":
        enter(ds[0], ds[1], a.bias)
