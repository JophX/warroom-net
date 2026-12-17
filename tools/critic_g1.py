"""G1 (DESIGN_NOTES §4, the switch to --adv-critic p) on a learner's per-game critic rows (<run>/critic_games.jsonl, bot/impala.py's
CriticMonitor: per game and phase of its decisions' game time, each critic's [sum V, n, sum V^2] before the step that learned them).

Per phase ([0,5), [5,10), [10,20), 20+ min), over the games with n_k > 0 there, each game weighing the same (§4 item 2):
  EV = 1 - mean_k(SSE_k / n_k) / [mean_k(G_k^2) - (mean_k G_k)^2], SSE_k = sum (V - G_k)^2 = sum V^2 - 2 G_k sum V + n_k G_k^2
  bias = mean_k(Vbar_k - G_k);  AUC = Mann-Whitney on Vbar_k, positives = won (G > 0), midranks
Intervals: B game resamples (default_rng(0)), 90% = 5th-95th percentiles; EV_P - EV_V, AUC_P - AUC_V paired on the same resample.
G1 holds when the paired interval of EV_P - EV_V lies above 0 in at least one phase and its lower bound is above -0.02 in every phase
with >= 50 games (one level here: the actors play Hard only).

usage: python tools/critic_g1.py RUN_DIR|critic_games.jsonl [--since-step N] [--last N] [--B 2000] [--out FILE.json]"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

PH = ("[0,5)", "[5,10)", "[10,20)", "20+")


def load(path: str, since: int = -1, last: int = 0):
    rows = []
    with open(path, encoding="utf-8") as f:
        for ln in f:
            try:
                r = json.loads(ln)
            except ValueError:
                continue
            if r.get("step") is not None and int(r["step"]) < since:
                continue
            if "V" in r and "V_P" in r:
                rows.append(r)
    return rows[-last:] if last else rows


def auc(x, y):
    x, y = np.asarray(x, np.float64), np.asarray(y, bool)
    npos, nneg = int(y.sum()), int((~y).sum())
    if not npos or not nneg:
        return np.nan
    order = np.argsort(x, kind="mergesort")
    xs, ranks, i = x[order], np.empty(len(x)), 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((ranks[y].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))


def stats(S, N, Q, G):
    """S, N, Q: [games] sum V, n, sum V^2 in one phase (n > 0); G: [games] returns -> (EV, AUC, bias)."""
    vbar = S / N
    mse = (Q - 2 * G * S + N * G ** 2) / N
    var = float(np.mean(G ** 2) - np.mean(G) ** 2)
    ev = 1.0 - float(np.mean(mse)) / var if var > 0 else np.nan
    return ev, auc(vbar, G > 0), float(np.mean(vbar - G))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--since-step", type=int, default=-1)
    ap.add_argument("--last", type=int, default=0)
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--min-games", type=int, default=50)
    ap.add_argument("--out", default="")
    o = ap.parse_args(argv)
    path = os.path.join(o.src, "critic_games.jsonl") if os.path.isdir(o.src) else o.src
    rows = load(path, o.since_step, o.last)
    G = np.array([float(r["G"]) for r in rows])
    A = {nm: np.array([np.asarray(r[nm], np.float64).reshape(4, 3) for r in rows]) for nm in ("V", "V_P")}
    rng = np.random.default_rng(0)
    out = {"file": path, "games": len(rows), "wins": int((G > 0).sum()), "since_step": o.since_step, "B": o.B, "phases": {}}
    above, floor_ok = False, True
    for k, ph in enumerate(PH):
        idx = np.where(A["V"][:, k, 1] > 0)[0]
        n = len(idx)
        if n < 2 or len(set((G[idx] > 0).tolist())) < 2:
            out["phases"][ph] = {"games": n}
            continue
        point = {nm: stats(A[nm][idx, k, 0], A[nm][idx, k, 1], A[nm][idx, k, 2], G[idx]) for nm in ("V", "V_P")}
        bs = {nm: [] for nm in ("V", "V_P")}
        for _ in range(o.B):
            j = idx[rng.integers(0, n, n)]
            if len(set((G[j] > 0).tolist())) < 2:
                continue
            for nm in ("V", "V_P"):
                bs[nm].append(stats(A[nm][j, k, 0], A[nm][j, k, 1], A[nm][j, k, 2], G[j]))
        bv, bp = np.array(bs["V"]), np.array(bs["V_P"])
        q = lambda x: [round(float(np.nanpercentile(x, 5)), 4), round(float(np.nanpercentile(x, 95)), 4)]
        d_ev = bp[:, 0] - bv[:, 0]
        lo, hi = q(d_ev)
        row = {"games": n, "wins": int((G[idx] > 0).sum()),
               **{f"{nm}_{m}": round(point[nm][i], 4) for nm in ("V", "V_P") for i, m in enumerate(("ev", "auc", "bias"))},
               **{f"{nm}_{m}_90": q((bv if nm == "V" else bp)[:, i]) for nm in ("V", "V_P") for i, m in enumerate(("ev", "auc", "bias"))},
               "ev_P_minus_V": round(point["V_P"][0] - point["V"][0], 4), "ev_P_minus_V_90": [lo, hi],
               "auc_P_minus_V": round(point["V_P"][1] - point["V"][1], 4), "auc_P_minus_V_90": q(bp[:, 1] - bv[:, 1])}
        out["phases"][ph] = row
        above = above or lo > 0
        if n >= o.min_games and lo <= -0.02:
            floor_ok = False
    out["G1"] = {"interval_above_0_in_a_phase": above, "lower_bound_over_-0.02_where_>=50_games": floor_ok, "holds": bool(above and floor_ok)}
    print(f"{path}: {out['games']} games ({out['wins']} won), since step {o.since_step}")
    for ph, r in out["phases"].items():
        if "V_ev" not in r:
            print(f"  {ph}: {r['games']} games")
            continue
        print(f"  {ph}: {r['games']} games  EV V {r['V_ev']} V_P {r['V_P_ev']}  P-V {r['ev_P_minus_V']} {r['ev_P_minus_V_90']}  "
              f"AUC V {r['V_auc']} V_P {r['V_P_auc']}  bias V {r['V_bias']} V_P {r['V_P_bias']}")
    print(f"  G1 holds: {out['G1']['holds']} ({out['G1']})")
    if o.out:
        with open(o.out, "w") as f:
            json.dump(out, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
