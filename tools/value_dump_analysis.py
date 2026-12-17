"""Analysis of <run>/value_dump/*.jsonl (impala --dump-values): how much do V (bot view) and V_P (privileged critic) move when
  last_dozer   the bot's last dozer dies (own dozers > 0 at decision i-1, 0 at i and for the rest of the segment),
  humvee_loaded  a Humvee with units inside dies (Humvees fall and units-inside fall by >= 2 between i-1 and i),
  loss_near_def  >= 4 own units die between i-1 and i while >= 1 own army unit was within 0.12 of an enemy Patriot/Firebase at i-1,
against random moments (every other consecutive decision pair).  delta = V[i] - V[i-1] (one decision, ~20 game s); delta2 = V[i+1] - V[i-1].
Cluster bootstrap over games (episodes), 95% CIs.  Diagnostics only.   python tools/value_dump_analysis.py RUN_DIR_OR_JSONL [--boot 2000]"""
import argparse
import glob
import json
import os
import random
from collections import defaultdict

import numpy as np

NAMES = ["dozer", "humvee", "inside_humvee", "units", "structures", "enemy_def", "army_near_def", "ev_unit_lost"]


def pairs(rows):
    """One record per consecutive decision pair inside a segment: game, event flags, deltas, tau, outcome."""
    out = []
    won_of = {r["ep"]: r["won"] for r in rows if r.get("won") is not None}      # only a game's last segment carries the result
    for r in rows:
        c = np.asarray(r["cnt"], float)
        n = len(c)
        if n < 3:
            continue
        for i in range(1, n):
            p, q = c[i - 1], c[i]
            ev = []
            if p[0] > 0 and q[0] == 0 and not (c[i:, 0] > 0).any():
                ev.append("last_dozer")
            if q[1] < p[1] and p[2] - q[2] >= 2:
                ev.append("humvee_loaded")
            if p[3] - q[3] >= 4 and p[6] >= 1:
                ev.append("loss_near_def")
            rec = {"ep": r["ep"], "ev": ev, "tau": r["tau"][i], "won": won_of.get(r["ep"]), "level": r.get("level")}
            for k in ("V", "V_P"):
                if k in r:
                    rec[k] = r[k][i] - r[k][i - 1]
                    rec[k + "2"] = (r[k][i + 1] - r[k][i - 1]) if i + 1 < n else None
            out.append(rec)
    return out


def cluster_ci(recs, key, boot, rng):
    recs = [x for x in recs if x.get(key) is not None]
    if not recs:
        return None
    by = defaultdict(list)
    for x in recs:
        by[x["ep"]].append(x[key])
    eps = list(by)
    m = float(np.mean([v for x in recs for v in [x[key]]]))
    bs = []
    for _ in range(boot):
        pick = [by[e] for e in rng.choices(eps, k=len(eps))]
        a = [v for g in pick for v in g]
        bs.append(np.mean(a))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return m, float(lo), float(hi), len(recs), len(eps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    files = ([f for d in (a.path, os.path.join(a.path, "value_dump")) for f in glob.glob(os.path.join(d, "*.jsonl"))] if os.path.isdir(a.path) else [a.path])
    rows = [json.loads(l) for f in files for l in open(f, encoding="utf-8")]
    rec = pairs(rows)
    rng = random.Random(0)
    base = [x for x in rec if not x["ev"]]
    keys = [k for k in ("V_P", "V", "V_P2", "V2") if any(k in x for x in rec)]
    print(f"{len(rows)} segments, {len({r['ep'] for r in rows})} games, {len(rec)} decision pairs, {len(base)} without an event")
    sd = {k: float(np.std([x[k] for x in base if x.get(k) is not None])) for k in keys}
    print("baseline (random moments) mean / mean|delta| / sd:", {k: (round(float(np.mean([x[k] for x in base if x.get(k) is not None])), 4),
          round(float(np.mean([abs(x[k]) for x in base if x.get(k) is not None])), 4), round(sd[k], 4)) for k in keys})
    splits = [("all", lambda x: True), ("won", lambda x: x["won"] is True), ("lost", lambda x: x["won"] is False),
              ("<10min", lambda x: x["tau"] < 10), ("10-20min", lambda x: 10 <= x["tau"] < 20), (">=20min", lambda x: x["tau"] >= 20)]
    for ev in ("last_dozer", "humvee_loaded", "loss_near_def"):
        E = [x for x in rec if ev in x["ev"]]
        print(f"\n{ev}: n={len(E)}")
        for name, f in splits:
            S = [x for x in E if f(x)]
            B = [x for x in base if f(x)]
            cells = []
            for k in keys:
                c = cluster_ci(S, k, a.boot, rng)
                b = cluster_ci(B, k, a.boot, rng) if B else None
                cells.append(f"{k} {c[0]:+.3f} [{c[1]:+.3f},{c[2]:+.3f}] (base {b[0]:+.3f})" if c and b else f"{k} n/a")
            print(f"  {name:9s} n={len(S):4d}  " + "  ".join(cells))


if __name__ == "__main__":
    main()
