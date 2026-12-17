"""The gate games' side of the critic go/no-go: privileged inputs ALONE (no policy core; the gates keep no tape) on many more Hard games.

Input: tools/adj_extract.py's gz jsonl (one line per finished gate game: its res.jsonl row + both sides' 30 s samples). One record per
sample time (the decision a critic would score there sees that sample: ideal timing, age 0), in critic_data's layout, so
tools/critic/critic_fit.py fits and scores it the same way (--no-core):
    tau = t of the sample, G = R gamma^((length - t) / decision_s) with R = +1 won, -1 otherwise (a time-out is a loss), the learner's
    gamma 0.999 per 20 s; p1 = bot/priv_critic.vector (the RL worker's frozen 109-wide format), i = the sample's own index.
Samples after the game's end (t > length_s) are left out.

    python tools/critic/critic_gate_priv.py --gz A.jsonl.gz [B ...] --out gate.npz
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from bot import adjudicate as ADJ  # noqa: E402
from bot import priv_critic as PCR  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gz", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gamma", type=float, default=0.999)
    ap.add_argument("--decision-s", type=float, default=20.0)
    a = ap.parse_args(argv)
    pred = ADJ.Predictor()
    eps, tables = [], []
    cols = {k: [] for k in ("game", "tau", "G", "p1", "i")}
    seen = set()
    skipped = {"dup": 0, "no_trace": 0, "no_length": 0}
    for p in a.gz:
        with gzip.open(p, "rt") as f:
            for ln in f:
                r = json.loads(ln)
                if r["id"] in seen:
                    skipped["dup"] += 1
                    continue
                seen.add(r["id"])
                tr = ADJ.trace_from_rows(r["samples"])
                L = r.get("length_s")
                if L is None:
                    skipped["no_length"] += 1
                    continue
                tr = [x for x in tr if x[0] <= float(L) + 1e-6]
                if len(tr) < 2:
                    skipped["no_trace"] += 1
                    continue
                k = len(eps)
                R = 1.0 if r.get("won") is True else -1.0
                eps.append({"ep": f"{r['src']}#{r['game']}#{r['id']}", "won": r.get("won"), "length_s": L, "src": r["src"], "game": r["game"],
                            "n": len(tr)})
                tables.append([[t, own, foe] for t, own, foe in tr])
                lvl = r.get("level") or "hard"
                for j, (t, _, _) in enumerate(tr):
                    cols["game"].append(k)
                    cols["tau"].append(t)
                    cols["G"].append(R * a.gamma ** ((float(L) - t) / a.decision_s))
                    cols["p1"].append(PCR.vector(tr, j, pred, lvl))
                    cols["i"].append(j)
    N = len(cols["tau"])
    p1 = np.asarray(cols["p1"], np.float16)
    i = np.asarray(cols["i"], np.int32)
    np.savez(a.out, game=np.asarray(cols["game"], np.int32), tau=np.asarray(cols["tau"], np.float32), G=np.asarray(cols["G"], np.float32),
             gamma=np.zeros(N, np.float32), r=np.zeros(N, np.float32), c=np.zeros((N, 0), np.float16), V_f=np.zeros(N, np.float32),
             p1_ideal=p1, p1_read=p1, i_ideal=i, i_read=i)
    with open(a.out[:-4] + ".json", "w") as f:
        json.dump({"episodes": eps, "counts": {"episodes": len(eps), **skipped}, "source": a.gz}, f, default=str)
    with open(a.out[:-4] + ".tables.json", "w") as f:
        json.dump(tables, f)
    print(f"[critic_gate_priv] {len(eps)} games ({sum(e['won'] is True for e in eps)} won), {N} sample rows, skipped {skipped} -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
