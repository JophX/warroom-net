"""Plumbing check of the RL worker's privileged inputs (bot/segment.py body["priv"], bot/priv_critic.py, frozen format F = 109): every
decision's row in the tapped segments against what that game's own samples file gives at online.play's read timing (the first decision at
or after each 30 s check reads the samples written so far; a decision sees the latest sample of the last read at or before it).

For each decision: the candidate rows are bot/priv_critic.vector at every sample index (and zeros for "none yet"); the row the actor wrote
must equal one of them to float16 precision, and that one must be (a) never a sample after the decision (the hard rule: the future),
(b) the emulated index, or a sample the live read could not yet see (one 30 s step older: the engine had not written both sides of the
newest sample when the actor read the file), or a newer one the read already saw that is still not after this decision (the engine runs
ahead of the observation). Anything else is a mismatch, reported with its game, segment and decision.

    python tools/critic/priv_check.py --tap DIR [DIR ...] --out check.json
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bot import adjudicate as ADJ  # noqa: E402
from bot import priv_critic as PCR  # noqa: E402
import critic_data as CD  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tap", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-eps", type=int, default=0)
    a = ap.parse_args(argv)
    pred = ADJ.Predictor()
    F = PCR.width(pred)
    eps = CD.scan(a.tap)
    smp = {}
    for d in a.tap:
        for p in glob.glob(os.path.join(d, "samples", "*.samples.jsonl")):
            smp.setdefault(os.path.basename(p), p)
    cnt = collections.Counter()
    bad, tails = [], []
    lag_hist = collections.Counter()
    names = sorted(eps)[: a.max_eps or None]
    for ep in names:
        if 0 not in eps[ep]:
            cnt["no_k0"] += 1
            continue
        segs = CD.load(eps[ep])
        h0 = segs[0][0]
        g, host, v0 = int(h0["g"]), h0["host"], int(h0["v"])
        sm = [p for n, p in smp.items() if n.startswith(f"rlg_{g}.{host}.") and n.endswith(f"__ol{v0}_{g}.session.json.samples.jsonl")]
        if len(sm) != 1:
            cnt["samples_missing"] += 1
            continue
        trace = CD.read_trace(sm[0])
        level = h0.get("level") or "hard"
        cand = np.stack([np.zeros(F, np.float32)] + [PCR.vector(trace, j, pred, level) for j in range(len(trace))]).astype(np.float32)
        ts = np.asarray([x[0] for x in trace], np.float64)
        cnt["episodes"] += 1
        # all decisions of the game in order (learned ones and each segment's bootstrap row: the bootstrap row is the next one's first)
        taus_all, rows_all, where = [], [], []
        for h, body in segs:
            if "priv" not in body:
                cnt["segments_without_priv"] += 1
                continue
            pv = np.asarray(body["priv"], np.float32)
            f = np.asarray(body["f"], np.int64)
            for j in range(len(f)):
                taus_all.append(f[j] / 60.0)
                rows_all.append(pv[j])
                where.append((int(h["k"]), j))
        if not rows_all:
            continue
        taus = np.asarray(taus_all)
        # the emulated read timing over the game's distinct decisions (a bootstrap row repeats the next segment's first decision)
        uniq = sorted(set(np.round(taus, 6)))
        em = dict(zip(uniq, CD.sample_index(trace, np.asarray(uniq), "read")))
        for tau, row, (k, j) in zip(taus, rows_all, where):
            cnt["rows"] += 1
            tol = 2e-3 * (1.0 + np.abs(cand))
            hit = np.nonzero((np.abs(cand - row[None, :]) <= tol).all(1))[0] - 1     # -1 = zeros (no sample yet)
            e = int(em[round(float(tau), 6)])
            if len(hit) == 0:
                last_t = float(ts[-1]) if len(ts) else -ADJ.STEP_S
                if last_t + ADJ.STEP_S <= tau + 1e-6:
                    # the copy ends more than a 30 s step before this decision: the engine wrote a newer sample the actor could read and
                    # the tap never copied (the game's work folder went away within a poll); the tap's gap, not the actor's
                    cnt["tap_tail"] += 1
                    tails.append({"ep": ep, "k": k, "j": j, "tau": float(tau), "last_copied_t": last_t})
                    continue
                cnt["no_candidate"] += 1
                bad.append({"ep": ep, "k": k, "j": j, "tau": float(tau), "why": "matches no sample's vector"})
                continue
            hs = sorted(set(int(x) for x in hit))
            # several samples can share a vector (nothing changed): the emulated one if it is among them, else the nearest one that is
            # not after the decision; "future" only when every matching sample is after it
            ok = [x for x in hs if x < 0 or ts[x] <= tau + 1e-6]
            if e in hs:
                used = e
            elif ok:
                used = min(ok, key=lambda x: (abs(x - e), -x))
            else:
                cnt["future"] += 1
                bad.append({"ep": ep, "k": k, "j": j, "tau": float(tau), "why": f"only samples after the decision match ({[float(ts[x]) for x in hs]})"})
                continue
            lag_hist[e - used] += 1
            if used == e:
                cnt["exact"] += 1
            elif e - used == 1:
                cnt["one_older"] += 1             # the live read had not seen the newest sample (not yet written, or one side only)
            elif used > e:
                cnt["newer_ok"] += 1              # the read saw a sample timed after the read's decision but not after this one: allowed
            else:
                cnt["other_index"] += 1
                bad.append({"ep": ep, "k": k, "j": j, "tau": float(tau), "why": f"sample {used} where the read timing gives {e}"})
    out = {"counts": dict(cnt), "emulated_minus_used": {str(k): v for k, v in sorted(lag_hist.items())}, "mismatches": bad[:200],
           "n_mismatches": len(bad), "tap_tails": tails[:200]}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"[priv_check] {dict(cnt)}; emulated - used index {dict(sorted(lag_hist.items()))}; mismatches {len(bad)} -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
