# Game logic runs 60 frames per second; every frame -> second conversion here divides by 60.
"""Play-time bias vectors learned from data (5 Nov, docs/V7_REGRESSION.md round 2): how far the bot's own games are from the pros',
per order type, as logit adjustments (Menon et al. 2021, "Long-tail learning via logit adjustment": subtract tau * log(prior ratio)
from the logits; tau = 1 here, the file is the vector).

    python tools/v7_regression/bias_vectors.py OUT.json RES.jsonl [RES.jsonl ...]

* pros: the stage-3 USA seats of DATA_MANIFEST (split != unused, the v7 gate's reference), in the training view (keep_rows, re-clicks
  within 1 s dropped as repeat_rows does), noop left out: what the type head and the units pointer were trained to reproduce.
* bot: the refusal_count rows of one arm (sent_by_type, sent_units_by_type), every row given (settle duplicates before).

type[t] = log(r_bot(t) / r_pro(t)), r = count / orders (non-noop).  Policy subtracts it from the type logit (bot over-uses t: lower).
end[t]  = log(x_bot(t) / x_pro(t)), x = extra units per order of type t (mean units - 1).  The pointer's first unit is forced and each
          later step stops with probability s, so E[units] = 1/s and logit(s) = -log(E[units] - 1): adding end[t] to the END logit
          moves the bot's mean to the pros' (exact for a constant s; the pointer's s varies, so it is the first-order correction).
Thin evidence is shrunk by empirical Bayes, not cut by hand: counts get the Jeffreys +1/2, each log ratio b has the Poisson variance
v = 1/(a + 1/2) + 1/(b + 1/2) of its two counts, the spread of the true ratios is v0 = mean(b^2) - mean(v) over the types (method of
moments, true ratios centred on 0), and the file holds b * v0 / (v0 + v) (James-Stein / Efron-Morris).  A type seen thousands of
times keeps its ratio; one seen twice gets ~0.  No per-type constant is chosen by hand.
"""
import collections
import datetime
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from bot import imitate as I  # noqa: E402
from bot import obs_spec as S  # noqa: E402

DATA = os.path.join(os.environ.get("WARROOM_BOT_DIR", r"C:\WarRoomBot"), "data", "x_stage1_e1x", "out")


def pro_counts():
    man = json.load(open(os.path.join(DATA, "DATA_MANIFEST.json")))["files"]
    files = sorted(k for k, v in man.items() if 3 in v["stages"] and v["split"] != "unused")
    c, n_u, e_u, seats = collections.Counter(), collections.Counter(), collections.Counter(), 0
    for f in files:
        z = np.load(os.path.join(DATA, f), allow_pickle=True)
        if str(z["side"]) != "USA":
            continue
        typ = z["type"]
        keep = I.keep_rows(z, typ)
        keep = keep[0] if isinstance(keep, tuple) else keep
        keep = keep & ~I.repeat_rows(z, typ, keep)
        units = I.units_of(z)
        seats += 1
        for i in np.nonzero(keep)[0]:
            t = S.ORDERS[int(typ[i])]
            if t == "noop":
                continue
            c[t] += 1
            k = int((units[i] >= 0).sum())
            if k:
                n_u[t] += 1
                e_u[t] += k - 1
    return c, n_u, e_u, seats, files


def bot_counts(paths):
    c, n_u, e_u, games = collections.Counter(), collections.Counter(), collections.Counter(), 0
    for p in paths:
        for line in open(p):
            r = json.loads(line)
            games += 1
            for t, n in r["sent_by_type"].items():
                if t == "noop":
                    continue
                c[t] += n
                u = r.get("sent_units_by_type", {}).get(t, 0)
                if u:
                    n_u[t] += n
                    e_u[t] += u - n
    return c, n_u, e_u, games


def _shrunk(raw: dict) -> dict:
    """raw: t -> (log ratio, variance) -> t -> the empirical-Bayes shrunk log ratio (module docstring)."""
    if not raw:
        return {}
    v0 = max(0.0, sum(b * b for b, _ in raw.values()) / len(raw) - sum(v for _, v in raw.values()) / len(raw))
    return {t: round(b * v0 / (v0 + v), 4) if v0 > 0 else 0.0 for t, (b, v) in raw.items()}


def vectors(pro, bot):
    pc, pn, pe = pro[:3]
    bc, bn, be = bot[:3]
    types = [t for t in S.ORDERS if t != "noop"]
    NP, NB = sum(pc.values()), sum(bc.values())
    raw_t, raw_e = {}, {}
    for t in types:
        if pc[t] or bc[t]:
            raw_t[t] = (math.log(((bc[t] + 0.5) / NB) / ((pc[t] + 0.5) / NP)), 1 / (bc[t] + 0.5) + 1 / (pc[t] + 0.5))
        if pn[t] and bn[t]:
            raw_e[t] = (math.log(((be[t] + 0.5) / bn[t]) / ((pe[t] + 0.5) / pn[t])), 1 / (be[t] + 0.5) + 1 / (pe[t] + 0.5))
    typ, end = _shrunk(raw_t), _shrunk(raw_e)
    return {t: typ.get(t, 0.0) for t in types}, end


def main(out, res):
    pro, bot = pro_counts(), bot_counts(res)
    typ, end = vectors(pro, bot)
    doc = {"type": typ, "end": end,
           "how": "tools/v7_regression/bias_vectors.py (module docstring): type = log(p_bot/p_pro), end = log(x_bot/x_pro), shrunk by K pseudo-counts",
           "made": datetime.datetime.now().isoformat(timespec="seconds"),
           "pro": {"seats": pro[3], "orders": sum(pro[0].values()), "counts": dict(pro[0])},
           "bot": {"games": bot[3], "orders": sum(bot[0].values()), "counts": dict(bot[0]), "rows": [os.path.basename(p) for p in res]}}
    with open(out, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)
    for t in sorted(typ, key=lambda k: -abs(typ[k]))[:12]:
        print(f"{t:28s} type {typ[t]:+.2f}  end {end.get(t, 0):+.2f}  pro {pro[0][t]:6d}  bot {bot[0][t]:6d}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
