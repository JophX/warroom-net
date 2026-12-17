"""it12 capture-drop diagnosis, PC side (5 Nov): reads capture_window.py's lines (one per gate game) and tests the hypothesis
that the Capture Building upgrade is an independent per-decision coin in the window where it can be bought (Barracks up,
cash >= $1000, first 5 min), so that fewer eligible decisions mean fewer captures.

  (1) paired capture (owned in any state sample) on the shared seeds, exact McNemar
  (2) eligible decisions per game: the window's orders (n_window), the window in seconds, the order rate in it; paired means
  (3) the seeds where the base captured and the candidate did not: what the candidate ordered in its window, when its cash
      fell under $1000 (t_low, the first 30-s sample under it), against the base's same seed
  (4) the per-decision hazard (discrete time: each eligible order before the capture is at risk; the capture order is the
      event; a game without one is censored at its window's end), by decision index, and P(capture in the window) by the
      window's order count, both models; under the hypothesis the hazard is flat in k and equal between the models
usage: python capture_coin.py CAPW.jsonl [--base TAG] [--cand TAG ...]"""
import json
import math
import sys
from collections import Counter, defaultdict


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def mean_se(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return float("nan"), float("nan"), 0
    m = sum(xs) / len(xs)
    v = sum((x - m) ** 2 for x in xs) / max(1, len(xs) - 1)
    return m, math.sqrt(v / len(xs)), len(xs)


def hazard(games, kmax=12):
    at, ev = Counter(), Counter()
    for g in games:
        if g["t_barracks"] is None:
            continue
        if g["capture_in_window"]:
            n = g["capture_idx"] + 1
            for k in range(1, n + 1):
                at[min(k, kmax)] += 1
            ev[min(n, kmax)] += 1
        else:
            for k in range(1, g["n_window"] + 1):
                at[min(k, kmax)] += 1
    tot_e, tot_a = sum(ev.values()), sum(at.values())
    return {k: (ev[k], at[k]) for k in sorted(at)}, (tot_e / tot_a if tot_a else float("nan")), tot_e, tot_a


def main():
    a = sys.argv
    rows = [json.loads(ln) for ln in open(a[1]) if ln.strip()]
    base = a[a.index("--base") + 1] if "--base" in a else "rb_v7ab139_hard_a10"
    cands = [a[i + 1] for i, x in enumerate(a) if x == "--cand"] or ["rb_wena01_hard_a10", "rb_wena02_hard_a10"]
    by = defaultdict(dict)
    for r in rows:
        by[r["tag"]][int(r["game"])] = r
    B = by[base]
    print(f"base {base}: {len(B)} games")
    for cand in cands:
        C = by[cand]
        seeds = sorted(set(B) & set(C))
        print(f"\n=== {cand} v {base}: {len(seeds)} shared seeds")
        # (1)
        bo = sum(1 for s in seeds if B[s]["capture_owned"] and not C[s]["capture_owned"])
        co = sum(1 for s in seeds if C[s]["capture_owned"] and not B[s]["capture_owned"])
        cb, cc = sum(B[s]["capture_owned"] for s in seeds), sum(C[s]["capture_owned"] for s in seeds)
        print(f"(1) capture owned: base {cb}/{len(seeds)} = {cb / len(seeds):.3f}, cand {cc}/{len(seeds)} = {cc / len(seeds):.3f}; "
              f"discordant base-only {bo}, cand-only {co}, exact McNemar p {mcnemar(bo, co):.3f}")
        mm = sum(1 for s in seeds for X in (B, C) if not X[s]["order_matches_owned"])
        print(f"    capture order in the replay v owned in the samples disagree in {mm} of {2 * len(seeds)} games")
        # (2)
        for nm, X in (("base", B), ("cand", C)):
            nw = mean_se([X[s]["n_window"] for s in seeds])
            wl = mean_se([(min(X[s]["t_low"] or 300.0, 300.0) - X[s]["t_barracks"]) if X[s]["t_barracks"] is not None else None for s in seeds])
            tb = mean_se([X[s]["t_barracks"] for s in seeds])
            tl = mean_se([X[s]["t_low"] for s in seeds])
            ct = mean_se([X[s]["capture_order_t"] for s in seeds if X[s]["capture_order_t"] is not None])
            print(f"(2) {nm}: window orders {nw[0]:.1f} +- {nw[1]:.1f}; window {wl[0]:.1f} +- {wl[1]:.1f} s; Barracks at {tb[0]:.1f} s; "
                  f"cash < $1000 first seen at {tl[0]:.1f} s (n {tl[2]}); capture ordered at {ct[0]:.1f} s (n {ct[2]})")
        d = mean_se([C[s]["n_window"] - B[s]["n_window"] for s in seeds])
        dw = mean_se([(min(C[s]["t_low"] or 300.0, 300.0) - (C[s]["t_barracks"] or 0)) - (min(B[s]["t_low"] or 300.0, 300.0) - (B[s]["t_barracks"] or 0))
                      for s in seeds if C[s]["t_barracks"] is not None and B[s]["t_barracks"] is not None])
        print(f"    paired cand - base: window orders {d[0]:+.1f} +- {d[1]:.1f}; window length {dw[0]:+.1f} +- {dw[1]:.1f} s")
        # (3)
        lost = [s for s in seeds if B[s]["capture_owned"] and not C[s]["capture_owned"]]
        won = [s for s in seeds if C[s]["capture_owned"] and not B[s]["capture_owned"]]
        for nm, ss, X, Y in (("lost (base captured, cand did not)", lost, C, B), ("gained (cand captured, base did not)", won, C, B)):
            if not ss:
                continue
            tc, tb_ = Counter(), Counter()
            for s in ss:
                tc.update(X[s]["window_by_type"])
                tb_.update(Y[s]["window_by_type"])
            print(f"(3) {nm}: {len(ss)} seeds")
            print(f"    cand window orders {mean_se([X[s]['n_window'] for s in ss])[0]:.1f}, cash < $1000 at "
                  f"{mean_se([X[s]['t_low'] for s in ss])[0]:.1f} s; base same seeds {mean_se([Y[s]['n_window'] for s in ss])[0]:.1f}, "
                  f"{mean_se([Y[s]['t_low'] for s in ss])[0]:.1f} s; cand ordered capture later in the game in "
                  f"{sum(1 for s in ss if X[s]['capture_order_t'] is not None)} (never: {sum(1 for s in ss if X[s]['capture_order_t'] is None)})")
            print("    cand's window orders by type: " + ", ".join(f"{k} {v}" for k, v in tc.most_common(8)))
            print("    base's window orders by type: " + ", ".join(f"{k} {v}" for k, v in tb_.most_common(8)))
            if nm.startswith("lost"):
                for s in ss[:12]:
                    x, y = X[s], Y[s]
                    print(f"      seed {s}: cand Barracks {x['t_barracks']}, cash<1000 {x['t_low']}, window {x['n_window']} "
                          f"{dict(Counter(x['window_by_type']).most_common(4))}, capture order {x['capture_order_t']}; "
                          f"base Barracks {y['t_barracks']}, cash<1000 {y['t_low']}, window {y['n_window']}, capture at {y['capture_order_t']} "
                          f"(index {y['capture_idx']})")
        # (4)
        for nm, X in (("base", B), ("cand", C)):
            hk, h, e, n = hazard([X[s] for s in seeds])
            print(f"(4) {nm} hazard per eligible order {h:.3f} ({e} captures in the window / {n} orders at risk); by index k: "
                  + ", ".join(f"{k}{'+' if k == 12 else ''} {ev}/{at}={ev / at:.2f}" for k, (ev, at) in hk.items() if at))
        bins = [(0, 0), (1, 2), (3, 5), (6, 10), (11, 20), (21, 40), (41, 10 ** 6)]
        print("    P(capture in the window | window orders), base / cand:")
        for lo, hi in bins:
            out = []
            for X in (B, C):
                gs = [X[s] for s in seeds if lo <= X[s]["n_window"] <= hi]
                out.append(f"{sum(g['capture_in_window'] for g in gs)}/{len(gs)}" + (f"={sum(g['capture_in_window'] for g in gs) / len(gs):.2f}" if gs else ""))
            print(f"      {lo}-{hi if hi < 10 ** 6 else 'up'}: {out[0]} / {out[1]}")
        for nm, X in (("base", B), ("cand", C)):
            r_ = sum(X[s]["rally"] for s in seeds)
            o_ = sum(X[s]["rally_over2s"] for s in seeds)
            print(f"(R2) {nm}: rally orders overwritten by the same building's next rally within 2 s: {o_}/{r_} = {o_ / max(1, r_):.3f}")


if __name__ == "__main__":
    main()
