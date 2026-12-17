"""regress3nov paired statistics (3 Nov 2026, docs/REGRESSION_3NOV.md): two arms on the same (level, seed) pairs, wins (a time-out is not a
win; for RL it is a loss, user 31 Oct). Exact McNemar test: two-sided binomial on the discordant pairs (one arm wins, the other does not).
The demo (v10games/p18demo/coord/demo.json, HEAD efe648c, 64 games) is the arm "demo". Read only.
usage: python stats_r3.py [A:B ...]      default: the doc's comparisons"""
import json
import sys
from math import comb

import analyze_r3 as A

PAIRS = ["US:H", "BT:H", "BTT:H", "At:H", "NR:H", "MK:H", "ZK:H", "NP:H", "W0:H", "CNT:H", "HT:H", "ST:H",
         "UST:HT", "NRT:HT", "MKT:HT", "ZKT:HT", "NPT:HT", "W0T:HT", "CNTT:HT", "STT:HT", "US:At", "UST:At",
         "B:Hd", "HTd:Hd", "Ah:Hh", "USh:Hh", "USTh:HTh", "USh:Ah",
         "USd:demo", "Ad:demo", "USd:Ad",
         "UUS:US", "USY:UUS", "UNL:UUS", "USY:US", "UNL:US", "USY:H", "UNL:H"]     # wave 8: HEAD 96157c6's default and its two A/B arms


def rows_of():
    rows, _ = A.load()
    demo = json.load(open(A.DEMO))["rows"]
    for r in (demo.values() if isinstance(demo, dict) else demo):
        if isinstance(r, dict) and "game" in r:
            rows[("demo", r.get("level_name") or r.get("level"), r["game"])] = r
    return rows


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def compare(rows, a1, a2):
    """Paired on the (level, seed) both arms played: wins (W) and outright losses (L, the engine's own defeat), each with the count of
    pairs where only A / only B has it and the exact McNemar p."""
    keys = sorted((k[1], k[2]) for k in rows if k[0] == a1 and (a2, k[1], k[2]) in rows)
    out = dict(n=len(keys))
    for tag in ("W", "L"):
        x1 = [A.res(rows[(a1, lv, g)]) == tag for lv, g in keys]
        x2 = [A.res(rows[(a2, lv, g)]) == tag for lv, g in keys]
        b = sum(x and not y for x, y in zip(x1, x2))
        c = sum(y and not x for x, y in zip(x1, x2))
        out[tag] = dict(a=sum(x1), b=sum(x2), only_a=b, only_b=c, p=mcnemar(b, c))
    return out


def main():
    rows = rows_of()
    pairs = sys.argv[1:] or PAIRS
    print(f"{'A:B':10} {'pairs':>5} | {'W A':>4} {'W B':>4} {'A only':>6} {'B only':>6} {'p':>7} | {'L A':>4} {'L B':>4} {'A only':>6} {'B only':>6} {'p':>7}")
    for pr in pairs:
        a1, a2 = pr.split(":")
        v = compare(rows, a1, a2)
        if v["n"]:
            w, l_ = v["W"], v["L"]
            print(f"{pr:10} {v['n']:5} | {w['a']:4} {w['b']:4} {w['only_a']:6} {w['only_b']:6} {w['p']:7.4f} | "
                  f"{l_['a']:4} {l_['b']:4} {l_['only_a']:6} {l_['only_b']:6} {l_['p']:7.4f}")
    dm = [k for k in rows if k[0] == "demo"]
    print("demo:", len(dm), "games,", sum(A.res(rows[k]) == "W" for k in dm), "W", sum(A.res(rows[k]) == "L" for k in dm), "L",
          sum(A.res(rows[k]) == "T" for k in dm), "T")


if __name__ == "__main__":
    main()
