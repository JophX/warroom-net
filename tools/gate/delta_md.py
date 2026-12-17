"""Prints the margin table of docs/V7_GATE.md (markdown) from the pro reference: python tools/gate/delta_md.py [n_cap]"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from bot import v7_gate as G  # noqa: E402


def f(v, kind):
    return f"{100 * v:.1f} pts" if kind == "bin" else f"{v:.3g}"


def main():
    cap = int(sys.argv[1]) if len(sys.argv) > 1 else G.N_CAP_GAMES
    n, t = G.planned_games(G.pro_reference(), cap)
    print(f"Games per model: **{n}** (cap {cap}).\n")
    print("| Item | variant | pro seats | pro SD | pro 90% CI half-width | split spread | practical floor | delta | reason | bot seats for 80% power | games |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for it, e in t.items():
        k = G.ITEMS[it]["kind"]
        for w, d in e.items():
            if not d["widened"]:
                why = "pro split spread" if d["spread"] >= d["floor"] else "practical floor (5 pts / 5% of the pro mean / absolute)"
            else:
                why = f"widened from {f(d['nominal'], k)} to what 80% power needs at {cap} games"
                if d["pro_limited"]:
                    why += "; the pro 90% CI alone is wider than the nominal delta"
                elif d["games_nominal"] == float("inf"):
                    why += "; the pro n alone cannot give 80% power at the nominal delta"
            sd = f"{d['sd']:.3f}" if k == "bin" else f"{d['sd']:.3g}"
            print(f"| `{it}` | {w} | {d['n_pro']} | {sd} | {f(d['pro_ci_half'], k)} | {f(d['spread'], k)} | {f(d['floor'], k)} | **{f(d['delta'], k)}** | {why} | "
                  f"{d['n_bot']:.0f} | {d['games']:.0f} |")


main()
