"""behav-1011: does the bot change what it does after it first SEES something?  Reads the league games' behaviour records
(league/behav_<host>.jsonl, written by bot/rl_actor.py from bot/behav.py) and runs the sighting test of docs/paper/ADAPT_CHANGES_1011.md
section 4 per opponent family: for each game where an enemy template matching ITEM is first seen at t, (the 90 s after t) minus (the 90 s
before); subtract the same difference measured in games that never saw it, at times drawn at random from the seen distribution; bootstrap
95% interval of that difference-in-differences.  Outcomes are read from the 30 s samples (linear interpolation): army value (money's
worth of our built non-worker units), our built units, our units in the enemy half, and a push starting in the window.
  python tools/league/adapt_report.py league/behav_*.jsonl [--item "aircraft=Raptor|Comanche|A10" ...] [--family opus]"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from collections import defaultdict

import numpy as np

W = 90.0
DEFAULT_ITEMS = {"aircraft": "Raptor|Comanche|A10|Aurora|MiG|Helix", "battle drone": "BattleDrone", "strategy centre": "StrategyCenter",
                 "avenger": "Avenger", "tomahawk": "Tomahawk", "crusader": "Crusader"}
OUTCOMES = ("army_value", "units", "in_enemy_half", "push_starts")


def load(paths):
    rows = []
    for p in paths:
        for f in glob.glob(p):
            with open(f, encoding="utf-8") as h:
                for line in h:
                    line = line.strip()
                    if line:
                        try:
                            rows.append(json.loads(line))
                        except ValueError:
                            pass
    return rows


def series(g):
    """Per game: sample times and the outcome series (the unit count excludes structures)."""
    s = g.get("s") or []
    if len(s) < 2:
        return None
    st = set(g.get("st") or [])
    t = np.array([x[0] for x in s], float)
    units = np.array([sum(c for i, c in enumerate(x[1]) if i not in st) for x in s], float)
    return {"t": t, "army_value": np.array([x[4] for x in s], float), "units": units, "in_enemy_half": np.array([x[5] for x in s], float)}


def window_diff(sr, push, t):
    """After-window change minus before-window change at time t; None when the 90 s on either side are outside the samples."""
    ts = sr["t"]
    if t - W < ts[0] or t + W > ts[-1]:
        return None
    out = []
    for k in ("army_value", "units", "in_enemy_half"):
        def v(x, k=k):
            return float(np.interp(x, ts, sr[k]))
        out.append((v(t + W) - v(t)) - (v(t) - v(t - W)))

    def p(a, b):
        return float(push is not None and a < push <= b)
    out.append(p(t, t + W) - p(t - W, t))
    return out


def first_seen(g, rx):
    ts = [t for nm, t in (g.get("seen") or {}).items() if rx.search(nm)]
    return min(ts) if ts else None


def boot(a, b, n_boot, rng):
    d = float(a.mean() - b.mean())
    if len(a) < 2 or len(b) < 2:
        return d, float("nan"), float("nan")
    bs = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(n_boot)]
    return d, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def report(rows, items=None, family=None, n_boot=1000, seed=0):
    items = items or DEFAULT_ITEMS
    rng = np.random.default_rng(seed)
    by = defaultdict(list)
    for g in rows:
        fam = (g.get("opp") or {}).get("family", "?")
        if family is None or fam == family:
            by[fam].append(g)
    out = []
    for fam, games in sorted(by.items()):
        prep = [(g, series(g)) for g in games]
        prep = [(g, sr) for g, sr in prep if sr is not None]
        for label, pat in items.items():
            rx = re.compile(pat)
            seen, unseen = [], []
            for g, sr in prep:
                t = first_seen(g, rx)
                (seen if t is not None else unseen).append((g, sr, t))
            times = [t for _, _, t in seen]
            sd = [d for g, sr, t in seen if (d := window_diff(sr, g.get("push"), t)) is not None]
            ud = []
            for g, sr, _ in unseen:
                if times:
                    d = window_diff(sr, g.get("push"), float(rng.choice(times)))
                    if d is not None:
                        ud.append(d)
            row = {"family": fam, "item": label, "n_seen": len(seen), "n_unseen": len(unseen), "n_used": (len(sd), len(ud))}
            for i, k in enumerate(OUTCOMES):
                row[k] = boot(np.array([d[i] for d in sd]), np.array([d[i] for d in ud]), n_boot, rng) if sd and ud else (float("nan"),) * 3
            out.append(row)
    return out


def table(rows):
    head = f"{'family':<18}{'item':<16}{'seen/unseen':<12}" + "".join(f"{k:<30}" for k in OUTCOMES)
    lines = [head]
    for r in rows:
        cells = "".join(f"{('%+.2f [%+.2f,%+.2f]' % r[k]) + ('*' if r[k][1] > 0 or r[k][2] < 0 else ''):<30}" for k in OUTCOMES)
        lines.append(f"{r['family']:<18}{r['item']:<16}{str(r['n_seen']) + '/' + str(r['n_unseen']):<12}{cells}")
    return "\n".join(lines) + "\n(* = 95% interval excludes 0; difference-in-differences vs games that never saw the item)"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--item", action="append", default=[], help="label=regex over enemy template names (repeatable)")
    ap.add_argument("--family")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args(argv)
    items = dict(i.split("=", 1) for i in a.item) or None
    print(table(report(load(a.files), items, a.family, a.boot)))


if __name__ == "__main__":
    sys.exit(main())
