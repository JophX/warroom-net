"""TOW matched comparison and War Factory / Humvee reach, bot (host samples) vs pros (shards).

    python tools/pro_reach.py rb_v7ab139_hard_a6 rb_v7ab139_hard_c [--also TAG ...] [--markdown OUT.md]

(a) TOW at a landmark L: only bot games ALIVE at L (immortal-time handling), with a War Factory in the last snapshot at or before L and a Humvee
    already produced by L; arms = TOW upgrade done by L vs not.  Win %, Wilson CI, n per cell, risk difference (unpaired and Mantel-Haenszel by seed
    over the tags), and the games needed for a +-10 point half-width.
(b) Reach: share of bot / pro games that ever have a War Factory and a Humvee, CDF at 6/8/10/12/15 min, and why the bot games that never reach it fail.
Bot rows are score_tag's one-row-per-seed set (tools/pro_gaps.py bot_games rule); the samples are every 30 s, so times are quantised to 30 s.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pro_gaps as PG  # noqa: E402
import score_tag as ST  # noqa: E402

LANDMARKS = (480, 600, 720, 900)
CDF_AT = (360, 480, 600, 720, 900)
WF, HUM, TOW = "AmericaWarFactory", "AmericaVehicleHumvee", "Upgrade_AmericaTOWMissile"
NL = chr(10)

COLLECT = r'''
import glob, json, os, sys
tag, level = sys.argv[1], sys.argv[2]
wf, hum, tow = set(json.loads(sys.argv[3])), set(json.loads(sys.argv[4])), int(sys.argv[5])
d = "/scratch/user/gate/%s/%s" % (tag, level)
KEEP = ("game", "won", "length_s", "adjudicated", "failed", "sent")
rows = []
try:
    for ln in open(d + "/res.jsonl"):
        if ln.strip().startswith("{"):
            try:
                r = json.loads(ln)
            except ValueError:
                continue
            rows.append({k: r.get(k) for k in KEEP if k in r})
except IOError:
    pass
ser = {}
for r in rows:
    g = r.get("game")
    fs = sorted(glob.glob("%s/work/*chon%s_*.samples.jsonl" % (d, g)), key=os.path.getmtime)
    if not isinstance(g, int) or not fs:
        continue
    wfs, hum_t, tow_t, end, blds = [], None, None, 0.0, None
    for ln in open(fs[-1]):
        try:
            s = json.loads(ln)
        except ValueError:
            continue
        if s.get("name") != "WarRoom Bot":
            continue
        t = s["t"]; end = max(end, t); blds = s.get("buildings")
        wfs.append([t, sum(c for i, c in s.get("structures", []) if i in wf)])
        if hum_t is None and any(i in hum and c > 0 for i, c in s.get("unit_types", [])):
            hum_t = t
        if tow_t is None and tow in s.get("upgrades", []):
            tow_t = t
    ser[str(g)] = dict(wf=wfs, hum=hum_t, tow=tow_t, end=end, blds=blds)
print(json.dumps(dict(rows=rows, ser=ser)))
'''


def idx(names, pred):
    return [i for i, n in enumerate(names) if pred(n)]


def collect(tag: str, level: str = "hard_nocheat_oil") -> dict:
    V = PG._V()
    wf = idx(V["templates"], lambda n: PG.vanilla(n) == WF)
    hum = idx(V["templates"], lambda n: PG.vanilla(n) == HUM)
    tow = V["upgrades"].index(TOW)
    out = {}
    for h in ST.HOSTS:
        p = subprocess.run(["ssh", "-x", "-o", "BatchMode=yes", f"{ST.USER}@{h}.example.org",
                            f"nice -n 19 python3 -c {shlex.quote(COLLECT)} {tag} {ST.normalise_level(level)} {shlex.quote(json.dumps(wf))} {shlex.quote(json.dumps(hum))} {tow}"],
                           capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=600)
        try:
            out[h] = json.loads(p.stdout)
        except ValueError:
            raise SystemExit(f"pro_reach: host {h} gave no usable output for {tag}: {p.stderr[-300:]}")
    return out


def games(raw: dict, expect: int = 180) -> list:
    sc = ST.score_rows({h: v["rows"] for h, v in raw.items()}, "unverified", expect=expect)
    out = []
    for sd in sc["seeds"]:
        host = sc["owner"][sd]
        row = next(r for r in raw[host]["rows"] if r.get("game") == sd and not ST.row_failed(r))
        s = raw[host]["ser"].get(str(sd))
        if not s:
            continue
        wfs = s["wf"]
        wf_first = next((t for t, n in wfs if n > 0), None)
        out.append(dict(seed=sd, won=ST.classify(row) == "W", length=float(row.get("length_s") or 0), end=s["end"], wf=wfs, wf_first=wf_first,
                        hum=s["hum"], tow=s["tow"], blds=s["blds"]))
    return out


def wil(w, n):
    return ST.wilson(w, n) if n else (float("nan"), float("nan"))


def wf_at(g, L):
    n = 0
    for t, c in g["wf"]:
        if t <= L:
            n = c
    return n


def cell(gs, L):
    """Games alive at L with a War Factory standing at L and a Humvee produced by L; arms by TOW done by L."""
    el = [g for g in gs if g["length"] > L and wf_at(g, L) > 0 and g["hum"] is not None and g["hum"] <= L]
    y = [g for g in el if g["tow"] is not None and g["tow"] <= L]
    n = [g for g in el if not (g["tow"] is not None and g["tow"] <= L)]
    alive = [g for g in gs if g["length"] > L]
    return alive, el, y, n


def mh(per_tag, L):
    """Mantel-Haenszel risk difference stratified by seed (seed strata with both arms)."""
    by = {}
    for t, gs in per_tag.items():
        _, el, y, n = cell(gs, L)
        for g in y:
            by.setdefault(g["seed"], ([], []))[0].append(g["won"])
        for g in n:
            by.setdefault(g["seed"], ([], []))[1].append(g["won"])
    st = [(len(Y) * len(N) / (len(Y) + len(N)), np.mean(Y) - np.mean(N)) for Y, N in by.values() if Y and N]
    if not st:
        return None, 0, None
    est = lambda S: sum(w * d for w, d in S) / sum(w for w, _ in S)
    rng = np.random.default_rng(0)
    bs = sorted(est([st[i] for i in rng.integers(0, len(st), len(st))]) for _ in range(1000))
    return est(st), len(st), (bs[25], bs[974])


def need(p1, p0, half=0.10):
    """Games per arm for a +-half 95% interval on the risk difference."""
    return math.ceil(1.96 ** 2 * (p1 * (1 - p1) + p0 * (1 - p0)) / half ** 2)


def pros_reach(pros):
    r = []
    for g in pros:
        w, h = g["ev"].get(f"struct:{WF}"), g["ev"].get(f"unit:{HUM}")
        r.append((w, h, g["dur"], max(w, h) if w is not None and h is not None else None))
    return r


def fmt(x, d=0):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"


def pc(w, n):
    lo, hi = wil(w, n)
    return f"{100 * w / n:.0f}% ({100 * lo:.0f}-{100 * hi:.0f}) n={n}" if n else "n=0"


def report(per_tag: dict, pros: list, main_tags: list) -> str:
    L = []
    w = L.append
    pooled = [g for t in main_tags for g in per_tag[t]]
    w(f"Tags pooled: {', '.join(main_tags)} ({len(pooled)} scored games, samples every 30 s). Pros: {len(pros)} CXN 3-oil USA v USA player-games.")
    w("")
    w("(a) TOW with a War Factory standing and a Humvee produced by the landmark L, games alive at L; arms = TOW done by L (win %, Wilson 95%)")
    w("")
    w("| L | alive at L | WF + Humvee by L | with TOW | without TOW | risk difference (unpaired) | MH by seed, bootstrap 95% (seeds with both arms) | n per arm for +-10 pts |")
    w("|---|---|---|---|---|---|---|---|")
    for Lm in LANDMARKS:
        alive, el, y, n = cell(pooled, Lm)
        wy, wn = sum(g["won"] for g in y), sum(g["won"] for g in n)
        d = ""
        nd = ""
        if y and n:
            p1, p0 = wy / len(y), wn / len(n)
            se = math.sqrt(p1 * (1 - p1) / len(y) + p0 * (1 - p0) / len(n))
            d = f"{100 * (p1 - p0):+.0f} (+-{100 * 1.96 * se:.0f})"
            nd = str(need(max(min(p1, 0.97), 0.03), max(min(p0, 0.97), 0.03)))
        m, k, ci = mh({t: per_tag[t] for t in main_tags}, Lm)
        w(f"| {Lm // 60} min | {len(alive)} | {len(el)} | {pc(wy, len(y))} | {pc(wn, len(n))} | {d} | {('%+.0f [%.0f, %+.0f]' % (100 * m, 100 * ci[0], 100 * ci[1])) if m is not None else '-'} ({k}) | {nd} |")
    w("")
    w("Per tag at 10 min: " + "; ".join(
        f"{t}: with {pc(sum(g['won'] for g in cell(per_tag[t], 600)[2]), len(cell(per_tag[t], 600)[2]))}, without {pc(sum(g['won'] for g in cell(per_tag[t], 600)[3]), len(cell(per_tag[t], 600)[3]))}"
        for t in main_tags))
    w("")
    w("(b) Reach of 'War Factory built and at least one Humvee produced'")
    w("")
    w("| min | " + " | ".join(str(c // 60) for c in CDF_AT) + " | ever |")
    w("|---|" + "---|" * (len(CDF_AT) + 1))
    bot_t = [(g["wf_first"], g["hum"]) for g in pooled]
    both = [max(a, b) if a is not None and b is not None else None for a, b in bot_t]
    w("| bot, share of ALL games reaching it by then | " + " | ".join(f"{100 * sum(1 for b in both if b is not None and b <= c) / len(both):.0f}%" for c in CDF_AT)
      + f" | {100 * sum(1 for b in both if b is not None) / len(both):.0f}% |")
    elig = lambda c: [(b, g) for b, g in zip(both, pooled) if g["length"] > c]
    w("| bot, among games still running at that minute | " + " | ".join(
        f"{100 * sum(1 for b, g in elig(c) if b is not None and b <= c) / max(len(elig(c)), 1):.0f}%" for c in CDF_AT) + " | |")
    pr = pros_reach(pros)
    w("| pros, share of ALL games | " + " | ".join(f"{100 * sum(1 for a in pr if a[3] is not None and a[3] <= c) / len(pr):.0f}%" for c in CDF_AT)
      + f" | {100 * sum(1 for a in pr if a[3] is not None) / len(pr):.0f}% |")
    pe = lambda c: [a for a in pr if a[2] > c]
    w("| pros, among games still running | " + " | ".join(
        f"{100 * sum(1 for a in pe(c) if a[3] is not None and a[3] <= c) / max(len(pe(c)), 1):.0f}%" for c in CDF_AT) + " | |")
    bt = [b for b in both if b is not None]
    pt = [a[3] for a in pr if a[3] is not None]
    w("")
    w(f"Median time to reach it (those that do): bot {fmt(float(np.median(bt)))} s (n={len(bt)}), pros {fmt(float(np.median(pt)))} s (n={len(pt)}).")
    nev = [(g, b) for g, b in zip(pooled, both) if b is None]
    p90wf = float(np.percentile([a[0] for a in pr if a[0] is not None], 90))
    c_nowf = [g for g, _ in nev if g["wf_first"] is None]
    c_nohum = [g for g, _ in nev if g["wf_first"] is not None]
    early = [g for g in c_nowf if g["length"] < p90wf]
    w("")
    w(f"Bot games that never reach it: {len(nev)} of {len(pooled)} ({100 * len(nev) / len(pooled):.0f}%); won {sum(g['won'] for g, _ in nev)} of them.")
    w(f"- never had a War Factory: {len(c_nowf)} (of which game ended before the pros' p90 WF time {p90wf:.0f} s, i.e. dead or adjudicated first: {len(early)}; survived longer but never built one: {len(c_nowf) - len(early)}; won {sum(g['won'] for g in c_nowf)}).")
    w(f"- built a War Factory but no Humvee produced: {len(c_nohum)} (won {sum(g['won'] for g in c_nohum)}; median length {fmt(float(np.median([g['length'] for g in c_nohum])) if c_nohum else None)} s).")
    return NL.join(L)


def _q(a):
    a = np.array(a, float)
    return f"{np.median(a):.2f} ({np.percentile(a, 25):.2f}-{np.percentile(a, 75):.2f}), n={len(a)}"


def fights_report(P: list, B: list) -> str:
    """(c) from tools/pro_combat.py {pro,npz} --fights rows: Missile Defenders per engaged Humvee, unload orders, TOW by 10 min per ratio tertile."""
    P = [p for p in P if "error" not in p]; B = [b for b in B if "error" not in b]
    L = []; w = L.append
    w("(c) Fight composition (tools/pro_combat.py --fights; engagement = Humvees engaged as in pro_combat, ended after 20 s without one; "
      "Missile Defenders involved = inside an engaged Humvee or on foot within 10% of the map of the engaged Humvees; bot = re-simulated played-out Hard games, "
      f"{len(B)} games; pros {len(P)} games)")
    w("")
    w("| population | minutes | engagements | MD per Humvee, median (IQR) | share with 0 MD | share with < 1 | share with >= 2 | evacuate / eng | exit / eng | engs with an unload |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for nm, R in (("pros", P), ("pros, top players", [p for p in P if p.get("top")]), ("bot", B)):
        E = [(g, f) for g in R for f in g["fights"]]
        for lo, hi, lab in ((0, 600, "0-10"), (600, 1200, "10-20"), (1200, 1e9, "20+"), (0, 1e9, "all")):
            S = [f for g, f in E if lo <= f["start"] < hi]
            if not S:
                continue
            r = np.array([f["ratio"] for f in S])
            w(f"| {nm} | {lab} | {len(S)} | {_q(r)} | {100 * (r == 0).mean():.0f}% | {100 * (r < 1).mean():.0f}% | {100 * (r >= 2).mean():.0f}% | "
              f"{np.mean([f['evac'] for f in S]):.2f} | {np.mean([f['exit'] for f in S]):.2f} | {100 * np.mean([(f['evac'] + f['exit']) > 0 for f in S]):.0f}% |")
    w("")
    w("Unload orders per game (all, not only in fights): " + "; ".join(
        f"{nm} evacuate {np.mean([g['unl_evac'] for g in R]):.1f}, exit {np.mean([g['unl_exit'] for g in R]):.1f}" for nm, R in (("pros", P), ("bot", B))) + ".")
    w("")
    w("Pros who carry few Missile Defenders per Humvee compensate with TOW? Games with >= 20 s of Humvees fighting and >= 10 min long, split by the game's ratio tertile; TOW done by 10 min (Wilson 95%):")
    w("")
    w("| population | tertile | ratio range | TOW by 10 min |")
    w("|---|---|---|---|")
    for nm, R in (("pros", P), ("pros, top players", [p for p in P if p.get("top")]), ("bot", B)):
        G = []
        for g in R:
            den = sum(f["nh"] * f["s"] for f in g["fights"])
            if den >= 20 and g["dur"] >= 600:
                G.append((sum(f["ratio"] * f["nh"] * f["s"] for f in g["fights"]) / den, g["tow_t"] is not None and g["tow_t"] <= 600))
        r = np.array([a for a, _ in G]); t = np.array([b for _, b in G]); c = np.percentile(r, [33.3, 66.7])
        for lab, m in (("low", r <= c[0]), ("middle", (r > c[0]) & (r <= c[1])), ("high", r > c[1])):
            w(f"| {nm} (n={len(G)}) | {lab} | {r[m].min():.2f}-{r[m].max():.2f} | {pc(int(t[m].sum()), int(m.sum()))} |")
    return NL.join(L)


BEGIN, END = "<!-- reach:begin -->", "<!-- reach:end -->"


def write_block(path: str, text: str):
    """Replace (or add at the end) the marked block of the generated gaps document; tools/pro_gaps.py keeps it when it regenerates the file."""
    old = open(path, encoding="utf-8").read() if os.path.exists(path) else ""
    if BEGIN in old and END in old:
        old = old[:old.index(BEGIN)].rstrip() + NL
    open(path, "w", encoding="utf-8", newline=NL).write(old.rstrip() + NL + NL + BEGIN + NL + text.rstrip() + NL + END + NL)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tags", nargs="+", help="tags pooled for the main tables")
    ap.add_argument("--also", nargs="*", default=[])
    ap.add_argument("--level", default="hard_nocheat_oil")
    ap.add_argument("--expect", type=int, default=180)
    ap.add_argument("--cache", default=os.path.join(PG.CACHE, "reach.json"))
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--markdown")
    ap.add_argument("--fights-pro", help="pro_combat --fights rows (pros)")
    ap.add_argument("--fights-bot", nargs="*", default=[], help="pro_combat --fights rows (bot, one file per host)")
    ap.add_argument("--doc", help="docs/PRO_UNIVERSAL_GAPS.md: write the marked reach/TOW/fight block into it")
    a = ap.parse_args(argv)
    store = json.load(open(a.cache)) if os.path.exists(a.cache) and not a.refresh else {}
    per_tag = {}
    for t in list(a.tags) + list(a.also):
        k = f"{t}|{a.level}"
        if k not in store:
            store[k] = collect(t, a.level)
        per_tag[t] = games(store[k], a.expect)
    os.makedirs(os.path.dirname(a.cache), exist_ok=True)
    json.dump(store, open(a.cache, "w"))
    txt = report(per_tag, PG.load_pros("3oils"), list(a.tags))
    if a.fights_pro and a.fights_bot:
        jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
        txt += NL + NL + fights_report(jl(a.fights_pro), [r for f in a.fights_bot for r in jl(f)])
    txt = "## Matched TOW comparison, War Factory / Humvee reach, fight composition" + NL + NL + txt
    print(txt)
    if a.doc:
        write_block(a.doc, txt)
    if a.markdown:
        open(a.markdown, "w", encoding="utf-8").write(txt + NL)


if __name__ == "__main__":
    main()
