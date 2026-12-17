"""Adjudication audit (5 Nov): pairs of attempts per seed, false-loss rate, counterfactual rules on the live games' sample traces.
Input: a dir with <host>.txt of res.jsonl dumps ("@@FILE tag/level/res.jsonl" headers) in DIR/res and sample dumps ("@@S tag/level/work/rchonN_x.session.json.samples.jsonl") in DIR/smp.
Usage: python tools/adj_audit.py DIR"""
import sys, os, json, math, collections, re
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from bot.adjudicate import Predictor, trace_from_rows, STEP_S
D = sys.argv[1]
HOSTS = ["hostc", "hostd", "hosta", "hostb"]
GROUP = {"rb_v7ab139_hard": "v7_hard", "rb_v7ab139_hard_c": "v7_hard", "rb_v6tc_hard": "v6_hard", "rb_v6tc_hard_c": "v6_hard", "rb_v7ab139_medium": "v7_med",
         "rb_v7ab139_medium_c": "v7_med", "it09a_hard": "it09a_hard", "it09a_hard_c2": "it09a_hard"}


def wilson(k, n, z=1.96):
    if n == 0: return (0, 1)
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - r) / d, (c + r) / d)


def fmt(k, n):
    lo, hi = wilson(k, n); return f"{k}/{n} = {100*k/max(n,1):.1f}% (Wilson 95% {100*lo:.1f}-{100*hi:.1f}%)"


rows = []
for h in HOSTS:
    f = None
    for l in open(f"{D}/res/{h}.txt", encoding="utf8", errors="replace"):
        l = l.rstrip("\n")
        if l.startswith("@@FILE"): f = l.split()[1]; continue
        if l.startswith("{"):
            try: r = json.loads(l)
            except ValueError: continue
            t = f.split("/")[0]
            if t in GROUP: r.update(_host=h, _tag=t, _lvl=f.split("/")[1]); rows.append(r)
smp = {}
for h in HOSTS:
    f = None; buf = []
    def flush():
        if f:
            m = re.match(r"(\w+)/(\w+)/work/rc[a-z]+on(\d+)_", f); smp[(h, m.group(1), int(m.group(3)))] = [json.loads(x) for x in buf if x.startswith("{")]
    for l in open(f"{D}/smp/{h}.txt", encoding="utf8", errors="replace"):
        l = l.rstrip("\n")
        if l.startswith("@@S"): flush(); f = l.split()[1]; buf = []
        else: buf.append(l)
    flush()
by = collections.defaultdict(dict)
for r in rows: by[(GROUP[r["_tag"]], r["game"])].setdefault(json.dumps(r, sort_keys=True), r)
def res(r):
    if r["adjudicated"] == "decided": return "ADJ-W" if r["won"] else "ADJ-L"
    return "STALE" if r["adjudicated"] else ("W" if r["won"] else ("L" if r["won"] is False else "T"))
out = []
P = out.append
# ---- Q1
seeds = {k: list(d.values()) for k, d in by.items()}
multi = {k: v for k, v in seeds.items() if len(v) > 1}
ign = {"_host", "_tag", "_lvl"}
div = []; ident = 0
for k, v in multi.items():
    same = all({a: b for a, b in v[0].items() if a not in ign} == {a: b for a, b in x.items() if a not in ign} for x in v[1:])
    if same: ident += 1
    else: div.append(k)
P(f"Q1 seeds with >= 2 distinct rows: {len(multi)}; all rows identical (minus host/tag): {ident}; diverged: {len(div)} {div}")
flip = [k for k in div if len({(r['won'] is True) for r in multi[k]}) > 1]
P(f"Q1 seeds whose win/not-win outcome differs: {len(flip)} {flip}  -> {fmt(len(flip), len(multi))}")
for k in div: P("   " + str(k) + " " + str([(r['_tag'], r['_host'], res(r), r['frames']) for r in multi[k]]))
# ---- Q2 false loss
dl = [(k, r) for k, v in seeds.items() for r in v if r["adjudicated"] == "decided" and not r["won"]]
dls = {k for k, r in dl}
paired = [(k, r) for k, r in dl if any(not x["adjudicated"] for x in seeds[k])]
bad = [(k, r) for k, r in paired if any(x["won"] is True for x in seeds[k] if not x["adjudicated"])]
P(f"Q2a decided-loss rows {len(dl)}, seeds {len(dls)}; seeds with a played-out sibling: {len({k for k,r in paired})}; of them played-out won: {len({k for k,r in bad})}")
au = [(k, r) for k, v in seeds.items() for r in v if r["adj_audit"]]
wl = [(k, r) for k, r in au if r.get("adj_would") and not r["adj_would"]["won"]]
winl = [(k, r) for k, r in wl if r["won"] is True]
P(f"Q2b audit games {len(au)}; rule would have called a loss in {len(wl)}; of those actual: " + str(collections.Counter(res(r) for k, r in wl)) + f"; false: {fmt(len(winl), len(wl))}")
nw = [(k, r) for k, r in au if not r.get("adj_would")]
P(f"   audit games where rule never fired: {len(nw)}: " + str(collections.Counter(res(r) for k, r in nw)))
# combined Q2 estimate: independent evidence = paired decided-loss seeds + audit would-loss games (distinct seeds)
ev = {k for k, r in paired} | {k for k, r in wl}
evbad = {k for k, r in bad} | {k for k, r in winl}
P(f"Q2c combined (decided-loss seeds with outcome evidence + audit would-loss): {fmt(len(evbad), len(ev))}")
# ---- Q3 counterfactual rule on traces of played-out and adjudicated games
pred = Predictor()
def trace(r):
    s = smp.get((r["_host"], r["_tag"], r["game"]))
    if not s: return None
    t = trace_from_rows(s)
    if not t: return None
    end = r["adj_t"] if r["adjudicated"] else r["length_s"]
    return t if abs(t[-1][0] - end) <= 31 else None
def first_call(ps, ts, p_lo, W, tmin, k_mode=False):
    n = int(math.ceil(W / STEP_S)) + 1
    for i in range(len(ps)):
        if ts[i] < tmin: continue
        lo = max(0, i - n + 1)
        if ts[i] - ts[lo] < W - 1e-6: continue
        if all(p < p_lo for p in ps[lo:i + 1]): return ts[i], ps[i]
    return None
games = []
for k, v in seeds.items():
    for r in v:
        t = trace(r)
        if t is None: continue
        lvl = "medium" if "med" in k[0] else "hard"
        ps = [pred.p(t, i, lvl) for i in range(len(t))]
        games.append((k, r, [x[0] for x in t], ps))
P(f"Q3 games with matching sample trace: {len(games)} of {sum(len(v) for v in seeds.values())} rows")
played = [g for g in games if not g[1]["adjudicated"]]
P(f"   played-out games with trace: {len(played)} (incl. {sum(1 for g in played if g[1]['adj_audit'])} audit)")
rows_t = []
for (p_lo, W, tmin) in [(0.01, 60, 300), (0.01, 120, 300), (0.01, 240, 300), (0.01, 480, 300), (0.005, 60, 300), (0.005, 120, 300), (0.002, 60, 300), (0.01, 60, 600), (0.01, 120, 600), (0.02, 60, 300), (0.05, 60, 300), (0.1, 60, 300)]:
    called = [(g, first_call(g[3], g[2], p_lo, W, tmin)) for g in played]
    called = [(g, c) for g, c in called if c]
    fl = [(g, c) for g, c in called if g[1]["won"] is True]
    sav = sum((g[1]["length_s"] - c[0]) for g, c in called) / 60
    # adjudicated games: the rule firing time on the trace to the kill (None if not yet fired = would need to play on)
    adjc = [(g, first_call(g[3], g[2], p_lo, W, tmin)) for g in games if g[1]["adjudicated"]]
    fired = [(g, c) for g, c in adjc if c]
    rows_t.append((p_lo, W, tmin, len(played), len(called), len(fl), sav, len(adjc), len(fired)))
    P(f"   rule p<{p_lo} W={W}s t>={tmin}s: on played-out games {len(called)} calls, {len(fl)} false (actual win); minutes saved on those {sav:.0f}; adjudicated games: {len(fired)}/{len(adjc)} already satisfy this by their kill time")
print("\n".join(out))
