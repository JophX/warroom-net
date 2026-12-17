"""Morning utilisation report from util/util.jsonl + util/events.jsonl.

    python tools/util_report.py --since 22:00 [--until HH:MM]      (HH:MM = the latest such time in the past; or 'YYYY-MM-DD HH:MM')
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import util_monitor as UM  # noqa: E402


def parse_when(txt, now=None):
    now = now or time.time()
    if len(txt) > 5:
        return time.mktime(time.strptime(txt, "%Y-%m-%d %H:%M"))
    h, m = [int(x) for x in txt.split(":")]
    lt = time.localtime(now)
    t = time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday, h, m, 0, 0, 0, -1))
    return t - 86400 if t > now else t


def load(path, t0, t1):
    out = []
    try:
        for ln in open(path, encoding="utf-8"):
            try:
                r = json.loads(ln)
            except ValueError:
                continue
            if t0 <= r.get("t", 0) <= t1:
                out.append(r)
    except OSError:
        pass
    return out


def report(samples, events, t0, t1) -> str:
    L = [f"Utilisation report {time.strftime('%Y-%m-%d %H:%M', time.localtime(t0))} -> {time.strftime('%Y-%m-%d %H:%M', time.localtime(t1))}"]
    n = len(samples)
    if not n:
        return "\n".join(L + ["no samples in this window (monitor not running?)"])
    span_min = (samples[-1]["t"] - samples[0]["t"]) / 60 + 1
    L.append(f"samples {n} (~{span_min:.0f} min covered, {max(0, span_min - n):.0f} min missing)")
    g = [s["gpu"] for s in samples if s.get("gpu") is not None]
    tr = [s for s in samples if s.get("train") and s.get("gpu") is not None]
    L.append(f"GPU busy (mean util, all minutes) {sum(g) / max(len(g), 1):.1f}%   minutes with a training job {len(tr)}   "
             f"mean GPU util while training {sum(s['gpu'] for s in tr) / max(len(tr), 1):.1f}%" if tr else
             f"GPU busy (mean util, all minutes) {sum(g) / max(len(g), 1):.1f}%   no training job in the window")
    o = u = 0.0
    per = collections.defaultdict(lambda: [0.0, 0.0])
    for s in samples:
        for h, r in (s.get("hosts") or {}).items():
            if r.get("ok"):
                per[h][0] += r.get("ours", 0)
                per[h][1] += r.get("usable", 0)
        so, su = UM.host_totals(s)
        o, u = o + so, u + su
    L.append(f"host slot utilisation {100 * o / max(u, 1e-9):.1f}% (our slots / usable)   " + "  ".join(f"{h} {100 * a / max(b, 1e-9):.0f}%" for h, (a, b) in sorted(per.items())))
    cs = collections.Counter(c for s in samples for c in UM.causes(s))
    L.append("idle / underused minutes by cause:")
    L += [f"  {v:5d}  {k}" for k, v in cs.most_common()] or ["  none"]
    al = [e for e in events if e.get("ev") == "RAISE"]
    L.append(f"alarms fired {len(al)}: " + ", ".join(f"{k} x{v}" for k, v in collections.Counter(e["name"] for e in al).items()))
    L += [f"  {time.strftime('%H:%M', time.localtime(e['t']))} {e['name']}: {e['text'][:150]}" for e in al[:20]]
    bs = [e for e in events if e.get("ev") == "BACKLOG-START"]
    be = {e["id"]: e["status"] for e in events if e.get("ev") == "BACKLOG-END"}
    L.append(f"backlog items run {len(bs)}: " + ", ".join(f"{e['id']}({e['type']}, it {e.get('iteration')}) -> {be.get(e['id'], 'running')}" for e in bs))
    stamps = sorted({s["newest_result_t"] for s in samples if s.get("newest_result_t")})
    last = stamps[-1] if stamps else 0
    nres = len([x for x in stamps if x >= t0])
    L.append(f"results produced: {nres} distinct result-file updates in the window; newest {time.strftime('%H:%M', time.localtime(last)) if last else 'none'}")
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--since", required=True)
    ap.add_argument("--until", default="")
    a = ap.parse_args(argv)
    t0 = parse_when(a.since)
    t1 = parse_when(a.until) if a.until else time.time()
    print(report(load(UM.SAMPLES, t0, t1), load(UM.EVENTS, t0, t1), t0, t1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
