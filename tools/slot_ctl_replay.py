"""Offline replay of bot/slot_ctl.ProgressSlots on logged daemon events (logs/dispatch/daemon_*.jsonl).
The log has attempt (host, secs, t_end) but no game-seconds, so progress is a PROXY: an attempt of `secs` wall seconds is worth median(secs of its
kind)/secs of standard-speed work per wall second (a game slowed 2x by a busy host delivers half).  Per host and window the controller sees the
cumulative proxy, the number of attempts running and wanted=True while the host ran anything.  Prints, per host, the slot trajectory it would
choose next to the real concurrency, and the reasons.   usage: python tools/slot_ctl_replay.py [jsonl ...] [--window 60]"""
import glob
import json
import os
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bot.slot_ctl import ProgressSlots  # noqa: E402


def load(paths):
    ev = []
    for p in paths:
        base = 0.0
        for ln in open(p, encoding="utf-8"):
            try:
                e = json.loads(ln)
            except ValueError:
                continue
            ev.append((os.path.basename(p), e))
    return ev


def replay(paths, window=60.0):
    out = {}
    for p in paths:
        evs = [e for _, e in load([p])]
        att = [e for e in evs if e.get("ev") == "attempt" and e.get("secs") and e.get("ok") and not e.get("backup")]
        caps = {e["host"]: e["caps"].get("game", 64) for e in evs if e.get("ev") == "host_join"}
        med = {}
        for k in {a["kind"] for a in att}:
            med[k] = statistics.median(a["secs"] for a in att if a["kind"] == k)
        for host in sorted({a["host"] for a in att}):
            mine = [(a["t"] - a["secs"], a["t"], med[a["kind"]] / a["secs"]) for a in att if a["host"] == host]
            if not mine:
                continue
            t0, t1 = min(s for s, _, _ in mine), max(e for _, e, _ in mine)
            ctl, cum, cur, rows = ProgressSlots(), 0.0, max(2, int(sum(1 for s, e, _ in mine if s <= t0 + window))), []
            hi = caps.get(host, 64)
            ctl.tick((host, "game"), t0, 0.0, cur, True, cur, 2, hi)
            t = t0
            while t < t1:
                t += window
                run = [(s, e, w) for s, e, w in mine if s < t and e > t - window]
                cum += sum((min(e, t) - max(s, t - window)) * w for s, e, w in run)
                real = sum((min(e, t) - max(s, t - window)) for s, e, w in run) / window
                active = max(1, round(real))
                new, why = ctl.tick((host, "game"), t, cum, min(active, cur), True, cur, 2, hi)
                rows.append((round(t - t0), round(real, 1), cur, new, why))
                cur = new
            out[(os.path.basename(p), host)] = rows
    return out


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    paths = args or sorted(glob.glob(os.path.join(ROOT, "logs", "dispatch", "daemon_*.jsonl")))
    for (name, host), rows in replay(paths).items():
        why = {}
        for r in rows:
            if r[4]:
                why[r[4]] = why.get(r[4], 0) + 1
        print(f"{name} {host}: windows={len(rows)} real-concurrency max={max(r[1] for r in rows)} slots start={rows[0][2]} end={rows[-1][3]} reasons={why}")
