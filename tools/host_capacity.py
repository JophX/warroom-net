#!/usr/bin/env python3
"""How many cores can WE still use on this host?   capacity = cores not used by us or by normal-priority others; idle-class load is free.

    python3 host_capacity.py [--me user] [--dt 2] [--reserve 1] [--json]

Reports nproc, ours, other_normal, other_idle and free_for_us = max(0, nproc - ours - other_normal - reserve), all in cores (CPU seconds per
wall second over --dt seconds, from two samples of /proc/<pid>/task/<tid>/stat; NOT ps %CPU, a lifetime average, and NOT the load average, which counts
runnable idle-class threads that yield to us and says "full" on a host where 100 cores are free).
Classification is per THREAD (a program can set SCHED_IDLE on its main thread only; the threads it started earlier keep their own policy):
    ours          threads of --me (the nice 19 / SCHED_IDLE of our own jobs does not make them 'idle': they are what we are counting)
    other_idle    threads of other users in SCHED_IDLE (policy 5), or at nice >= 19 / SCHED_BATCH-idle-like background
    other_normal  every other thread of other users
Standard library only: the dispatcher sends this file over ssh (bot/dispatch.py SSHRunner.capacity), nothing to deploy."""
import argparse
import json
import os
import time

SCHED_IDLE = 5


def snapshot(proc="/proc", runq=None):
    """{(pid, tid): (uid, policy, nice, ticks)} of every thread now.  A thread that exits while read is left out."""
    out = {}
    try:
        pids = [p for p in os.listdir(proc) if p.isdigit()]
    except OSError:
        return out
    for pid in pids:
        try:
            uid = os.stat(f"{proc}/{pid}").st_uid
            tids = os.listdir(f"{proc}/{pid}/task")
        except OSError:
            continue
        for tid in tids:
            try:
                with open(f"{proc}/{pid}/task/{tid}/stat") as f:
                    s = f.read()
                r = s[s.rindex(")") + 2:].split()      # r[0] = field 3 (state); field n = r[n - 3]
                out[(int(pid), int(tid))] = (uid, int(r[38]), int(r[16]), int(r[11]) + int(r[12]))
                if runq is not None and r[0] == "R":          # (6 Nov) runnable threads per uid: the CPU DEMAND, which the used cores cannot show on a full host
                    runq[uid] = runq.get(uid, 0) + 1
            except (OSError, ValueError, IndexError):
                continue
    return out


def classify(uid, policy, nice, me_uid):
    if uid == me_uid:
        return "ours"
    if policy == SCHED_IDLE or nice >= 19:
        return "other_idle"
    return "other_normal"


def summarize(s1, s2, dt, nproc, me_uid, clk=100, reserve=1.0):
    """Two snapshots dt seconds apart -> the capacity report (cores).  A thread in only one snapshot (started / ended in between) is counted from
    its ticks in s2 if new, and from nothing if gone: both are small against dt."""
    use = {"ours": 0.0, "other_normal": 0.0, "other_idle": 0.0}
    for k, (uid, pol, nice, t2) in s2.items():
        t1 = s1[k][3] if k in s1 else t2
        use[classify(uid, pol, nice, me_uid)] += max(0, t2 - t1) / clk / dt
    free = max(0.0, nproc - use["ours"] - use["other_normal"] - reserve)
    return {"nproc": nproc, "ours": round(use["ours"], 2), "other_normal": round(use["other_normal"], 2),
            "other_idle": round(use["other_idle"], 2), "free_for_us": round(free, 2)}


def measure(me="user", dt=2.0, reserve=1.0, proc="/proc"):
    import pwd
    try:
        nproc = len(os.sched_getaffinity(0))
    except AttributeError:
        nproc = os.cpu_count() or 1
    me_uid = pwd.getpwnam(me).pw_uid
    s1 = snapshot(proc)
    t0 = time.time()
    time.sleep(dt)
    rq = {}
    s2 = snapshot(proc, rq)
    r = summarize(s1, s2, time.time() - t0, nproc, me_uid, os.sysconf("SC_CLK_TCK"), reserve)
    r["ours_runnable"] = rq.get(me_uid, 0)         # hostb 6 Nov: 29.5 cores used, ~60 runnable threads: 2x oversubscribed, games 5x slower per core than hostc
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--me", default="user")
    ap.add_argument("--dt", type=float, default=2.0)
    ap.add_argument("--reserve", type=float, default=1.0)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    r = measure(a.me, a.dt, a.reserve)
    r["host"] = os.uname().nodename.split(".")[0]
    print(json.dumps(r) if a.json else
          f"{r['host']}: nproc {r['nproc']}  ours {r['ours']}  other_normal {r['other_normal']}  other_idle {r['other_idle']}  free_for_us {r['free_for_us']}")
