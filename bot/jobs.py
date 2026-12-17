"""Progress of every long job (30 Oct: "use the loading bar... I hate sitting idly without understanding how
much is left or how far we are in").

A job calls update(name, label, done, total, unit) as it goes and finish(name) at the end. bot/progress.py (running
all the time) draws every live job as a bar with its percentage, what is left and when it should end, on the status
line and in the live window (C:\\WarRoomBot\\progress_view.ps1).

1 Nov ("it is alot of noncense that is not cleaned, and it doesnot update"): a job that crashed, was killed or
ended without finish() kept its record for days (online.py writes "iteration 121 of 120: stopped" and returns,
auto_ladder and imitate call finish() only on success). So each record now names its writer (pid, start time, host)
and live() drops it as soon as that process is gone. A record from an older copy of this file (no writer) is dropped
once finished, once no project process that could have written it is left, or once quiet for 3 times its own time per
unit (LEGACY_QUIET at least). A job is STALLED when quiet for 3 times the longest gap between updates it has shown, or
that runs of its type showed (C:\\WarRoomBot\\jobs_pace.json, learned by live()), 3 min at least: the GPU learner goes
quiet for minutes between iterations, a ladder reports every minute. A job whose pace is not known yet is never called
STALLED, only "no update for N min".
"""
from __future__ import annotations

import json
import os
import socket
import sys
import time

try:
    import psutil
except Exception:          # optional: without it every record is judged by the no-writer rules
    psutil = None

# (30 Oct) on hosta the Windows path made a folder literally named "C:\WarRoomBot\jobs" in the working directory
DIR = os.environ.get("WARROOM_JOBS", r"C:\WarRoomBot\jobs" if os.name == "nt"
                     else os.path.join(os.environ.get("WARROOM_TRAINER", os.getcwd()), "jobs"))
STALL_MIN = 180.0          # s: the shortest quiet that counts as STALLED
# s: a record with no writer to ask goes after this much quiet, if its own pace allows no longer: the slowest healthy
# reporter here, the GPU learner, went 18.6 min without an update while waiting for an iteration's first game
# (transport pull_first, gpu_run_c log.jsonl, 31 Oct)
LEGACY_QUIET = 120.0     # 5 Nov: pid-less records (older copies of this file, e.g. a v7 worktree's train_local) stayed 30 min: 4 finished train_* bars with growing ETAs. Live writers carry pid+ctime and are judged by their process, so this only hits record without a writer to ask
PACE = os.path.join(os.path.dirname(DIR), "jobs_pace.json")     # job type -> {run: its longest gap so far (s)}

try:
    HOST = socket.gethostname()
except Exception:
    HOST = ""


def _path(name: str) -> str:
    return os.path.join(DIR, name + ".json")


_LAST: dict = {}
_ME: list = [None, None, ""]


def _me() -> tuple:
    """(pid, start time, job type) of this process: the start time tells a live writer from a new process that got its
    pid; the type is the script or module it runs as (auto_ladder, pc_side, imitate...)."""
    pid = os.getpid()
    if _ME[0] != pid:
        ct = None
        if psutil is not None:
            try:
                ct = round(psutil.Process(pid).create_time(), 2)
            except Exception:
                pass
        main = sys.modules.get("__main__")
        kind = getattr(getattr(main, "__spec__", None), "name", "") or os.path.splitext(os.path.basename(getattr(main, "__file__", "") or ""))[0]
        _ME[:] = [pid, ct, kind.rsplit(".", 1)[-1] or "python"]
    return _ME[0], _ME[1], _ME[2]


def _alive(pid, ct) -> bool | None:
    """Is that process still running? None: can't tell."""
    if psutil is None or pid is None:
        return None
    try:
        p = psutil.Process(int(pid))
        return ct is None or abs(p.create_time() - float(ct)) < 1.0
    except psutil.NoSuchProcess:
        return False
    except Exception:
        return None


def update(name: str, label: str, done: float, total: float, unit: str = "") -> None:
    now = time.time()
    if now - _LAST.get(name, 0) < 1.0 and done < total:
        return                                       # (a job may call this every step: one write a second is enough)
    _LAST[name] = now
    try:
        os.makedirs(DIR, exist_ok=True)
        pid, ct, kind = _me()
        try:
            old = json.load(open(_path(name), encoding="utf-8"))
        except Exception:
            old = None
        new_run = (old is None or old.get("pid") is None or old.get("unit", "") != unit or float(done) < old.get("done0", 0.0)
                   or ((old["pid"], old.get("pid_t")) != (pid, ct) and old.get("host") == HOST
                       and _alive(old["pid"], old.get("pid_t")) is False))
        if new_run:      # a new job, a new phase or a restart: its pace counts from here (a job first seen part-way too)
            started, done0, gap = now, float(done), 0.0
        else:
            started, done0 = old["started"], old.get("done0", 0.0)
            gap = max(old.get("gap", 0.0), now - old.get("t", now))
        rec = {"label": label, "done": float(done), "total": float(total), "unit": unit, "started": started,
               "done0": done0, "t": now, "gap": round(gap, 1), "pid": pid, "pid_t": ct, "host": HOST, "kind": kind}
        tmp = _path(name) + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(rec, f)
        os.replace(tmp, _path(name))
    except Exception:
        pass                                         # progress must never stop a job


def finish(name: str) -> None:
    try:
        os.remove(_path(name))
    except OSError:
        pass


def read_all() -> list[dict]:
    out = []
    try:
        names = sorted(os.listdir(DIR))
    except OSError:
        return out
    for n in names:
        if n.endswith(".json"):
            try:
                r = json.load(open(os.path.join(DIR, n), encoding="utf-8"))
                r["name"] = n[:-5]
                out.append(r)
            except Exception:
                pass
    return out


def pace(r: dict) -> float:
    """Seconds per unit so far (0: none done yet)."""
    made = r["done"] - r.get("done0", 0.0)
    return (r["t"] - r["started"]) / made if made > 0 else 0.0


_PACE: dict = {}
_SAVED: list = [0.0, False]


def _pace_table() -> dict:
    if not _PACE:
        try:
            _PACE.update(json.load(open(PACE, encoding="utf-8")))
        except Exception:
            pass
    return _PACE


def learn(recs: list) -> None:
    """Remember each job type's longest gaps between updates (its last 10 runs): a new run is judged by them at once."""
    tab = _pace_table()
    for r in recs:
        kind, g = r.get("kind"), r.get("gap", 0.0)
        if kind and g > 0:
            runs = tab.setdefault(kind, {})
            run = "%s %s %.0f" % (r.get("name"), r.get("pid"), r.get("started", 0))
            if g > runs.get(run, 0.0):
                if run not in runs and len(runs) >= 10:
                    del runs[next(iter(runs))]        # the oldest run
                runs[run] = g
                _SAVED[1] = True
    if _SAVED[1] and time.time() - _SAVED[0] > 60:
        try:
            with open(PACE + ".tmp", "w", encoding="utf-8") as f:
                json.dump(tab, f)
            os.replace(PACE + ".tmp", PACE)
            _SAVED[:] = [time.time(), False]
        except OSError:
            pass


def typical_gap(kind) -> float:
    """The median of the longest gaps of this job type's recent runs (0: never seen)."""
    gaps = sorted(_pace_table().get(kind, {}).values()) if kind else []
    return gaps[len(gaps) // 2] if gaps else 0.0


def expected_gap(r: dict) -> float:
    """How long this job goes between updates: the longest gap it or its type's runs have shown (its time per unit,
    for a record from an older copy of this file). 0: not known yet."""
    return max(r["gap"] if "gap" in r else pace(r), typical_gap(r.get("kind")))


def stall_after(r: dict) -> float:
    """How long this job may go quiet before it is STALLED."""
    return max(STALL_MIN, 3 * expected_gap(r))


def gone(r: dict, now: float, procs: list | None = None) -> str:
    """Why record r is no longer a running job ('' while it may be). procs: start times of the project's processes
    still running on this machine (None: unknown)."""
    if r.get("pid") is not None and r.get("host") == HOST:
        a = _alive(r["pid"], r.get("pid_t"))
        if a is not None:
            return "" if a else "its process ended"
    # no writer to ask (an older copy of this file, or another machine): judge by the record
    if r["total"] and r["done"] >= r["total"]:
        return "finished"
    if procs is not None and r.get("host", HOST) == HOST and not any(ct <= r["t"] + 2 for ct in procs):
        return "no process that could have written it is running"
    if now - r["t"] > max(LEGACY_QUIET, 3 * pace(r)):
        return "quiet for %d min" % ((now - r["t"]) // 60)
    return ""


def live(now: float | None = None, procs: list | None = None) -> list[dict]:
    """The records of jobs still running. The others are deleted: a job that died, was killed or forgot finish()."""
    now = now or time.time()
    out = []
    for r in read_all():
        try:
            why = gone(r, now, procs)
        except Exception:
            continue                                  # not a record this file wrote: neither shown nor deleted
        if not why:
            out.append(r)
            continue
        p = _path(r["name"])
        try:
            again = json.load(open(p, encoding="utf-8"))
            if again.get("t") == r.get("t") and again.get("pid") == r.get("pid"):    # not rewritten meanwhile
                os.remove(p)
        except Exception:
            pass
    try:
        learn(out)
    except Exception:
        pass
    return out


DOT = " · "


def eta(s: float, now: float) -> str:
    m = int(s // 60)
    return f"{DOT}ETA {time.strftime('%H:%M', time.localtime(now + s))} (~{f'{m // 60} h {m % 60:02d} min' if m >= 60 else f'{m} min' if m else f'{int(s)} s'})"


def render(r: dict, now: float | None = None, host: str = "", bad: str = "") -> str:
    now = now or time.time()
    frac = max(0.0, min(1.0, r["done"] / r["total"])) if r["total"] else 0.0
    el = now - r["started"]
    left = ""
    made = (r["done"] - r.get("done0", 0.0)) / r["total"] if r["total"] else 0.0
    if made > 0 and el > 10 and frac < 1:
        left = eta(el / made * (1 - frac), now)
    quiet, note = now - r["t"], ""
    if quiet > stall_after(r):        # (a job whose pace is not known yet is not called STALLED)
        note = (f"{DOT}STALLED %d min" if expected_gap(r) > 0 else f"{DOT}no update %d min") % int(quiet // 60)
    unit = f" {r['unit']}" if r.get("unit") else ""
    return f"{r['label']}{DOT + host if host else ''}{DOT}{r['done']:,.0f}/{r['total']:,.0f}{unit} ({frac:.0%}){left}{bad}{note}"
