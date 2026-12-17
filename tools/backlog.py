"""Experiment backlog (C:\\WarRoomBot\\util\\backlog.jsonl): pre-approved, pre-registered work the utilisation monitor may start when a resource idles.

    python tools/backlog.py reset ID                 (back to pending: clears job/pid/ref/times, the monitor may start it again)
    python tools/backlog.py attach ID JOBNAME        (status running, job=JOBNAME: the daemon already runs this item under that name; the monitor adopts it)
    python tools/backlog.py add --type gpu_local_short|host_eval|analysis --approved-by WHO --iteration ID [--priority N] --spec JSON|@file
    python tools/backlog.py list [--all] | pause ID | resume ID | remove ID

spec by type (all paths absolute):
  gpu_local_short  {"data": DIR, "out": DIR, "init": PT (optional), "max_minutes": <=20, "recipe": "<imitate train flags>|@file" (optional), "extra": [train_local flags]}
                   -> python tools/train_local.py (its lock, preflight and watchdog apply)
  host_eval        {"argv": [bot.v7_gate arguments], "prio": 0, "weight": 1, "name": "arm"}   -> tools/dispatch_submit.py submit --spec (the one dispatch engine)
  analysis         {"cmd": [argv...], "max_minutes": <=60}                                      -> run on the PC at nice-below-normal, killed at the budget
Only these three types, only with a non-empty approved_by and iteration, and never Modal or real RL (checked here at add time AND again at start time).
Larger priority number starts first.  Item fields: id type spec priority approved_by iteration status(pending|running|done|failed) paused created started ended ref note."""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import sys
import time

WRB = os.environ.get("WARROOM_BOT_DIR", r"C:\WarRoomBot")
UTIL_DIR = os.environ.get("WARROOM_UTIL_DIR", os.path.join(WRB, "util"))
BACKLOG = os.path.join(UTIL_DIR, "backlog.jsonl")
ALLOWED_TYPES = ("gpu_local_short", "host_eval", "analysis")
GPU_MAX_MIN = 20
ANALYSIS_MAX_MIN = 60

# Modal and real RL are never auto-started, whatever the item says.  Matched on every string of the spec (lower-cased).
_FORBIDDEN = re.compile(r"modal|(^|[\\/\s=.\-_])(rl|ppo|upgo|vtrace|reinforce|roll)([\\/\s=.\-_]|$)|start_roll|rl_train|rlpipe|--rl\b")


def _strings(o):
    if isinstance(o, str):
        yield o
    elif isinstance(o, dict):
        for k, v in o.items():
            yield str(k)
            yield from _strings(v)
    elif isinstance(o, (list, tuple)):
        for v in o:
            yield from _strings(v)


def forbidden_reason(item) -> str:
    """'' when the item may be auto-started, else why not.  Pure; used by add, by the monitor, and by the tests."""
    if not isinstance(item, dict):
        return "not an object"
    if item.get("type") not in ALLOWED_TYPES:
        return f"type {item.get('type')!r} is not one of {ALLOWED_TYPES} (Modal / RL / anything else is never auto-started)"
    if not str(item.get("approved_by") or "").strip():
        return "no approved_by"
    if not str(item.get("iteration") or "").strip():
        return "no iteration id"
    spec = item.get("spec")
    if not isinstance(spec, dict) or not spec:
        return "no spec"
    for s in _strings(spec):
        if _FORBIDDEN.search(s.lower()):
            return f"spec mentions Modal/RL ({s[:60]!r})"
    if item["type"] == "gpu_local_short":
        mm = spec.get("max_minutes")
        if not isinstance(mm, (int, float)) or not 0 < mm <= GPU_MAX_MIN:
            return f"gpu_local_short needs max_minutes in (0, {GPU_MAX_MIN}]"
        if not spec.get("data") or not spec.get("out"):
            return "gpu_local_short needs data and out"
    elif item["type"] == "host_eval":
        if not isinstance(spec.get("argv"), list) or not spec["argv"]:
            return "host_eval needs argv (bot.v7_gate arguments)"
    elif item["type"] == "analysis":
        if not isinstance(spec.get("cmd"), list) or not spec["cmd"]:
            return "analysis needs cmd (argv list)"
        mm = spec.get("max_minutes", 30)
        if not isinstance(mm, (int, float)) or not 0 < mm <= ANALYSIS_MAX_MIN:
            return f"analysis max_minutes must be in (0, {ANALYSIS_MAX_MIN}]"
    return ""


def startable(item) -> bool:
    return item.get("status") == "pending" and not item.get("paused") and not forbidden_reason(item)


def resource_of(item) -> str:
    return {"gpu_local_short": "gpu", "host_eval": "host", "analysis": "analysis"}.get(item.get("type"), "")


def pick(items, resource):
    """The startable pending item of that resource with the highest priority (ties: oldest), or None."""
    c = [i for i in items if resource_of(i) == resource and startable(i)]
    c.sort(key=lambda i: (-(i.get("priority") or 0), i.get("created") or 0, i.get("id") or ""))
    return c[0] if c else None


REFILL_STEP, REFILL_MAX = 60, 600


def refill_item(items):
    """The next pre-approved re-benchmark when the host backlog ran dry: the newest finished host_eval that is a fixed-N run, asked for REFILL_STEP more seeds
    under the SAME tag and settings (the gate plays only the seeds the tag does not own: no replayed seed, same protocol).  (spec, approved_by, iteration, note)
    or None: nothing to extend, the source is unapproved, or the tag is at REFILL_MAX.  Pure."""
    done = [i for i in items if i.get("type") == "host_eval" and i.get("status") == "done" and not forbidden_reason({**i, "status": "pending"})]
    done.sort(key=lambda i: i.get("ended") or i.get("created") or 0, reverse=True)
    for it in done:
        argv = list((it.get("spec") or {}).get("argv") or [])
        if "--fixed-n" not in argv or argv.index("--fixed-n") + 1 >= len(argv):
            continue
        k = argv.index("--fixed-n") + 1
        try:
            n = int(argv[k])
        except ValueError:
            continue
        if n + REFILL_STEP > REFILL_MAX:
            continue
        argv[k] = str(n + REFILL_STEP)
        base = re.sub(r"_n\d+$", "", (it["spec"].get("name") or it["id"]))
        spec = {**it["spec"], "argv": argv, "name": f"{base}_n{n + REFILL_STEP}"}
        return spec, it["approved_by"], str(it["iteration"]) + "-refill", f"auto refill of {it['id']}: --fixed-n {n} -> {n + REFILL_STEP}"
    return None


def pending_counts(items) -> dict:
    out = {"gpu": 0, "host": 0, "analysis": 0}
    for i in items:
        if startable(i):
            out[resource_of(i)] += 1
    return out


# ---------------------------------------------------------------------------------------------------------------------------- storage
@contextlib.contextmanager
def _lock():
    os.makedirs(UTIL_DIR, exist_ok=True)
    f = open(os.path.join(UTIL_DIR, "backlog.lock"), "a+")
    try:
        deadline = time.time() + 10
        while True:
            try:
                if os.name == "nt":
                    import msvcrt
                    f.seek(0)
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.time() > deadline:
                    raise
                time.sleep(0.1)
        yield
    finally:
        try:
            if os.name == "nt":
                import msvcrt
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
        f.close()


def load(path=None):
    path = path or BACKLOG
    out = []
    try:
        with open(path, encoding="utf-8") as f:
            for ln in f:
                ln = ln.strip()
                if ln:
                    try:
                        out.append(json.loads(ln))
                    except ValueError:
                        pass
    except OSError:
        pass
    return out


def _write(items, path):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for i in items:
            f.write(json.dumps(i) + "\n")
    os.replace(tmp, path)


def update(fn, path=None):
    """Read-modify-write under the lock.  fn(items) mutates the list in place and may return a value, which update() returns."""
    path = path or BACKLOG
    with _lock():
        items = load(path)
        r = fn(items)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        _write(items, path)
        return r


def set_fields(item_id, path=None, **kw):
    def fn(items):
        for i in items:
            if i.get("id") == item_id:
                i.update(kw)
                return True
        return False
    return update(fn, path)


def add(type_, spec, approved_by, iteration, priority=0, path=None, note=""):
    item = {"id": "", "type": type_, "spec": spec, "priority": priority, "approved_by": approved_by, "iteration": iteration, "status": "pending",
            "paused": False, "created": time.time(), "note": note}
    why = forbidden_reason(item)
    if why:
        raise ValueError(why)

    def fn(items):
        n = 1 + max([int(re.sub(r"\D", "", i.get("id", "0")) or 0) for i in items] + [0])
        item["id"] = f"bl{n:03d}"
        items.append(item)
        return item["id"]
    return update(fn, path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", default=BACKLOG)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("add")
    p.add_argument("--type", required=True, choices=list(ALLOWED_TYPES))
    p.add_argument("--spec", required=True, help="JSON, or @file.json")
    p.add_argument("--approved-by", default="")
    p.add_argument("--iteration", default="")
    p.add_argument("--priority", type=int, default=0)
    p.add_argument("--note", default="")
    p = sub.add_parser("list")
    p.add_argument("--all", action="store_true", help="include done / failed")
    sub.add_parser("reset").add_argument("id")
    p = sub.add_parser("attach")
    p.add_argument("id")
    p.add_argument("job")
    for c in ("pause", "resume", "remove"):
        sub.add_parser(c).add_argument("id")
    a = ap.parse_args(argv)
    if a.cmd == "add":
        raw = a.spec
        if raw.startswith("@"):
            raw = open(raw[1:], encoding="utf-8").read()
        try:
            print(add(a.type, json.loads(raw), a.approved_by, a.iteration, a.priority, a.file, a.note))
        except ValueError as e:
            print("refused:", e)
            return 1
    elif a.cmd == "list":
        for i in load(a.file):
            if not a.all and i.get("status") in ("done", "failed"):
                continue
            flag = "PAUSED " if i.get("paused") else ""
            bad = forbidden_reason(i)
            print(f"{i['id']} {i['type']:16s} {i['status']:8s} {flag}prio {i.get('priority', 0)} it {i.get('iteration')} by {i.get('approved_by') or '-'}"
                  f"{'  NEVER-STARTED: ' + bad if bad else ''}\n    {json.dumps(i['spec'])[:200]}  {i.get('ref') or ''} {i.get('note') or ''}")
    elif a.cmd in ("pause", "resume"):
        if not set_fields(a.id, a.file, paused=(a.cmd == "pause")):
            print("no such item")
            return 1
    elif a.cmd == "reset":
        if not set_fields(a.id, a.file, status="pending", paused=False, job="", ref="", pid=None, pid_ctime=None, started=None, ended=None, requeued=0,
                          note="reset by operator"):
            print("no such item")
            return 1
    elif a.cmd == "attach":
        if not set_fields(a.id, a.file, status="running", job=a.job, ref=a.job, started=time.time(), ended=None, note=f"attached to daemon job {a.job}"):
            print("no such item")
            return 1
    elif a.cmd == "remove":
        def fn(items):
            n = len(items)
            items[:] = [i for i in items if i.get("id") != a.id]
            return n - len(items)
        if not update(fn, a.file):
            print("no such item")
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
