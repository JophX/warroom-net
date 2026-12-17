"""Gate for heavy jobs on the 16 GB PC (5 Nov: two full suites plus a dispatch test run beside the it09c training left 4.6 GB free, paging
reached 51k pages/s and GPU-UNDERUSED fired).  A full `pytest -q bot tests tools` counts as a heavy job.

  python tools/pc_heavy.py suite [--wait-min 20] [-- pytest args]   run the full suite only when no training holds the learner lock
                                                                    and no other full suite runs; else wait (at most --wait-min), then
                                                                    give up with exit 3 and say to run the affected test files only
  python tools/pc_heavy.py status                                   who holds what

Rules it enforces: (1) a training holds C:\WarRoomBot\gpu_train.lock (bot/learner_lock.py): wait up to 20 min or run only the affected
files; (2) never two full suites at once (suite.lock next to the learner lock: pid + create time, a dead owner is dropped).
Both workers call this instead of running the full suite by hand."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bot import learner_lock as LL  # noqa: E402


def suite_lock_path() -> str:
    return os.path.join(os.path.dirname(LL.lock_path()), "suite.lock")


def training_holder():
    """the live record of the training holding the learner lock, else None"""
    rec, _ = LL.read()
    return rec if rec and LL.alive(rec) else None


def suite_holder(path: str | None = None):
    path = path or suite_lock_path()
    try:
        with open(path) as f:
            rec = json.load(f)
    except (OSError, ValueError):
        return None
    return rec if LL.alive(rec) else None


def take_suite_lock(path: str | None = None) -> bool:
    """True if this process now owns the one-full-suite lock (O_EXCL; a dead owner's file is replaced)."""
    path = path or suite_lock_path()
    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            if suite_holder(path):
                return False
            try:
                os.remove(path)
            except OSError:
                pass
            continue
        with os.fdopen(fd, "w") as f:
            json.dump({"pid": os.getpid(), "ctime": LL._ctime(os.getpid()), "what": "full suite"}, f)
        return True
    return False


def release_suite_lock(path: str | None = None) -> None:
    path = path or suite_lock_path()
    rec = suite_holder(path)
    if rec and rec.get("pid") == os.getpid():
        try:
            os.remove(path)
        except OSError:
            pass


def wait_until_free(wait_s: float, poll_s: float = 15.0, log=print, lock_path: str | None = None) -> str | None:
    """None once no training and no other full suite is running and this process owns the suite lock; else why not (after wait_s)."""
    end = time.time() + wait_s
    why = None
    while True:
        t = training_holder()
        if t:
            why = f"a training holds the learner lock (pid {t.get('pid')}, out {t.get('out')})"
        elif not take_suite_lock(lock_path):
            why = f"another full suite runs (pid {(suite_holder(lock_path) or {}).get('pid')})"
        else:
            return None
        if time.time() >= end:
            return why
        log(f"pc_heavy: {why}; waiting")
        time.sleep(min(poll_s, max(0.0, end - time.time())))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["suite", "status"])
    ap.add_argument("--wait-min", type=float, default=20.0, help="at most this long for the lock to free (default and maximum 20)")
    ap.add_argument("pytest_args", nargs="*", help="after --: replaces the default `-q bot tests tools`")
    a = ap.parse_args(argv)
    if a.cmd == "status":
        print("training:", training_holder(), "| full suite:", suite_holder())
        return 0
    why = wait_until_free(min(a.wait_min, 20.0) * 60.0)
    if why:
        print(f"pc_heavy: not running the full suite: {why}. Run only the affected test files (python -m pytest -q <files>), or retry later.")
        return 3
    try:
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        return subprocess.call([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", *(a.pytest_args or ["-q", "bot", "tests", "tools"])], cwd=ROOT, env=env)
    finally:
        release_suite_lock()


if __name__ == "__main__":
    sys.exit(main())
