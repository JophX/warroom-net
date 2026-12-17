"""ONE learner on the PC, ever: C:\\WarRoomBot\\gpu_train.lock, taken INSIDE every learner entry point, on any device.

The rule stands. The class fix of 4 Nov extends it: the real conflict is the commit charge, not only the GPU, so
CPU learners count too. The entry points are bot.imitate train, bot.impala, bot.online train (the RL learner and its gpu_learner),
and tools/train_local.py. A second learner waits (wait_s) or refuses (SystemExit), whatever started it.

    from bot import learner_lock
    lk = learner_lock.acquire("bot.impala", out=run_dir, wait_s=0)      # released at exit, or lk.release()

- Atomic. The lock file is created with O_CREAT | O_EXCL, so of two learners starting at once exactly one wins.
- Alive. The holder must be a live process with the recorded pid AND its create time (a reused pid is not the holder).
- Stale. A dead holder's lock is removed under a break file that is itself O_EXCL, so two breakers never both win. A corrupt or
  empty file older than 10 s is stale too; a younger one is a writer mid-write.
- Inherited. A lock held by an ancestor (train_local holds it for the learner it launches) or by this same process (online.train,
  then its GpuLearner) is accepted, and not released by the inheritor.
- Only where it applies. With no folder for the lock (a Linux host: its learners are not on the PC), acquire is a no-op.
- The record is {"pid", "ctime", "out", "who", "t"}. train_local's readers and the other workers' tools read pid and out.
"""
from __future__ import annotations

import atexit
import json
import os
import time

WRB = os.environ.get("WARROOM_BOT_DIR", r"C:\WarRoomBot")


def lock_path() -> str:
    return os.environ.get("WARROOM_LEARNER_LOCK") or os.path.join(WRB, "gpu_train.lock")


def _ctime(pid: int):
    try:
        import psutil
        return psutil.Process(pid).create_time()
    except Exception:
        return None


def alive(rec: dict) -> bool:
    """The recorded holder is a live process with that pid and that create time (2 s tolerance: the float round trip)."""
    try:
        c = _ctime(int(rec["pid"]))
        return c is not None and abs(c - float(rec["ctime"])) < 2.0
    except (KeyError, TypeError, ValueError):
        return False


def read(path: str | None = None):
    """(record or None, age_s). None for a missing, empty or corrupt file."""
    path = path or lock_path()
    try:
        age = time.time() - os.path.getmtime(path)
        with open(path) as f:
            return json.load(f), age
    except FileNotFoundError:
        return None, None
    except (OSError, ValueError):
        try:
            return None, time.time() - os.path.getmtime(path)
        except OSError:
            return None, None


def _ancestors() -> set:
    try:
        import psutil
        return {p.pid for p in psutil.Process().parents()}
    except Exception:
        return set()


class Holder:
    def __init__(self, path: str, owned: bool, inherited: bool = False, skipped: bool = False, rec: dict | None = None):
        self.path, self.owned, self.inherited, self.skipped, self.rec = path, owned, inherited, skipped, rec or {}

    def release(self) -> None:
        if not self.owned:
            return
        rec, _ = read(self.path)
        if rec is not None and rec.get("pid") == os.getpid() and abs(float(rec.get("ctime", 0)) - float(self.rec.get("ctime", 0))) < 2.0:
            try:
                os.remove(self.path)
            except OSError:
                pass
        self.owned = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()


def _break_stale(path: str, seen: dict | None) -> None:
    """Remove a stale lock: only under the break file (O_EXCL), and only when the lock still holds what was seen as stale."""
    brk = path + ".break"
    try:
        fd = os.open(brk, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        try:
            if time.time() - os.path.getmtime(brk) > 30:    # a breaker that died in between
                os.remove(brk)
        except OSError:
            pass
        return
    try:
        os.close(fd)
        now, _ = read(path)
        if (now is None and seen is None) or (now is not None and seen is not None and now.get("pid") == seen.get("pid")
                                              and now.get("ctime") == seen.get("ctime")):
            try:
                os.remove(path)
            except OSError:
                pass
    finally:
        try:
            os.remove(brk)
        except OSError:
            pass


def acquire(who: str, out: str = "", wait_s: float = 0.0, poll_s: float = 5.0, log=None) -> Holder:
    """Take the learner lock, wait at most wait_s for a live holder to end, or raise SystemExit naming the holder."""
    path = lock_path()
    if not os.path.isdir(os.path.dirname(path) or "."):
        return Holder(path, owned=False, skipped=True)
    t_end = time.time() + max(0.0, wait_s)
    said = False
    while True:
        rec = {"pid": os.getpid(), "ctime": _ctime(os.getpid()), "out": out, "who": who, "t": round(time.time(), 1)}
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            fd = None
        if fd is not None:
            with os.fdopen(fd, "w") as f:
                json.dump(rec, f)
            h = Holder(path, owned=True, rec=rec)
            atexit.register(h.release)
            return h
        cur, age = read(path)
        if cur is None:
            if age is not None and age < 10.0:              # a writer between its create and its write
                time.sleep(0.2)
                continue
            _break_stale(path, None)
            continue
        if not alive(cur):
            _break_stale(path, cur)
            continue
        if int(cur["pid"]) == os.getpid() or int(cur["pid"]) in _ancestors():    # this process already (online.train, then its
            return Holder(path, owned=False, inherited=True, rec=cur)             # GpuLearner), or its launcher (train_local)
        if time.time() >= t_end:
            msg = (f"{who}: another learner holds {path} (pid {cur.get('pid')}, {cur.get('who') or '?'}, {cur.get('out') or '?'}): "
                   f"one learner on the PC, ever (bot/learner_lock.py)")
            if os.environ.get("PYTEST_CURRENT_TEST"):        # a test that would be a second learner on the PC is skipped, not failed
                import pytest
                pytest.skip(msg)
            raise SystemExit(msg)
        if log and not said:
            log(f"{who}: waiting for the learner lock held by pid {cur.get('pid')} ({cur.get('who') or '?'}, {cur.get('out') or '?'}), "
                f"at most {t_end - time.time():.0f} s")
            said = True
        time.sleep(min(poll_s, max(0.05, t_end - time.time())))
