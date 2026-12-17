"""One file to many hosts at once (system 3, docs/RL_PIPELINE.md): the learner's versioned checkpoints and the gate's models/tools.

    push(hosts, local, dest, after="...")  ->  {host: {"ok", "skipped", "s", "bytes", "err"}}

* in parallel: one thread per host (a slow host delays nobody);
* skip when the host already has the bytes: the md5 of dest there equals the local md5 (content addressing: name files by md5 and a
  second push of the same weights, or a second job pushing the same model, costs one small ssh call);
* safe: the bytes go to dest.part.<pid>.<thread>, are md5-checked on the host, then renamed over dest (atomic on one file system), so a
  reader never sees half a file; `after` (a shell snippet, e.g. writing a LATEST pointer) runs in the same ssh call, after the rename;
* a lock per (host, dest), not one global lock: v7_gate's PUSH_LOCK made every job's push wait for every other job's (a second job
  waited 80 s for the first one's), while two pushes to different destinations never conflict and two to the same one must not overlap.
"""
from __future__ import annotations

import hashlib
import os
import shlex
import subprocess
import threading
import time

_LOCKS: dict = {}
_LOCKS_GUARD = threading.Lock()
_MD5: dict = {}


def key_lock(key) -> threading.Lock:
    """The process-wide lock of one destination (any hashable key)."""
    with _LOCKS_GUARD:
        lk = _LOCKS.get(key)
        if lk is None:
            lk = _LOCKS[key] = threading.Lock()
        return lk


def md5_file(path: str) -> str:
    st = os.stat(path)
    k = (os.path.abspath(path), st.st_size, st.st_mtime_ns)
    if k not in _MD5:
        h = hashlib.md5()
        with open(path, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
        _MD5[k] = h.hexdigest()
    return _MD5[k]


def ssh_argv(host: str, cmd: str, user: str = "user", domain: str = ".example.org") -> list:
    return ["ssh", "-x", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=15", f"{user}@{host}{domain}", cmd]


def _run(argv, stdin=None, timeout=900) -> tuple[int, str]:
    try:
        p = subprocess.run(argv, stdin=stdin if stdin is not None else subprocess.DEVNULL, capture_output=True, timeout=timeout)
        return p.returncode, (p.stdout + p.stderr).decode("utf-8", "replace")
    except subprocess.TimeoutExpired:
        return 255, "timeout"
    except OSError as e:
        return 255, f"spawn failed: {e}"


# (5 Nov) the PC's upload cap, shared by every push thread: 4 hosts x 36 MB pushed at once filled the uplink for 32-80 s each minute and
# both burst disconnects of every host's ssh sessions fell in a publish. 0 = no cap (the old behaviour, bit for bit the same bytes either way)
_RATE = {"bps": 0.0, "t": 0.0}
_RATE_LOCK = threading.Lock()


def set_rate(mb_per_s: float) -> None:
    """The cap in MB/s (2**20 bytes) over all pushes of this process; 0 = none."""
    with _RATE_LOCK:
        _RATE["bps"], _RATE["t"] = max(0.0, float(mb_per_s)) * 2 ** 20, 0.0


def _take(n: int) -> None:
    """Wait until n more bytes may leave under the cap (a shared virtual clock: each chunk is scheduled after the previous one)."""
    with _RATE_LOCK:
        bps = _RATE["bps"]
        if bps <= 0:
            return
        start = max(time.time(), _RATE["t"])
        _RATE["t"] = start + n / bps
    d = start - time.time()
    if d > 0:
        time.sleep(d)


def _run_paced(argv, path: str, timeout: float = 900) -> tuple[int, str]:
    """_run with the file fed to the command's stdin in 256 kB chunks under the shared cap."""
    try:
        p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except OSError as e:
        return 255, f"spawn failed: {e}"
    got = {}

    def rd(k, f):
        got[k] = f.read()
    ts = [threading.Thread(target=rd, args=("o", p.stdout), daemon=True), threading.Thread(target=rd, args=("e", p.stderr), daemon=True)]
    for t in ts:
        t.start()
    t0, why = time.time(), ""
    try:
        with open(path, "rb") as f:
            for b in iter(lambda: f.read(1 << 18), b""):
                _take(len(b))
                if time.time() - t0 > timeout:
                    raise TimeoutError
                p.stdin.write(b)
        p.stdin.close()
        p.wait(timeout=max(10.0, timeout - (time.time() - t0)))
    except (OSError, TimeoutError, subprocess.TimeoutExpired) as e:
        why = f"{type(e).__name__}"
        try:
            p.kill()
        except OSError:
            pass
        p.wait()
    for t in ts:
        t.join(10)
    out = (got.get("o", b"") + got.get("e", b"")).decode("utf-8", "replace")
    return (p.returncode if not why else 255), (out if not why else f"{why} {out}")


# (6 Nov, data budget) delta publish, lossless: consecutive versions' files have the same length and layout (torch.save of the same
# tensors), so new = old XOR delta; the delta's four byte lanes are stored apart and lzma'd: 0.40 of the file (measured, 36.3 MB ->
# 14.5 MB; 8 s on the PC, 0.3 s on a host with stdlib python3). The host rebuilds the file and checks its md5 like a full push; a host
# without the base (or any failure) gets the full file. The ledger counts what was sent.
_UNPACK = ("import sys,lzma\n"
           "b=open(sys.argv[1],'rb').read();d=lzma.decompress(sys.stdin.buffer.read());n=len(b);assert len(d)==n\n"
           "q=n//4;u=bytearray(n)\n"
           "for k in range(4):u[k:q*4:4]=d[k*q:(k+1)*q]\n"
           "u[4*q:]=d[4*q:]\n"
           "open(sys.argv[2],'wb').write((int.from_bytes(b,'little')^int.from_bytes(u,'little')).to_bytes(n,'little'))\n")
_DELTAS: dict = {}


def delta_file(base: str, new: str):
    """Path of the lzma'd lane-split XOR of new against base (cached beside new), None when the files differ in length."""
    import lzma
    out = new + ".d." + md5_file(base)[:12]
    if os.path.isfile(out):
        return out
    a, b = open(base, "rb").read(), open(new, "rb").read()
    if len(a) != len(b) or not a:
        return None
    n = len(a)
    x = (int.from_bytes(a, "little") ^ int.from_bytes(b, "little")).to_bytes(n, "little")
    q = n // 4
    sh = bytearray(n)
    for k in range(4):
        sh[k * q:(k + 1) * q] = x[k:q * 4:4]
    sh[4 * q:] = x[4 * q:]
    with open(out + ".tmp", "wb") as f:
        f.write(lzma.compress(bytes(sh), preset=1))
    os.replace(out + ".tmp", out)
    for f in os.listdir(os.path.dirname(out) or "."):          # old deltas are of no use after the next publish
        fp = os.path.join(os.path.dirname(out) or ".", f)
        if ".pt.d." in f and fp != out and time.time() - os.path.getmtime(fp) > 3600:
            try:
                os.remove(fp)
            except OSError:
                pass
    return out


def _count(n: int) -> None:
    try:
        from bot import netbudget
        netbudget.add("publish", up=n)           # the daily byte budget's ledger (bot/netbudget.py)
    except Exception:
        pass


def _push_delta(host, local, dest, md5, tail, argv_of, timeout, base, q, tmp) -> bool:
    """Try the delta push (base = (local base file, its path on the host)); True when dest is in place and md5-checked there."""
    try:
        blocal, bdest = base
        bmd5 = md5_file(blocal)
        rc, out = _run(argv_of(host, f"[ \"$(md5sum {q(bdest)} 2>/dev/null | cut -c1-32)\" = {bmd5} ] && echo BASE_OK || echo NO_BASE"), timeout=120)
        if rc != 0 or "BASE_OK" not in out:
            return False
        dfile = _DELTAS.get((local, blocal)) or delta_file(blocal, local)
        if not dfile:
            return False
        _DELTAS[(local, blocal)] = dfile
        script = (f"python3 -c {q(_UNPACK)} {q(bdest)} {q(tmp)} && [ \"$(md5sum {q(tmp)} | cut -c1-32)\" = {md5} ] "
                  f"&& mv -f {q(tmp)} {q(dest)}{tail} && echo PUSH_OK || {{ rm -f {q(tmp)}; echo PUSH_FAIL; exit 1; }}")
        if _RATE["bps"] > 0:
            rc, out = _run_paced(argv_of(host, script), dfile, timeout=timeout)
        else:
            with open(dfile, "rb") as f:
                rc, out = _run(argv_of(host, script), stdin=f, timeout=timeout)
        return rc == 0 and "PUSH_OK" in out
    except Exception:
        return False


def push_one(host: str, local: str, dest: str, md5: str, after: str = "", argv_of=ssh_argv, timeout: float = 900, base=None) -> dict:
    """push() for one host, under that destination's lock."""
    t0 = time.time()
    q = shlex.quote
    tmp = f"{dest}.part.{os.getpid()}.{threading.get_ident()}"
    tail = f" && {{ {after}; }}" if after else ""
    with key_lock((host, dest)):
        check = (f"if [ \"$(md5sum {q(dest)} 2>/dev/null | cut -c1-32)\" = {md5} ]; then {{ {after or 'true'}; }} && echo HAVE_OK; "
                 f"else echo NEED; fi")
        rc, out = _run(argv_of(host, check), timeout=120)
        if rc == 0 and "HAVE_OK" in out:
            return {"ok": True, "skipped": True, "s": round(time.time() - t0, 2), "bytes": 0, "err": ""}
        if base is not None and _push_delta(host, local, dest, md5, tail, argv_of, timeout, base, q, tmp):
            sz = os.path.getsize(_DELTAS[(local, base[0])])
            _count(sz)
            return {"ok": True, "skipped": False, "s": round(time.time() - t0, 2), "bytes": sz, "err": "", "delta": True}
        script = (f"mkdir -p {q(os.path.dirname(dest) or '.')} && cat > {q(tmp)} && [ \"$(md5sum {q(tmp)} | cut -c1-32)\" = {md5} ] "
                  f"&& mv -f {q(tmp)} {q(dest)}{tail} && echo PUSH_OK || {{ rm -f {q(tmp)}; echo PUSH_FAIL; exit 1; }}")
        if _RATE["bps"] > 0:
            rc, out = _run_paced(argv_of(host, script), local, timeout=timeout)
        else:
            with open(local, "rb") as f:
                rc, out = _run(argv_of(host, script), stdin=f, timeout=timeout)
        ok = rc == 0 and "PUSH_OK" in out
        try:
            from bot import netbudget
            netbudget.add("publish", up=os.path.getsize(local) if ok else 0)     # the daily byte budget's ledger (bot/netbudget.py)
        except Exception:
            pass
        return {"ok": ok, "skipped": False, "s": round(time.time() - t0, 2), "bytes": os.path.getsize(local) if ok else 0,
                "err": "" if ok else f"rc={rc} {out[-200:]}"}


def push(hosts, local: str, dest: str, after=None, argv_of=ssh_argv, timeout: float = 900, retries: int = 2, base=None) -> dict:
    """local -> dest on every host in parallel (see the module docstring). after: a shell snippet, or f(host) -> snippet."""
    md5 = md5_file(local)
    res: dict = {}

    def one(h):
        aft = after(h) if callable(after) else (after or "")
        for k in range(retries + 1):
            r = push_one(h, local, dest, md5, aft, argv_of, timeout, base(h) if callable(base) else base)
            if r["ok"]:
                break
            time.sleep(2 * (k + 1))
        r["md5"] = md5
        res[h] = r
    ts = [threading.Thread(target=one, args=(h,), daemon=True) for h in hosts]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return res
