"""PC side of the fast transport (remote2): per-game pull while the games are still playing, tape recorded as each game arrives,
weights pushed resumably with an atomic rename. Used by bot.online when --fast-transport is given.

  push_weights(a, it, ck) -> ck as the actor will see it (fp16-rounded when --weights-fp16), already on hosta as now_<it>.pt
  Session(a, it, learner).start() ... .wait() -> (results, local dir); games' tapes are in bot.gpu_learner.PRE when wait() returns
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import subprocess
import threading
import time
import traceback
from concurrent.futures import ProcessPoolExecutor

import torch

SSH = ["ssh", "-x", "-o", "ServerAliveInterval=20", "-o", "ServerAliveCountMax=6", "-o", "Compression=no"]
POOL = None
TIMES: dict = {}      # stage -> seconds, last values (the dry run prints them)


def _ssh(a, cmd: str, timeout: float = 60) -> subprocess.CompletedProcess:
    return subprocess.run(SSH + [a.remote, cmd], capture_output=True, timeout=timeout, stdin=subprocess.DEVNULL)


# ------------------------------------------------------------------ weights

def quantize(ck: dict, fp16: bool) -> tuple[dict, dict]:
    """(what is sent, what the actor will hold = the PC's 'played with' weights). fp16: the floating tensors rounded to half;
    the half->float round trip is exact, so the PC replays with exactly the numbers the actor plays with."""
    def q(sd):
        return {k: (v.detach().cpu().half() if fp16 and v.is_floating_point() else v.detach().cpu()) for k, v in sd.items()}

    def back(sd):
        return {k: (v.float() if v.dtype == torch.float16 else v) for k, v in sd.items()}
    send = {"cfg": ck["cfg"], "state": q(ck["state"]), "iter": ck.get("iter")}
    seen = {"cfg": ck["cfg"], "state": back(send["state"]), "iter": ck.get("iter")}
    if "value" in ck:
        send["value"] = q(ck["value"])
        seen["value"] = back(send["value"])
    return send, seen


def _push_file(a, local: str, remote: str, tries: int = 6) -> None:
    """Resumable: the remote .part's size says where to go on; sha256 checked on hosta; mv = atomic rename."""
    with open(local, "rb") as f:
        data = f.read()
    want = hashlib.sha256(data).hexdigest()
    part = remote + ".part"
    for t in range(tries):
        try:
            r = _ssh(a, f"stat -c %s {part} 2>/dev/null || echo 0")
            off = int(r.stdout.decode().strip() or 0)
            if off > len(data):
                off = 0
            if off < len(data):
                p = subprocess.Popen(SSH + [a.remote, f"mkdir -p $(dirname {part}) && cat {'>>' if off else '>'} {part}"], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL)
                for i in range(off, len(data), 1 << 20):
                    p.stdin.write(data[i:i + (1 << 20)])
                p.stdin.close()
                if p.wait(timeout=1800) != 0:
                    raise OSError("ssh cat failed")
            r = _ssh(a, f"sha256sum {part} | cut -d' ' -f1")
            if r.stdout.decode().split()[:1] == [want]:
                r = _ssh(a, f"mv -f {part} {remote} && echo moved")
                if b"moved" in r.stdout:
                    return
            else:
                _ssh(a, f"rm -f {part}")          # corrupt: start over
        except (OSError, subprocess.SubprocessError, ValueError) as e:
            print("push retry", t, repr(e)[:120], flush=True)
            time.sleep(3)
    raise RuntimeError("could not push " + local)


PREPUSH: dict = {}      # iteration -> (thread, box): weights pushed in the background while the previous update's successor is still playing


FP: dict = {}      # (host_tag, iteration) -> fingerprint of the weights pushed (what the actor will play with)


def fingerprint(send: dict) -> str:
    """sha256 over the weights' names, dtypes and bytes (not over the .pt file: torch.save's zip need not be byte-stable). Two pushes of
    the same weights give the same string, so a restarted learner can tell that the games waiting on hosta/hostb were played with them."""
    h = hashlib.sha256()
    for part in ("state", "value"):
        for k in sorted(send.get(part, {})):
            t = send[part][k]
            h.update(f"{part}/{k}/{t.dtype}/{tuple(t.shape)}".encode())
            h.update(t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _do_push(a, it: int, ck: dict) -> dict:
    t0 = time.time()
    fp16 = bool(getattr(a, "weights_fp16", 0))
    send, seen = quantize(ck, fp16)
    FP[(getattr(a, "host_tag", ""), it)] = fingerprint(send)
    local = os.path.join(a.run, f"send_{getattr(a, 'host_tag', '')}{it:04d}.pt")
    torch.save(send, local)
    nbytes = os.path.getsize(local)
    _push_file(a, local, f"{a.remote_run}/now_{it:04d}.pt")
    os.remove(local)
    TIMES["push_s"], TIMES["push_bytes"] = time.time() - t0, nbytes
    print(f"weights pushed for iteration {it}: {nbytes / 1e6:.1f} MB in {time.time() - t0:.1f}s (fp16={fp16})", flush=True)
    return seen


def prepush(a, it: int, ck: dict) -> None:
    """Start pushing the weights iteration `it` will be played with, as soon as they exist (the pipeline's launch(it) uses the
    checkpoint of the update before the last one, which is ready a whole iteration earlier). push_weights(it) then only joins."""
    box: dict = {}

    def run():
        try:
            box["seen"] = _do_push(a, it, ck)
        except Exception as e:      # the plain push in launch() tries again
            box["err"] = e
    th = threading.Thread(target=run, daemon=True)
    th.start()
    PREPUSH[(getattr(a, "host_tag", ""), it)] = (th, box)


def push_weights(a, it: int, ck: dict) -> dict:
    if (getattr(a, "host_tag", ""), it) in PREPUSH:
        th, box = PREPUSH.pop((getattr(a, "host_tag", ""), it))
        th.join()
        if "seen" in box:
            return box["seen"]
    return _do_push(a, it, ck)


# ------------------------------------------------------------------ games

def unpack_and_record(job):
    """Pool worker: a received .wrp -> the game's rows -> its tape (CPU mask replay). Returns the tape."""
    wrp, path, model, pol_args = job
    from bot import bridge, pack
    from bot.gpu_learner import record_rows
    t0 = time.time()
    with open(wrp, "rb") as f:
        rows = pack.unpack_game(f.read(), bridge.Observation)
    t1 = time.time()
    tape = record_rows(path, rows, model, pol_args)
    tape["unpack_s"], tape["rec_s"] = t1 - t0, time.time() - t1
    return tape


# ------------------------------------------------------------------ remote tapes (remote10, 2 Nov): the host builds the tape, the PC checks it and loads it

TAPE_FMT = 1


def tape_code_md5() -> str:
    """Hash of the tape-building source (record_rows + Recorder, line ends ignored): host and PC must run the same."""
    import inspect
    from bot import gpu_learner as G
    s = (inspect.getsource(G.record_rows) + inspect.getsource(G.Recorder)).replace("\r", "")
    return hashlib.md5(s.encode()).hexdigest()


def _md5_bytes(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


def _md5_path(p: str) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def build_tape_file(job):
    """Host pool worker: g<g>.wrp -> g<g>.tape.z (header line + zlib-1 pickle of the tape), atomic; the wrp must still be there at the end.
    Returns (g, seconds, bytes)."""
    import pickle
    import zlib
    wrp, dst, g, model, pol_args, model_md5 = job
    t0 = time.time()
    with open(wrp, "rb") as f:
        wrp_md5 = _md5_bytes(f.read())
    tape = unpack_and_record((wrp, f"g{g}.pkl", model, pol_args))
    body = zlib.compress(pickle.dumps(tape, 4), 1)
    hd = {"fmt": TAPE_FMT, "g": int(g), "wrp_md5": wrp_md5, "model_md5": model_md5, "pol": pol_args, "code": tape_code_md5(),
          "body_md5": _md5_bytes(body), "n_decs": len(tape["decs"]), "build_s": round(time.time() - t0, 1)}
    if not os.path.exists(wrp):
        return g, time.time() - t0, 0      # the game was learned and deleted meanwhile: no orphan tape
    with open(dst + ".tmp", "wb") as f:
        f.write(json.dumps(hd, sort_keys=True).encode() + b"\n" + body)
    os.replace(dst + ".tmp", dst)
    return g, time.time() - t0, len(body)


def load_tape_or_build(job):
    """PC pool worker: the host's tape for this game if every check passes, else the tape built here from the wrp (fallback).
    job = (wrp, tape_file or None, path, g, model, pol_args, model_md5, code_md5). The tape gets "src" = "remote" / "fallback:<why>"."""
    import pickle
    import zlib
    wrp, tf, path, g, model, pol_args, model_md5, code_md5 = job
    why = "missing"
    if tf and os.path.exists(tf):
        try:
            t0 = time.time()
            with open(tf, "rb") as f:
                raw = f.read()
            line, body = raw.split(b"\n", 1)
            hd = json.loads(line)
            with open(wrp, "rb") as f:
                wrp_md5 = _md5_bytes(f.read())
            bad = [k for k, ok in (("fmt", hd.get("fmt") == TAPE_FMT), ("g", hd.get("g") == int(g)), ("wrp_md5", hd.get("wrp_md5") == wrp_md5),
                                   ("model_md5", hd.get("model_md5") == model_md5), ("pol", hd.get("pol") == json.loads(json.dumps(pol_args))),
                                   ("code", hd.get("code") == code_md5), ("body", hd.get("body_md5") == _md5_bytes(body))) if not ok]
            if not bad:
                tape = pickle.loads(zlib.decompress(body))
                if len(tape["decs"]) != hd.get("n_decs"):
                    bad = ["n_decs"]
                else:
                    tape["path"] = path
                    tape["src"] = "remote"
                    tape["load_s"] = time.time() - t0
                    return tape
            why = "mismatch:" + ",".join(bad)
        except Exception as e:
            why = "error:" + repr(e)[:80]
    tape = unpack_and_record((wrp, path, model, pol_args))
    tape["src"] = "fallback:" + why
    return tape


def _pool(procs: int) -> ProcessPoolExecutor:
    global POOL
    if POOL is None:
        POOL = ProcessPoolExecutor(procs, mp_context=mp.get_context("spawn"))
    return POOL


class Session:
    """One iteration's pull: ssh `bot.outbox serve` streams the games as hosta's watcher finishes them."""

    def __init__(self, a, it: int, learner):
        self.a, self.it, self.learner = a, it, learner
        self.rw = f"{a.remote_run}/work/it{it:04d}"
        self.local = os.path.join(a.run, "work", f"it{it:04d}")
        self.inc = os.path.join(self.local, "incoming")
        os.makedirs(self.inc, exist_ok=True)
        self.got, self.results, self.err = {}, None, None
        self.t = {"first": None, "last": None, "bytes": 0, "t0": time.time()}
        self.th = threading.Thread(target=self._run, daemon=True)
        self.cancelled, self.proc = False, None      # remote9: a host-2 session that is dropped is cancelled (its ssh killed)

    def cancel(self) -> None:
        self.cancelled = True
        try:
            if self.proc is not None:
                self.proc.kill()
        except OSError:
            pass

    def start(self) -> "Session":
        self.th.start()
        return self

    def _tape(self, name: str) -> None:
        from bot import gpu_learner as G
        k = int(name[1:].split(".")[0])
        path = os.path.join(self.local, f"g{k}.pkl")
        wrp = os.path.join(self.inc, name)
        G.PRE[path] = _pool(getattr(self.a, "tape_procs", 3)).submit(unpack_and_record, (wrp, path, self.a.model, self.learner.pol_args))

    def _run(self) -> None:
        a = self.a
        try:
            from bot.online import progress
            for attempt in range(20):
                cmd = (f"cd {a.remote_tree} && PYTHONPATH={a.remote_tree} nice -n 19 {a.remote_python} -m bot.outbox serve "
                       f"--out {self.rw}/outbox --poll 2" + (f" --have {','.join(sorted(self.got))}" if self.got else ""))
                if self.cancelled:
                    return
                p = subprocess.Popen(SSH + [a.remote, cmd], stdout=subprocess.PIPE, stdin=subprocess.DEVNULL)
                self.proc = p
                ended = False
                while True:
                    line = p.stdout.readline()
                    if not line:
                        break
                    h = json.loads(line)
                    if "end" in h:
                        ended = True
                        break
                    data = b""
                    while len(data) < h["size"]:
                        more = p.stdout.read(h["size"] - len(data))
                        if not more:
                            break
                        data += more
                    if len(data) != h["size"] or hashlib.sha256(data).hexdigest() != h["sha256"]:
                        break                       # cut stream: reconnect and resume with what is complete
                    name = h["name"]
                    if name == "results.json":
                        self.results = json.loads(data)
                        continue
                    tmp = os.path.join(self.inc, name + ".tmp")
                    with open(tmp, "wb") as f:
                        f.write(data)
                    os.replace(tmp, os.path.join(self.inc, name))
                    self.got[name] = len(data)
                    now = time.time()
                    self.t["first"] = self.t["first"] or now
                    self.t["last"], self.t["bytes"] = now, self.t["bytes"] + len(data)
                    if self.cancelled:
                        break
                    self._tape(name)
                    progress(a, self.it, f"pulling games: {len(self.got)} of {getattr(a, 'host_envs', a.envs)}" + (f" on {a.remote}" if getattr(a, "host_tag", "") else ""), 0.0)
                p.kill()
                if ended:
                    return
                time.sleep(5)
            raise RuntimeError("the outbox stream broke 20 times")
        except Exception as e:
            self.err = e
            traceback.print_exc()

    def wait(self) -> tuple[list, str]:
        self.th.join()
        if self.err or self.results is None:
            raise RuntimeError(f"pull of iteration {self.it} failed: {self.err!r}")
        for r in self.results:
            r["path"] = os.path.join(self.local, os.path.basename(r["path"])) if r["path"] else None
        t0 = self.t["t0"]
        TIMES.update(pull_first=(self.t["first"] or t0) - t0, pull_last=(self.t["last"] or t0) - t0,
                     pull_bytes=self.t["bytes"], games_in=len(self.got))
        _ssh(self.a, f"rm -rf {self.rw}")
        return self.results, self.local
