"""System 3 transport (docs/RL_PIPELINE.md): ONE long-lived stream per host, host spool -> PC learner, over the ssh process the PC keeps
open (the hosts cannot reach each other: the PC relays everything). stdlib only on the host side.

HOST  python -m bot.stream serve --spool S --from N
      The single sequencer of spool S: every whole file S/in/*.seg (actors write them with a rename) gets the next sequence id in
      S/journal ("seq name size sha256", appended, fsync'd) the first time it is seen, so a reconnect or a new server sends the same ids.
      Frames on stdout: a JSON header line {"seq","name","size","sha256"} + the bytes; {"stat": {...}} lines every --stat-s (heartbeat,
      backlog, host clock); {"missing": seq} for a journal entry whose file is gone (counted as lost, never silently skipped).
      Control lines on stdin: "credit A" (may send up to seq A: backpressure), "ack A" (the learner's checkpoint holds every seq <= A:
      those files are deleted, the journal compacted), EOF = the PC is gone -> exit. One server per spool (flock; an older one is ended).
PC    StreamClient(host, ...): a thread that keeps that ssh open (reconnects with backoff), verifies size + sha256 of each frame, drops
      duplicates (seq <= delivered), refuses gaps, hands frames to on_frame (which blocks while the learner's queue is full: then no credit
      is granted, so the host stops sending), and resumes after a disconnect from delivered + 1. Measured: frames, bytes, per-frame receive
      latency against the actor's emit time corrected by the host clock offset (from the stat lines).
Exactly once: the host deletes a segment only after an ack, the PC acks only seqs its saved checkpoint consumed, and a restarted learner
resumes from that checkpoint's watermark (consumed + 1), so a crash re-sends and never loses; duplicates are dropped by seq.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import lzma
import os
import pickle
import platform
import subprocess
import sys
import threading
import time
import zlib

FRAME_MAX = 512 << 20


# (6 Nov, data budget) wire compression, lossless: a segment file is header line + zlib-1(pickle). zlib-1 gains 1.14x on it, lzma preset 1
# of the same pickle bytes 5.0x (measured on 6 real segments, 50 ms a segment on a host, stdlib on both ends). The server (--zwire) sends
# header + lzma(pickle) with z/pmd5 in the frame header; the PC checks the pickle's md5 and rebuilds the file with its own zlib-1, fixing
# the header's body_bytes/body_md5 (the decoded arrays are identical; the deflate bytes may differ across zlib builds).
def wire_pack(data: bytes, col: bool = False):
    """(wire bytes, pmd5, z) or None when the file is not a segment (sent as is). col: the columnar form (bot/segpack.py, z "lzmac",
    pmd5 = md5 of the wire body) when the body has it, else the lzma-of-pickle form (z "lzma", pmd5 = md5 of the pickle)."""
    try:
        i = data.index(b"\n")
        body = zlib.decompress(data[i + 1:])
        if col:
            from bot import segpack
            try:
                w = segpack.pack(pickle.loads(body))
            except Exception:       # any body it cannot read: the plain form
                w = None
            if w is not None:
                return data[:i + 1] + w, hashlib.md5(w).hexdigest(), "lzmac"
        return data[:i + 1] + lzma.compress(body, preset=1), hashlib.md5(body).hexdigest(), "lzma"
    except (ValueError, zlib.error, lzma.LZMAError):
        return None


def wire_unpack(wire: bytes, pmd5: str, z: str = "lzma") -> bytes:
    i = wire.index(b"\n")
    if z == "lzmac":
        from bot import segpack
        if hashlib.md5(wire[i + 1:]).hexdigest() != pmd5:
            raise ValueError("wire md5")
        body = pickle.dumps(segpack.unpack(wire[i + 1:]), protocol=pickle.HIGHEST_PROTOCOL)
    else:
        body = lzma.decompress(wire[i + 1:])
        if hashlib.md5(body).hexdigest() != pmd5:
            raise ValueError("pickle md5 after lzma")
    raw = zlib.compress(body, 1)
    h = json.loads(wire[:i])
    h.update(body_bytes=len(raw), body_md5=hashlib.md5(raw).hexdigest())
    return json.dumps(h, sort_keys=True).encode() + b"\n" + raw


# ======================================================================================================== host: the server
def head_v(data: bytes):
    """The policy version a segment was played with (its header line's "v"), or None (no header: not a segment of bot/segment.py)."""
    try:
        return int(json.loads(data[:data.index(b"\n")]).get("v"))
    except (ValueError, TypeError, AttributeError):
        return None


class Journal:
    def __init__(self, spool: str):
        self.spool = spool
        self.path = os.path.join(spool, "journal")
        self.by_seq: dict = {}          # seq -> (name, size, sha256)
        self.v_of: dict = {}            # seq -> the segment's policy version (6 Nov: the learner's fresh backlog per host), None = unknown
        self.names: set = set()
        self.next = 1
        self.acked = 0
        try:
            with open(os.path.join(spool, "acked")) as f:
                self.acked = int(f.read().strip() or 0)
        except (OSError, ValueError):
            pass
        try:
            with open(self.path) as f:
                for ln in f:
                    p = ln.split()
                    if len(p) not in (4, 5):
                        continue                # a torn last line (crash mid-write): its file is seen again and gets a new id
                    s = int(p[0])
                    try:                        # 5 fields from 6 Nov (the version); 4 = the older format: read from the file
                        v = (None if p[4] == "-" else int(p[4])) if len(p) == 5 else self._file_v(p[1])
                    except ValueError:
                        v = None
                    self.by_seq[s] = (p[1], int(p[2]), p[3])
                    self.v_of[s] = v
                    self.names.add(p[1])
                    self.next = max(self.next, s + 1)
        except OSError:
            pass
        self.next = max(self.next, self.acked + 1)

    def _file_v(self, name: str):
        """A journal line of the older 4-field format: the version from the file's header (its first line), None if it is gone."""
        try:
            with open(os.path.join(self.spool, "in", name), "rb") as f:
                return head_v(f.readline(1 << 16))
        except OSError:
            return None

    def unsent_v(self, nxt: int) -> list:
        """[[v, n], ...] of the journaled segments not sent yet (seq >= nxt), by version (-1 = unknown), oldest version first."""
        c: dict = {}
        for s in self.by_seq:
            if s >= nxt:
                v = self.v_of.get(s)
                c[-1 if v is None else v] = c.get(-1 if v is None else v, 0) + 1
        return [[v, c[v]] for v in sorted(c)]

    def scan(self) -> int:
        """New whole files in in/ get the next ids (oldest first). Returns how many."""
        d = os.path.join(self.spool, "in")
        try:
            names = [n for n in os.listdir(d) if n.endswith(".seg") and not n.startswith(".") and n not in self.names]
        except OSError:
            return 0
        if not names:
            return 0
        st = []
        for n in names:
            try:
                st.append((os.stat(os.path.join(d, n)).st_mtime, n))
            except OSError:
                pass
        lines = []
        for _, n in sorted(st):
            try:
                with open(os.path.join(d, n), "rb") as f:
                    data = f.read()
            except OSError:
                continue
            s = self.next
            self.next += 1
            sha = hashlib.sha256(data).hexdigest()
            v = head_v(data)
            self.by_seq[s] = (n, len(data), sha)
            self.v_of[s] = v
            self.names.add(n)
            lines.append(f"{s} {n} {len(data)} {sha} {'-' if v is None else v}\n")
        with open(self.path, "a") as f:
            f.write("".join(lines))
            f.flush()
            os.fsync(f.fileno())
        return len(lines)

    def ack(self, a: int) -> int:
        """Delete the files of every seq <= a; compact the journal. Returns how many were deleted."""
        if a <= self.acked:
            return 0
        gone = 0
        for s in sorted(k for k in self.by_seq if k <= a):
            name = self.by_seq.pop(s)[0]
            self.v_of.pop(s, None)
            try:
                os.remove(os.path.join(self.spool, "in", name))
                gone += 1
            except OSError:
                pass
        self.acked = a
        tmp = os.path.join(self.spool, "acked.tmp")
        with open(tmp, "w") as f:
            f.write(str(a))
        os.replace(tmp, os.path.join(self.spool, "acked"))
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            f.write("".join(f"{s} {n} {z} {h} {'-' if self.v_of.get(s) is None else self.v_of[s]}\n"
                            for s, (n, z, h) in sorted(self.by_seq.items())))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path)
        return gone


def _lock_nb(fd) -> None:
    try:
        import fcntl
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except ImportError:                    # Windows (the local fake-host tests): msvcrt's byte lock
        import msvcrt
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)


def _take_lock(spool: str):
    """One server per spool. An older one (a connection the PC already dropped) is ended by its exact pid."""
    fd = os.open(os.path.join(spool, "server.lock"), os.O_CREAT | os.O_RDWR, 0o644)
    for attempt in range(40):
        try:
            _lock_nb(fd)
            break
        except OSError:
            if attempt == 0:
                try:
                    old = int(open(os.path.join(spool, "server.pid")).read().strip())
                    if old != os.getpid():
                        os.kill(old, 15)
                except (OSError, ValueError):
                    pass
            time.sleep(0.25)
    else:
        raise SystemExit("stream serve: another server holds the spool lock")
    with open(os.path.join(spool, "server.pid"), "w") as f:
        f.write(str(os.getpid()))
    return fd


def serve(a) -> int:
    spool = a.spool
    os.makedirs(os.path.join(spool, "in"), exist_ok=True)
    lock = _take_lock(spool)
    j = Journal(spool)
    out = sys.stdout.buffer
    st = {"allow": 0, "ack": 0, "eof": False}
    cv = threading.Condition()

    def control():
        for ln in sys.stdin:
            p = ln.split()
            if len(p) == 2 and p[0] in ("credit", "ack"):
                with cv:
                    if p[0] == "credit":
                        st["allow"] = max(st["allow"], int(p[1]))
                    else:
                        st["ack"] = max(st["ack"], int(p[1]))
                    cv.notify_all()
        with cv:
            st["eof"] = True
            cv.notify_all()

    threading.Thread(target=control, daemon=True).start()
    nxt = max(int(a.start), j.acked + 1)
    t_stat, t_end = 0.0, time.time() + a.timeout
    sent = 0
    try:
        while time.time() < t_end:
            with cv:
                if st["eof"]:
                    return 0
                ack, allow = st["ack"], st["allow"]
            if ack > j.acked:
                j.ack(ack)
            j.scan()
            now = time.time()
            if now - t_stat >= a.stat_s:
                t_stat = now
                unsent = sum(1 for s in j.by_seq if s >= nxt)
                stat = {"t_host": now, "next": nxt, "allow": allow, "acked": j.acked, "journal": len(j.by_seq), "unsent": unsent,
                        "unsent_v": j.unsent_v(nxt), "sent": sent, "pid": os.getpid(), "host": platform.node().split(".")[0]}
                out.write(json.dumps({"stat": stat}).encode() + b"\n")
                out.flush()
            did = False
            while nxt <= allow and nxt in j.by_seq:
                name, size, sha = j.by_seq[nxt]
                try:
                    with open(os.path.join(spool, "in", name), "rb") as f:
                        data = f.read()
                except OSError:
                    out.write(json.dumps({"missing": nxt, "name": name}).encode() + b"\n")
                    out.flush()
                    nxt += 1
                    continue
                if len(data) != size or hashlib.sha256(data).hexdigest() != sha:
                    out.write(json.dumps({"missing": nxt, "name": name, "why": "changed on disk"}).encode() + b"\n")
                    out.flush()
                    nxt += 1
                    continue
                fh = {"seq": nxt, "name": name, "size": size, "sha256": sha}
                if getattr(a, "zwire", False):
                    w = wire_pack(data, col=a.zwire == "col")
                    if w is not None:
                        data = w[0]
                        fh = {"seq": nxt, "name": name, "size": len(data), "sha256": hashlib.sha256(data).hexdigest(), "z": w[2], "pmd5": w[1]}
                out.write(json.dumps(fh).encode() + b"\n")
                out.write(data)
                out.flush()
                nxt += 1
                sent += 1
                did = True
            if nxt < j.next and nxt not in j.by_seq and nxt <= j.acked:
                nxt = j.acked + 1          # asked for ids already acked and deleted: they were consumed
            if not did:
                with cv:
                    cv.wait(timeout=a.poll)
    except BrokenPipeError:
        return 0
    finally:
        try:
            os.close(lock)
        except OSError:
            pass
    return 3


# ======================================================================================================== PC: the client
def ssh_argv(host: str, user: str = "user", domain: str = ".example.org") -> list:
    """The project's ssh form (THROUGHPUT.md): -x (X forwarding hijacks Wine), BatchMode, keepalives so a dead link is seen."""
    return ["ssh", "-x", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4",
            "-o", "Compression=no", f"{user}@{host}{domain}"]


class StreamClient(threading.Thread):
    """One host's stream (see the module docstring). on_frame(host, seq, blob, info) -> None must accept the frame (it may block)."""

    def __init__(self, host: str, cmd_of, on_frame, start: int = 1, window: int = 16, argv_of=None, log=print, backoff=(2, 30),
                 on_missing=None):
        """cmd_of(start) -> the remote command line that runs `bot.stream serve --from start`; argv_of(cmd) -> the local argv
        (default: ssh to host; a test runs it locally). on_missing(host, seq): a journaled segment the host lost (its file is gone):
        the learner counts it as consumed (lost, never learned), or its watermark would stop there for good."""
        super().__init__(daemon=True, name=f"stream-{host}")
        self.host, self.cmd_of, self.on_frame, self.window, self.log = host, cmd_of, on_frame, int(window), log
        self.on_missing = on_missing
        self.argv_of = argv_of or (lambda cmd: ssh_argv(host) + [cmd])
        self.delivered = int(start) - 1
        self.halt = threading.Event()
        self.proc = None
        self.wlock = threading.Lock()
        self.backoff = backoff
        self.stats = {"frames": 0, "bytes": 0, "dups": 0, "gaps": 0, "missing": 0, "bad_sum": 0, "connects": 0, "lat": [], "stat": None,
                      "clock_off": None, "t0": time.time(), "last_frame_t": None}
        self.acked = 0
        self.pending_ack = 0

    # ---- control lines to the server
    def _send(self, line: str) -> None:
        with self.wlock:
            p = self.proc
            if p is None or p.stdin is None:
                return
            try:
                p.stdin.write((line + "\n").encode())
                p.stdin.flush()
            except (OSError, ValueError):
                pass

    def ack(self, seq: int) -> None:
        """The learner's checkpoint holds every seq <= seq of this host: the host may delete them (re-sent on reconnect otherwise)."""
        if seq > self.acked:
            self.acked = seq
            self._send(f"ack {seq}")

    def stop(self) -> None:
        self.halt.set()
        self._kill()

    def _kill(self) -> None:
        p = self.proc
        if p is not None:
            try:
                if p.stdin:
                    p.stdin.close()
            except OSError:
                pass
            try:
                p.kill()
            except OSError:
                pass
            try:
                p.wait(timeout=10)
            except Exception:
                pass

    # ---- the loop
    def run(self) -> None:
        delay = self.backoff[0]
        while not self.halt.is_set():
            ok = self._session()
            if self.halt.is_set():
                break
            self.log(f"[stream {self.host}] disconnected ({ok}); reconnecting from seq {self.delivered + 1} in {delay:.0f} s")
            self.halt.wait(delay)
            delay = min(self.backoff[1], delay * 2) if ok != "clean" else self.backoff[0]

    def _session(self) -> str:
        cmd = self.cmd_of(self.delivered + 1)
        try:
            p = subprocess.Popen(self.argv_of(cmd), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
        except OSError as e:
            return f"spawn failed: {e}"
        with self.wlock:
            self.proc = p
        self.stats["connects"] += 1
        granted = self.delivered + self.window
        self._send(f"credit {granted}")
        if self.acked:
            self._send(f"ack {self.acked}")
        rd = p.stdout
        why = "eof"
        try:
            while not self.halt.is_set():
                line = rd.readline()
                if not line:
                    break
                t_rx = time.time()
                try:
                    h = json.loads(line)
                except ValueError:
                    why = "garbled header"
                    break
                if "stat" in h:
                    s = h["stat"]
                    self.stats["stat"] = dict(s, t_pc=t_rx)
                    off = t_rx - float(s["t_host"])         # PC clock - host clock (+ one-way delay: an upper bound)
                    co = self.stats["clock_off"]
                    self.stats["clock_off"] = off if co is None else min(co, off)
                    continue
                if "missing" in h:
                    self.stats["missing"] += 1
                    if int(h["missing"]) == self.delivered + 1:
                        self.delivered += 1
                        if self.on_missing is not None:
                            self.on_missing(self.host, self.delivered)
                    continue
                size = int(h["size"])
                if size < 0 or size > FRAME_MAX:
                    why = "bad size"
                    break
                data = b""
                while len(data) < size:
                    more = rd.read(size - len(data))
                    if not more:
                        break
                    data += more
                if len(data) != size:
                    why = "cut frame"
                    break
                if hashlib.sha256(data).hexdigest() != h["sha256"]:
                    self.stats["bad_sum"] += 1
                    why = "checksum"
                    break
                seq = int(h["seq"])
                if seq <= self.delivered:
                    self.stats["dups"] += 1
                    continue
                if seq != self.delivered + 1:
                    self.stats["gaps"] += 1
                    why = f"gap: got {seq}, expected {self.delivered + 1}"
                    break
                if h.get("z") in ("lzma", "lzmac"):
                    try:
                        data = wire_unpack(data, h["pmd5"], h["z"])
                    except (ValueError, lzma.LZMAError, zlib.error, KeyError):
                        self.stats["bad_sum"] += 1
                        why = "wire unpack"
                        break
                self.on_frame(self.host, seq, data, {"t_rx": t_rx, "name": h.get("name")})
                self.delivered = seq
                self.stats["frames"] += 1
                self.stats["bytes"] += size
                try:
                    from bot import netbudget
                    netbudget.pace_rx(size)          # level 3 of the daily budget: the stream is paced (TCP back-pressure holds the rest on the hosts)
                except Exception:
                    pass
                self.stats["last_frame_t"] = time.time()
                if self.delivered + self.window // 2 >= granted:
                    granted = self.delivered + self.window
                    self._send(f"credit {granted}")
        except (OSError, ValueError) as e:
            why = f"error {e!r}"[:120]
        finally:
            with self.wlock:
                self.proc = None
            try:
                p.stdin.close()
            except OSError:
                pass
            try:
                p.kill()
            except OSError:
                pass
            try:
                p.wait(timeout=10)
            except Exception:
                pass
        return why


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bot.stream")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--spool", required=True)
    s.add_argument("--from", dest="start", type=int, default=1)
    s.add_argument("--poll", type=float, default=0.5)
    s.add_argument("--stat-s", type=float, default=5.0)
    s.add_argument("--timeout", type=float, default=7 * 86400)
    s.add_argument("--zwire", nargs="?", const=True, default=False, help="lossless lzma on the wire (the PC client rebuilds the segment file); --zwire col: the columnar form")
    a = ap.parse_args(argv)
    return serve(a)


if __name__ == "__main__":
    sys.exit(main())
