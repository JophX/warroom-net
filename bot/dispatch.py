"""ONE central task dispatcher for the hosts (5 Nov).  Pull-based: every host runs slot loops that claim the next task from the one task
list on the PC, so a slow host simply claims fewer tasks and nobody sits idle behind a static split.

Published designs, nothing invented:
 * self-scheduling / work stealing: idle workers pull from the shared pool (Blumofe & Leiserson, "Scheduling multithreaded computations
   by work stealing", JACM 1999).  Here the pool is central (the PC) and the workers are the hosts' slots.
 * backup tasks for the tail: when the pool is empty, an idle slot re-issues a still-running task on another host and the FIRST
   result that passes its check wins; the loser is killed and its staging removed (Dean & Ghemawat, MapReduce, OSDI 2004, sect. 3.6).

A task is DONE only when (1) its command returned rc=0, (2) its check script (the output exists, parses, has the expected rows)
returned 0 on the host, (3) its output was committed to its owner and (4) the owner's final check passed.  Anything else (non-zero rc,
failed check, ssh error, timeout, missing result marker) is a failed attempt: the task goes back to the pool, preferably for another host,
up to MAX_ATTEMPTS, and after that it is FAILED and reported, never "done".  (4 Nov: rs_score raised AttributeError and post-done was
written all the same; here no code path writes a done state without the check.)

Host side layout, per task attempt, under the task's ROOT (a folder on the host):
    ROOT/stage/<attempt>/out/...     files to be copied to ROOT/... on the owner
    ROOT/stage/<attempt>/merge/...   files whose lines are APPENDED to ROOT/... on the owner (*.jsonl), or merged (*.json, {"games": {...}})
    ROOT/.committed/<task id>        marker: the commit ran (idempotent under flock)
"""
from __future__ import annotations

import base64
import collections
import heapq
import itertools
import json
import os
import random
import re
import shlex
import shutil
import socket
import statistics
import subprocess
import threading
import time
import zlib
from dataclasses import dataclass, field

MAX_ATTEMPTS = 3
RESULT = "@@RESULT"
MERGE_PY = """import json, os, sys
src, dst = sys.argv[1], sys.argv[2]
a = json.load(open(dst)) if os.path.exists(dst) else {}
b = json.load(open(src))
for k, v in b.items():
    if isinstance(v, dict):
        a.setdefault(k, {}).update(v)
    else:
        a[k] = v
json.dump(a, open(dst + '.tmp', 'w'))
os.replace(dst + '.tmp', dst)
"""


@dataclass
class Task:
    id: str
    kind: str                       # game | trace | extract | score ... (statistics and backup thresholds are per kind)
    cls: str                        # slot class: "game" or "post" (each has its own adaptive slot count per host)
    root: str                       # ROOT on the hosts (the rung's folder)
    script: object                  # f(host, attempt_dir) -> shell run on the host; its rc must be 0
    check: object                   # f(host, attempt_dir) -> shell run on the host after rc=0; exit 0 = output valid
    inputs: object = None           # f() -> [(owner_host, [paths relative to ROOT])] needed on the executing host (staged by tar relay)
    owner: object = None            # f(exec_host) -> host that receives the outputs (default: the executing host)
    final_check: object = None      # f(owner_host) -> shell on the owner after the commit; exit 0 = in place
    cleanup: object = None          # f(host, attempt_dir) -> shell run on a cancelled / failed attempt's host (besides rm of the stage)
    prio: float = 0.0               # higher first
    weight: float = 1.0             # work units for the throughput statistics
    timeout: float = 3600.0
    backup: bool = True
    # --- state (dispatcher) ---
    state: str = "pending"          # pending | running | done | failed
    attempts: int = 0
    lost: int = 0                   # attempts whose session the network dropped after the command started (not counted in attempts)
    avoid: set = field(default_factory=set)
    live: dict = field(default_factory=dict)       # attempt name -> Attempt
    host: str = ""                  # host of the committed attempt
    reason: str = ""
    t_done: float = 0.0
    owner_host: str = ""             # where the committed outputs are
    job: str = "main"                # the job it belongs to (fair share, cancel, on_final)


@dataclass
class Job:
    """A set of tasks that shares the hosts with the other jobs: strict priority tiers (prio), weighted fair share inside a tier (weight)."""
    id: str
    prio: float = 0.0               # higher tier first
    weight: float = 1.0             # share inside a tier: running attempts are kept proportional to it
    on_final: object = None         # f(task, ok) -> new tasks (the job's own dependency / stopping rule)
    hosts: object = None            # None = every host; else the hosts where this job's inputs (model, tree) are pushed
    label: str = ""
    seq: int = 0
    state: str = "active"           # active | done | cancelled
    t0: float = 0.0
    t_end: float = 0.0
    event: object = field(default_factory=threading.Event)
    n_done: int = 0
    n_failed: int = 0


@dataclass
class Attempt:
    name: str
    task: Task
    host: str
    t0: float
    handle: dict = field(default_factory=dict)
    cancelled: bool = False
    committing: bool = False


def _why(out: str, tail: int = 500, head: int = 500) -> str:
    """The reason in a failed attempt's output.  (5 Nov) the old out[-300:] showed a library warning and the emit cut it to 200 chars, so 14 failed
    games of it09a_hard had no readable cause: keep the lines that name an error, then the tail."""
    key = [ln.strip() for ln in out.splitlines() if any(w in ln for w in ("Error", "Traceback", "failed", "assert", "No such", "refused", "died", "missing", "stopped:"))
           and "UserWarning" not in ln]
    k = " | ".join(key)[-head:]
    return (k + " || " if k else "") + out[-tail:].replace(chr(10), " / ")


def capacity_command(src: bytes) -> str:
    """The shell line that runs host_capacity.py (source `src`) on a host and prints its JSON: compressed, so it stays far under the ssh limit."""
    z = base64.b64encode(zlib.compress(src, 9)).decode()
    return (f"echo {z} | base64 -d | python3 -c \"import sys,zlib;sys.argv=['hc','--json'];exec(zlib.decompress(sys.stdin.buffer.read()))\"")


def b64script(script: str) -> str:
    return base64.b64encode(script.encode()).decode()


def wrap(script: str, pidfile: str) -> str:
    """One command line for ssh: runs `script` in its own session (setsid), whose pid is written to pidfile first, so that the whole
    tree can be killed by exact pid group; prints the marker lines the dispatcher parses."""
    inner = f"mkdir -p {shlex.quote(os.path.dirname(pidfile))}; echo $$ > {shlex.quote(pidfile)}\n{script}"
    return f'setsid bash -c "$(echo {b64script(inner)} | base64 -d)"'


# ---------------------------------------------------------------------------------------------------- ssh connection setup (5 Nov)
# The hosts (OpenSSH 10.0p2, `sshd -G` on all four, 5 Nov) defend against connection storms: MaxStartups 30:30:100 drops new connections
# while 30 are unauthenticated, and PerSourcePenalties (noauth:1s authfail:5s, enforced from 15 s accrued, up to 600 s) then refuse the PC's
# address outright. rlnp0 (5 Nov): each quarantine's end started every idle hosta slot at once, the refusals were 6 failures and quarantined
# it again (t = 205, 505, 807 s); one network drop failed 500 attempts in 20 minutes and quarantined every host every 300 s. So:
#  (1) sessions share master connections, at most MUX_SESSIONS each, in mux PROXY mode (`ssh -O proxy`): Git's MSYS ssh cannot pass file
#      descriptors, so ordinary ControlMaster clients fail ("mux_client_request_session: read from master failed"); proxy mode works, 0.32-0.35 s
#      a command against 1.66 s direct (hostc). The hosts' MaxSessions is 10 and the master's keeper session is one of them; ONE session over
#      the limit is refused and the client's proxy mode then kills the master and every session on it ("chan_send_close2: no remote_id", tested
#      on hostc), so the cap is hard, and a master that had a session killed or refused is retired (a killed client's session can outlive it
#      on the host until its command ends). The keeper session reads the master's stdin: if this process dies, the master ends.
#  (2) new TCP connections to a host (masters, or direct ssh when mux is off) start at most CONNECT_CONC at a time, CONNECT_GAP s apart.
#  (3) a setup the host refused or the network failed (nothing ran there: no UP line) is retried inside the runner with full-jitter
#      exponential backoff (M. Brooker, "Exponential Backoff And Jitter", AWS Architecture Blog, 2015) for up to CONNECT_BUDGET s; it is
#      never the attempt's failure. A session lost after its command started (the network dropped it) is flagged, not a host failure.
MUX_SESSIONS = 8
CONNECT_CONC = 4
CONNECT_GAP = 0.3
CONNECT_BUDGET = 600.0
BACKOFF_BASE, BACKOFF_CAP = 2.0, 60.0
MASTER_IDLE_S = 300.0
MUX_DIR = os.environ.get("WARROOM_SSH_MUX_DIR", r"C:\WarRoomBot\ssh_mux")       # short: a socket path has a ~108-character limit
UP = "@@UP"
SETUP_FAIL = re.compile(r"kex_exchange_identification|banner exchange|ssh: connect to host|Connection (?:closed|reset) by \S+ port \d+|"
                        r"Could not resolve hostname|Network is unreachable|No route to host|Control socket connect|mux_client_|"
                        r"channel \d+: open failed|Connection refused|ssh_exchange_identification|spawn failed|mux master")
LOST = re.compile(r"closed by remote host|Broken pipe|Connection reset|not responding|Read from remote host")
# the PC itself is offline (its DNS or route failed): every ssh call waits for one prober, nothing counts as a host's failure
OFFLINE = re.compile(r"Could not resolve hostname|Name or service not known|Network is unreachable|No route to host|"
                     r"Temporary failure in name resolution|nodename nor servname")
MAX_LOST = 20                    # lost sessions of one task before they count as failed attempts (a host that drops every session)


def _posix(path: str) -> str:
    """C:\\a\\b -> /c/a/b (the MSYS ssh's view of a Windows path)."""
    p = path.replace("\\", "/")
    return f"/{p[0].lower()}{p[2:]}" if len(p) > 1 and p[1] == ":" else p


def _msys_ssh() -> bool:
    """The ssh on PATH is an MSYS/Cygwin OpenSSH (proxy-mode multiplexing works), not Win32-OpenSSH (no multiplexing at all)."""
    try:
        p = subprocess.run(["ssh", "-V"], capture_output=True, text=True, timeout=20, stdin=subprocess.DEVNULL)
        v = (p.stdout + p.stderr).strip()
        return v.startswith("OpenSSH_") and "for_Windows" not in v
    except (OSError, subprocess.TimeoutExpired):
        return False


class Gate:
    """New TCP connections to one host: at most `conc` in their setup at once, starts gap * U(0.5, 1.5) s apart."""

    def __init__(self, conc: int = CONNECT_CONC, gap: float = CONNECT_GAP):
        self.sem, self.lock, self.next_t, self.gap = threading.BoundedSemaphore(conc), threading.Lock(), 0.0, gap

    def acquire(self):
        self.sem.acquire()
        with self.lock:
            t = max(time.time(), self.next_t)
            self.next_t = t + self.gap * random.uniform(0.5, 1.5)
        d = t - time.time()
        if d > 0:
            time.sleep(d)

    def release(self):
        self.sem.release()


class Master:
    __slots__ = ("host", "name", "path", "p", "live", "retired", "t_last")


class MuxPool:
    """Master connections per host for `ssh -O proxy` sessions, at most MUX_SESSIONS sessions on each (see above)."""

    def __init__(self, user, domain, gates, log=print, ssh="ssh"):
        self.user, self.domain, self.gates, self.log, self.ssh = user, domain, gates, log, ssh
        self.cv = threading.Condition()
        self.masters, self.starting, self.waiting = {}, {}, {}
        self.seq = itertools.count()
        self.disabled = ""                     # why multiplexing is off in this process ("" = on)
        self.why = {}                          # host -> the last failed master's ssh output (cleared by a master that came up)
        self.stats = collections.Counter()
        os.makedirs(MUX_DIR, exist_ok=True)

    def _close(self, m):
        try:
            if m.p.poll() is None:
                m.p.kill()
            m.p.wait(10)
        except Exception:
            pass
        for f in (os.path.join(MUX_DIR, m.name), os.path.join(MUX_DIR, m.name + ".log")):
            try:
                os.remove(f)
            except OSError:
                pass

    def _gc(self, host):
        keep = []
        for m in self.masters.get(host, []):
            dead = m.p.poll() is not None
            idle = m.live <= 0 and time.time() - m.t_last > MASTER_IDLE_S
            if dead or (m.retired and m.live <= 0) or idle:
                self.stats["closed_dead" if dead else "closed"] += 1
                self._close(m)
            else:
                keep.append(m)
        self.masters[host] = keep

    def acquire(self, host, deadline):
        """A master of `host` with its session count taken, or None (multiplexing off, the master's setup failed, or the deadline)."""
        with self.cv:
            self.waiting[host] = self.waiting.get(host, 0) + 1
            try:
                while True:
                    if self.disabled:
                        return None
                    self._gc(host)
                    free = [m for m in self.masters[host] if not m.retired and m.live < MUX_SESSIONS]
                    if free:
                        m = min(free, key=lambda x: x.live)
                        m.live += 1
                        m.t_last = time.time()
                        self.stats["sessions"] += 1
                        return m
                    if -(-self.waiting[host] // MUX_SESSIONS) > self.starting.get(host, 0):
                        self.starting[host] = self.starting.get(host, 0) + 1
                        break
                    if time.time() >= deadline:
                        return None
                    self.cv.wait(0.5)
            finally:
                self.waiting[host] -= 1
        m = None
        try:
            m = self._start(host)
        finally:
            with self.cv:
                self.starting[host] -= 1
                if m is not None:
                    m.live = 1
                    self.masters.setdefault(host, []).append(m)
                    self.stats["sessions"] += 1
                self.cv.notify_all()
        return m

    def release(self, m, retire=False):
        with self.cv:
            m.live -= 1
            m.t_last = time.time()
            if retire and not m.retired:
                m.retired = True
                self.stats["retired"] += 1
            if m.retired and m.live <= 0:
                self._close(m)
                self.masters[m.host] = [x for x in self.masters.get(m.host, []) if x is not m]
            self.cv.notify_all()

    def _start(self, host):
        name = f"{os.getpid()}-{host}-{next(self.seq)}"
        win = os.path.join(MUX_DIR, name)
        for f in (win, win + ".log"):
            try:
                os.remove(f)
            except OSError:
                pass
        argv = [self.ssh, "-x", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4",
                "-M", "-o", f"ControlPath={_posix(win)}", "-o", "ControlPersist=no", f"{self.user}@{host}{self.domain}", "cat > /dev/null"]
        g = self.gates[host]
        g.acquire()
        ok, alive, p = False, False, None
        try:
            with open(win + ".log", "wb") as logf:
                p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=logf)
            t_end = time.time() + 45.0
            while time.time() < t_end:
                if os.path.exists(win):
                    ok = True
                    break
                if p.poll() is not None:
                    break
                time.sleep(0.1)
            alive = p.poll() is None
        except OSError as e:
            self.stats["master_failed"] += 1
            self.log(f"dispatch: ssh master to {host} could not start: {e}")
            return None
        finally:
            g.release()
        if ok:
            m = Master()
            m.host, m.name, m.path, m.p, m.live, m.retired, m.t_last = host, name, _posix(win), p, 0, False, time.time()
            self.stats["masters"] += 1
            self.why.pop(host, None)
            return m
        try:
            why = open(win + ".log", errors="replace").read().strip()[-300:]
        except OSError:
            why = ""
        tmp = Master()
        tmp.name, tmp.p = name, p
        self._close(tmp)
        self.stats["master_failed"] += 1
        self.why[host] = why or "no control socket in 45 s"
        if alive or (why and not SETUP_FAIL.search(why)):
            self.disabled = f"master to {host}: {why[-200:] or 'no control socket in 45 s'}"
            self.log(f"dispatch: ssh multiplexing off in this process ({self.disabled}); direct ssh through the connection gate")
        return None

    def close_all(self):
        with self.cv:
            for ms in self.masters.values():
                for m in ms:
                    self._close(m)
            self.masters = {}


class SSHRunner:
    """The only place that talks to hosts. ssh -x -o BatchMode=yes, stdin from /dev/null; sessions on shared master connections (proxy
    mode, at most MUX_SESSIONS each) where the ssh supports it, new connections through a per-host gate, refused setups retried (above)."""

    def __init__(self, user="user", domain=".example.org", mux=None, log=print):
        self.user, self.domain = user, domain
        self.live = set()
        self.lock = threading.Lock()
        self.log = log
        self.gates = collections.defaultdict(Gate)
        if mux is None:
            mux = os.environ.get("WARROOM_SSH_MUX", "1") != "0" and _msys_ssh()
        self.pool = MuxPool(user, domain, self.gates, log=log) if mux else None
        self.counts = collections.Counter()
        self.known = set()                     # hosts this runner has called (the probe's targets)
        self.online_cv = threading.Condition()
        self.outage = None                     # the current probe: {"since", "seen" (a probe round failed), "done", "first"}

    PROBE_EVERY = 5.0

    def _reachable(self, host) -> bool:
        try:
            socket.create_connection((f"{host}{self.domain}", 22), timeout=5).close()
            return True
        except OSError:
            return False

    def wait_online(self, host):
        """ssh to host said the PC has no name service or route (OFFLINE). One probe thread (shared by every caller) tries each known host's
        port 22 every PROBE_EVERY s until one answers; the caller waits for it. -> (seconds waited, whether a probe round failed, i.e. the PC
        really was offline; False = the PC is online and the failure was the host's own). 5 Nov: two outages of the PC's network (~21:08-21:28,
        ~22:00) failed 414 attempts with 'Could not resolve hostname' / 'Network is unreachable' and quarantined every host."""
        t0 = time.time()
        with self.online_cv:
            o = self.outage
            if o is None:
                o = self.outage = {"since": t0, "seen": False, "done": False, "first": host}
                threading.Thread(target=self._probe, args=(o,), daemon=True, name="online-probe").start()
            while not o["done"]:
                self.online_cv.wait(1.0)
        return time.time() - t0, o["seen"]

    def _probe(self, o):
        while True:
            hosts = [o["first"]] + sorted(self.known - {o["first"]})
            if any(self._reachable(h) for h in hosts):
                break
            with self.online_cv:
                if not o["seen"]:
                    o["seen"] = True
                    self.counts["offline_events"] += 1
                    self.log(f"dispatch: the PC is offline (ssh to {o['first']}: no name or route, and no host's port 22 answers): every ssh "
                             f"call waits, no attempt counts and no host is quarantined until one answers")
            time.sleep(self.PROBE_EVERY)
        with self.online_cv:
            if o["seen"]:
                dt = time.time() - o["since"]
                self.counts["offline_s"] += dt
                self.log(f"dispatch: the PC is online again after {dt:.0f} s")
            o["done"] = True
            self.outage = None
            self.online_cv.notify_all()

    def offline_s(self) -> float:
        """Seconds the PC has been offline in the current outage (0 = online, or not yet confirmed by a failed probe round)."""
        o = self.outage
        return round(time.time() - o["since"], 1) if o is not None and o["seen"] else 0.0

    flock_cmd = "exec 9>$R/.lock; flock 9;"

    def wrap(self, script, pidfile):
        return wrap(script, pidfile)

    def kill_script(self, pidfile):
        q = shlex.quote(pidfile)
        return f'P=$(cat {q} 2>/dev/null); [ -n "$P" ] && {{ kill -TERM -- -$P 2>/dev/null; sleep 2; kill -KILL -- -$P 2>/dev/null; }}; true'

    def _argv(self, host, cmd):
        return ["ssh", "-x", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=30", f"{self.user}@{host}{self.domain}", cmd]

    def _argv_mux(self, m, host, cmd):
        return ["ssh", "-x", "-o", "BatchMode=yes", "-o", f"ControlPath={m.path}", "-O", "proxy", f"{self.user}@{host}{self.domain}", cmd]

    def ssh_stats(self) -> dict:
        out = dict(self.counts)
        if self.pool is not None:
            with self.pool.cv:
                out.update({f"mux_{k}": v for k, v in self.pool.stats.items()})
                out["mux_masters_open"] = sum(len(v) for v in self.pool.masters.values())
                out["mux_sessions_open"] = sum(m.live for v in self.pool.masters.values() for m in v)
            out["mux_disabled"] = self.pool.disabled
        out["offline_now_s"] = self.offline_s()
        return out

    def _exec(self, argv, host, t_end, handle, direct):
        """argv's (rc, stdout + stderr without the UP line, UP seen). A direct connection holds the host's gate until the UP line (its setup
        done) or 25 s. Past t_end the process is killed and subprocess.TimeoutExpired raised."""
        g = self.gates[host] if direct else None
        if g is not None:
            g.acquire()
        try:
            p = self._popen(argv, text=True)
        except OSError as e:
            if g is not None:
                g.release()
            return 255, f"spawn failed: {e}", False
        if handle is not None:
            handle["proc"] = p
        out, err, up, evt = [], [], [False], threading.Event()

        def rd_out():
            for ln in p.stdout:
                if not up[0] and ln.rstrip("\r\n") == UP:
                    up[0] = True
                    evt.set()
                    continue
                out.append(ln)
            evt.set()

        def rd_err():
            err.append(p.stderr.read())
        ts = [threading.Thread(target=rd_out, daemon=True), threading.Thread(target=rd_err, daemon=True)]
        for t in ts:
            t.start()
        released = g is None
        try:
            if g is not None:
                evt.wait(max(0.0, min(25.0, t_end - time.time())))
                g.release()
                released = True
            try:
                p.wait(timeout=max(0.0, t_end - time.time()))
            except subprocess.TimeoutExpired:
                if handle is None:
                    p.kill()
                    p.wait()
                raise
        finally:
            if not released:
                g.release()
            if p.poll() is not None:
                for t in ts:
                    t.join(10)
                self._done(p)
        return p.returncode, "".join(out) + "".join(err), up[0]

    def _call(self, host, cmd, timeout, handle=None):
        """(rc, output) of cmd on host. The session rides a master connection (or a direct ssh); a setup that the host refused or the network
        failed (nothing ran: no UP line) is retried with full-jitter backoff for up to CONNECT_BUDGET s within the timeout; handle["lost"]
        marks a session dropped after its command started, handle["setup_failed"] a setup that never got through."""
        t_end = time.time() + timeout
        t_ref, k = None, 0
        self.known.add(host)
        while True:
            m = None
            if self.pool is not None and not self.pool.disabled:
                m = self.pool.acquire(host, min(t_end, time.time() + 120.0))
            if m is None and self.pool is not None and not self.pool.disabled:
                rc, out, up = 255, f"mux master: no session ({self.pool.why.get(host) or 'none free in time'})", False
            else:
                argv = self._argv_mux(m, host, f"echo {UP}; {cmd}") if m is not None else self._argv(host, f"echo {UP}; {cmd}")
                try:
                    rc, out, up = self._exec(argv, host, t_end, handle, direct=m is None)
                except subprocess.TimeoutExpired:
                    if m is not None:
                        self.pool.release(m, retire=True)          # its client is killed: the host may keep the session a while
                    raise
                if m is not None:
                    self.pool.release(m, retire=bool(handle and handle.get("killed")) or (not up and rc == 255 and "open failed" in out))
            if not up and rc == 255 and OFFLINE.search(out) and not (handle is not None and handle.get("killed")):
                waited, was_offline = self.wait_online(host)
                if was_offline:                          # the PC's network, not the host: try again, the outage not counted against the call
                    t_end += waited
                    t_ref, k = None, 0
                    continue
                # the PC is online: this host's own name or route failed -> the ordinary setup retry below
            if up or rc != 255 or not SETUP_FAIL.search(out):
                # (6 Nov) a mux session whose master the host closed can exit 0: at 00:27:39 every actor session on all 4 hosts ended
                # "Connection to <host> closed by remote host" with rc 0 and no result marker, all 81 counted as failures and every host
                # was quarantined for 300 s. Lost = the session was up, the output shows the drop and the command's result never came
                if up and (rc == 255 or RESULT not in out) and (LOST.search(out) or OFFLINE.search(out)):
                    self.counts["lost"] += 1
                    if handle is not None:
                        handle["lost"] = True
                return rc, out
            now = time.time()
            t_ref = t_ref or now
            if now - t_ref >= CONNECT_BUDGET or now >= t_end or (handle is not None and handle.get("killed")):
                self.counts["setup_failed"] += 1
                if handle is not None:
                    handle["setup_failed"] = True
                return rc, out
            self.counts["setup_retries"] += 1
            time.sleep(min(random.uniform(0.0, min(BACKOFF_CAP, BACKOFF_BASE * 2 ** k)), max(0.0, t_end - now)))
            k += 1

    def _popen(self, argv, **kw):
        p = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **kw)
        with self.lock:
            self.live.add(p)
        return p

    def _done(self, p):
        with self.lock:
            self.live.discard(p)

    def quick(self, host, script, timeout=120):
        """(rc, stdout) of a short script, no pid tracking."""
        try:
            return self._call(host, f'bash -c "$(echo {b64script(script)} | base64 -d)"', timeout)
        except subprocess.TimeoutExpired:
            return 255, "ssh timeout"

    def run(self, host, script, pidfile, timeout, handle):
        try:
            return self._call(host, self.wrap(script, pidfile), timeout, handle)
        except subprocess.TimeoutExpired:
            self.kill(host, pidfile, handle)
            p = handle.get("proc")
            if p is not None:
                try:
                    p.wait(30)
                except subprocess.TimeoutExpired:
                    pass
                self._done(p)
            return 255, "timeout"

    def kill(self, host, pidfile, handle):
        """Kill ONE attempt: its remote process group by the exact pid in pidfile, then the local ssh."""
        handle["killed"] = True
        self.quick(host, self.kill_script(pidfile), 60)
        p = handle.get("proc")
        if p is not None and p.poll() is None:
            p.kill()

    def kill_many_script(self, pidfiles):
        """Every attempt's process group (exact pids from the pidfiles) TERMed, 2 s, the survivors KILLed: one wait for all of them."""
        qs = " ".join(shlex.quote(p) for p in pidfiles)
        return (f'for f in {qs}; do P=$(cat "$f" 2>/dev/null); [ -n "$P" ] && kill -TERM -- -$P 2>/dev/null; done; sleep 2; '
                f'for f in {qs}; do P=$(cat "$f" 2>/dev/null); [ -n "$P" ] && kill -KILL -- -$P 2>/dev/null; done; true')

    def kill_many(self, host, items, after=""):
        """Kill several attempts on ONE host with one ssh (items: (pidfile, handle)), `after` run there once they are dead, then the local
        ssh processes.  (smoke1, 4 Nov: one kill() per attempt, serially, took 7 s each: 32 games 3.5 min to stop.)"""
        for _, handle in items:
            handle["killed"] = True
        if items:
            self.quick(host, self.kill_many_script([pf for pf, _ in items]) + (f"; {after}" if after else ""), 180)
        for _, handle in items:
            p = handle.get("proc")
            if p is not None and p.poll() is None:
                p.kill()

    def relay(self, src, src_script, dst, dst_script, timeout=900):
        """src_script writes a tar stream to stdout; dst_script reads it from stdin.  Through the PC (the hosts do not ssh each other)."""
        a = subprocess.Popen(self._argv(src, f'bash -c "$(echo {b64script(src_script)} | base64 -d)"'), stdin=subprocess.DEVNULL,
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        with self.lock:
            self.live.add(a)
        b = subprocess.Popen(self._argv(dst, f'bash -c "$(echo {b64script(dst_script)} | base64 -d)"'), stdin=a.stdout, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        with self.lock:
            self.live.add(b)
        a.stdout.close()
        try:
            out, err = b.communicate(timeout=timeout)
            a.wait(timeout=60)
            return (b.returncode or a.returncode), (err or "")[-300:]
        except subprocess.TimeoutExpired:
            a.kill()
            b.kill()
            return 255, "relay timeout"
        finally:
            self._done(a)
            self._done(b)

    PROGRESS_SH = ("now=$(date +%s); for f in $(find /scratch/user/gate -path '*/work/*.session.json.samples.jsonl' -mmin -60 2>/dev/null); do "
                   "t=$(tail -n 1 $f | grep -o '\"t\":[0-9.]*' | cut -d: -f2); echo \"P $f $t\"; done; "
                   "awk '/MemTotal/{a=$2}/MemAvailable/{b=$2}END{print \"M\", b/a}' /proc/meminfo")

    def progress(self, host):
        """({samples file: game second reached}, MemAvailable share) of the host's games (the progress the slot controller follows), None when the host
        did not answer.  The game second of a running game is the last "t" of its session samples."""
        try:
            rc, out = self.quick(host, self.PROGRESS_SH, 60)
            files, mem = {}, 1.0
            for ln in out.splitlines():
                p = ln.split()
                if len(p) == 3 and p[0] == "P":
                    files[p[1]] = float(p[2])
                elif len(p) == 2 and p[0] == "M":
                    mem = float(p[1])
            return files, mem
        except Exception:
            return None

    def capacity(self, host):
        """tools/host_capacity.py run on the host (sent over ssh, stdlib only): {nproc, ours, other_normal, other_idle, free_for_us, ours_runnable}
        in cores, from two samples of the per-thread CPU ticks.  NEVER the load average (it counts runnable idle-class threads, so a host with 100
        free cores reads "full"); capacity = cores not used by us or by normal-priority others.  None when the host did not answer.
        (7 Nov) The script travels zlib-compressed: quick() base64s the command again, and the plain 4.5 KB file passed the ~8 KB limit of the
        ssh command, so every probe failed from 22:10 on and the slot controller fell back to rates (hosta 88 -> 20 'backoff')."""
        try:
            src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools", "host_capacity.py"), "rb").read()
            rc, out = self.quick(host, capacity_command(src), 60)
            return json.loads(out.strip().splitlines()[-1])
        except Exception:
            return None

    def kill_all_local(self):
        with self.lock:
            procs = list(self.live)
        for p in procs:
            try:
                if p.poll() is None:
                    p.kill()
            except Exception:
                pass
        if self.pool is not None:
            self.pool.close_all()


class LocalRunner(SSHRunner):
    """Tests: every 'host' is this machine (bash -c); same interface, same wrap, same kill by pid group."""

    flock_cmd = ""

    def __init__(self, *a, **kw):
        kw.setdefault("mux", False)
        super().__init__(*a, **kw)
        self.gates = collections.defaultdict(lambda: Gate(64, 0.0))

    def wrap(self, script, pidfile):
        inner = f"mkdir -p {shlex.quote(os.path.dirname(pidfile))}; echo $$ > {shlex.quote(pidfile)}\n{script}"
        return f'bash -c "$(echo {b64script(inner)} | base64 -d)"'

    def kill_script(self, pidfile):
        q = shlex.quote(pidfile)
        # no setsid / pkill in git bash: kill the pid and, recursively, its children (ps columns: PID PPID ...)
        return ("k() { for c in $(ps | awk -v p=$1 '$2==p{print $1}'); do k $c; done; kill -KILL $1 2>/dev/null; }; "
                f'P=$(cat {q} 2>/dev/null); [ -n "$P" ] && k $P; true')

    def kill_many_script(self, pidfiles):
        return "; ".join(self.kill_script(p) for p in pidfiles) or "true"

    def _argv(self, host, cmd):
        return ["bash", "-c", cmd]

    def capacity(self, host):
        return {"nproc": 64, "ours": 0.0, "other_normal": 0.0, "other_idle": 0.0, "free_for_us": 63.0}


START_GAP = 0.5       # seconds between two attempt starts on one host
BACKOFF_FRAC = 0.6      # a window's throughput under this share of the recent peak (at no more slots than now) = someone else took cores
HIST_N = 8              # windows in the peak (max) filter


def backoff_needed(hist, rate, cur, frac=BACKOFF_FRAC):
    """BBR-style: hist = [(rate, slots)] of recent windows.  True when this window's rate is under frac * the best rate seen
    with no more slots than now (so the drop is not just fewer slots).  Needs >= 2 windows of history."""
    peers = [r for r, c in hist if c <= cur]
    return len(hist) >= 2 and bool(peers) and max(peers) > 0 and rate < frac * max(peers)


class Dispatcher:
    def __init__(self, hosts, runner=None, caps=None, start=None, mins=None, log_path=None, job=None, label="", total=None,
                 backups=True, adapt=True, window=120.0, backup_after=90.0, log=print, on_final=None, poll=0.5, serve=False, pctl=None):
        """hosts: list of names.  caps/start/mins: {cls: {host: n}} slot limits and starting counts."""
        self.hosts = list(hosts)
        self.runner = runner or SSHRunner()
        self.caps, self.start, self.mins = caps or {}, start or {}, mins or {}
        self.log_path, self.job, self.label, self.total = log_path, job, label, total
        self.backups, self.adapt, self.window, self.log = backups, adapt, window, log
        self.backup_after = backup_after
        self.pctl = pctl                      # bot.slot_ctl.ProgressSlots: game slots follow measured PROGRESS (flag --progress-controller); post slots keep the old controller
        self.prog_seen = {}                   # host -> {samples file: highest game second seen}: cumulative progress survives deleted files
        self.on_final = on_final
        self.poll = poll
        self.serve = serve                    # long-lived: run() waits for close() instead of ending when the pool is empty
        self.jobs = {}                        # job id -> Job
        self.job_seq = itertools.count()
        self.spawned = {}                     # (host, cls) -> slot threads started
        self.threads = []
        self.cond = threading.Condition()
        self.heap, self.tasks, self.seq = [], {}, itertools.count()
        self.running = 0
        self.target = {}                      # (host, cls) -> current slot count
        self.active = {}                      # (host, cls) -> running attempts
        self._start_at = {}                   # host -> when the next attempt may start (START_GAP apart: 88 simultaneous ssh starts overran hosta's sshd MaxStartups, kex errors, quarantine)
        self.extra_active = {}                # host -> games of OTHER dispatchers on the host (the actors', set by the daemon): cores per slot = ours / ALL our games
        self.pinned = set()                   # (host, cls) whose slot count was set by hand (set_slots): the controller skips them
        self.dead_hosts = {}                  # host -> time until which no new attempts start (consecutive failures)
        self.quar_t = {}                      # host -> when it was last quarantined (the controller skips that window)
        self.starts = {}                      # (host, cls) -> attempts started in this controller window
        self.win_t0 = time.time()             # start of the controller's current window
        self.fail_streak = {h: 0 for h in self.hosts}
        self.stats = {}                       # (host, kind) -> [n, seconds]
        self.kind_secs = {}                   # kind -> [durations of committed attempts]
        self.win = {}                         # (host, cls) -> [weight done in this window]
        self.staged = {}                      # (owner, host, key) -> True: inputs already copied
        self.stage_lock = threading.Lock()
        self.stop = False
        self.t0 = time.time()
        self.events = []
        self.capacity_seen = {}
        self.cleaning = 0                 # backup losers still being killed / cleaned: run() does not return before they are gone
        self.n_done = self.n_failed = 0
        self.attempt_seq = itertools.count()
        self.run_id = str(int(time.time()))     # commit markers are per run: an earlier run's marker must not skip this run's commit
        self.ctl_beat, self.ctl_errors, self.ctl_thread = 0.0, 0, None

    # ------------------------------------------------------------------ pool
    @staticmethod
    def _key(t):
        """Key of a task in the one pool: its own id for the default job, job-prefixed otherwise (two jobs both have a game 0)."""
        return t.id if t.job == "main" else f"{t.job}/{t.id}"

    def _job(self, jid):
        j = self.jobs.get(jid)
        if j is None:
            j = self.jobs[jid] = Job(jid, seq=next(self.job_seq), t0=time.time(), on_final=self.on_final if jid == "main" else None)
        return j

    def add(self, tasks, job="main"):
        with self.cond:
            self._job(job)
            for t in tasks:
                t.job = job
                k = self._key(t)
                if k in self.tasks:
                    raise ValueError(f"duplicate task {t.id}")
                self.tasks[k] = t
                heapq.heappush(self.heap, (-t.prio, next(self.seq), k))
            self.cond.notify_all()

    # ------------------------------------------------------------------ jobs (one engine, many jobs)
    def submit_job(self, jid, tasks, on_final=None, prio=0.0, weight=1.0, hosts=None, label=""):
        """Register a job and queue its tasks (task ids are global: the caller prefixes them with the job id).  Returns the Job."""
        with self.cond:
            if jid in self.jobs:
                raise ValueError(f"duplicate job {jid}")
            j = self._job(jid)
            j.on_final, j.prio, j.weight, j.label = on_final, prio, max(float(weight), 1e-6), label
            j.hosts = None if hosts is None else set(hosts)
            self._emit(ev="job_submit", job=jid, prio=prio, weight=weight, hosts=sorted(j.hosts) if j.hosts else None, tasks=len(tasks))
        self.add(tasks, jid)
        with self.cond:
            self._job_settle(j)
        return j

    def wait_job(self, jid, timeout=None):
        j = self.jobs[jid]
        j.event.wait(timeout)
        return j.state

    def _job_tasks(self, jid):
        return [t for t in self.tasks.values() if t.job == jid]

    def _job_settle(self, j):
        """Under self.cond: a job ends when none of its tasks is pending or running (a cancelled job: when its last running attempt has ended)."""
        if j.event.is_set():
            return
        if any(t.state in ("pending", "running") for t in self._job_tasks(j.id)):
            return
        if j.state == "active":
            j.state = "done"
        j.t_end = time.time()
        j.event.set()
        self._emit(ev="job_end", job=j.id, state=j.state, done=j.n_done, failed=j.n_failed)
        self.cond.notify_all()

    def cancel_job(self, jid, kill=False):
        """Cancel a job: its queued tasks are dropped at once and no result of it is committed or scored (on_final is not called again).  Games
        already running are left to finish unless kill=True (an SPRT decision: the rest is useless and the slots go to the other jobs)."""
        victims = []
        with self.cond:
            j = self.jobs[jid]
            if j.state != "active":
                return j.state
            j.state = "cancelled"
            for t in self._job_tasks(jid):
                if t.state == "pending":
                    t.state, t.reason = "cancelled", "job cancelled"
                elif t.state == "running" and kill:
                    for a in t.live.values():
                        a.cancelled = True
                        victims.append(a)
            self._emit(ev="job_cancel", job=jid, kill=kill, running=sum(1 for t in self._job_tasks(jid) if t.state == "running"))
            self._job_settle(j)
            self.cond.notify_all()
        if victims:
            threading.Thread(target=self._kill_attempts, args=(victims,), daemon=True).start()
        return "cancelled"

    def _kill_attempts(self, victims):
        self._kill_batch(victims, task_cleanup=True)

    def _kill_batch(self, victims, task_cleanup=True, timeout=300.0):
        """Kill attempts by their pid groups: ONE ssh per host for all of its attempts (runner.kill_many), the hosts in parallel; each attempt's
        stage folder (and with task_cleanup the task's cleanup) removed in the same call.  A runner without kill_many: one kill per attempt."""
        by = {}
        for a in victims:
            by.setdefault(a.host, []).append(a)
        km = getattr(self.runner, "kill_many", None)

        def after(h, a):
            sd = f"{a.task.root}/stage/{a.name}"
            return f"rm -rf {shlex.quote(sd)}" + (f"; {a.task.cleanup(h, sd)}" if task_cleanup and a.task.cleanup else "")

        def one(h, al):
            try:
                if km is not None:
                    km(h, [(f"{a.task.root}/stage/{a.name}/pid", a.handle) for a in al], "; ".join(after(h, a) for a in al))
                    return
                for a in al:
                    self.runner.kill(h, f"{a.task.root}/stage/{a.name}/pid", a.handle)
                    self.runner.quick(h, after(h, a), 120)
            except Exception:
                pass
        th = [threading.Thread(target=one, args=(h, al), daemon=True) for h, al in by.items()]
        for t in th:
            t.start()
        t_end = time.time() + timeout
        for t in th:
            t.join(max(0.0, t_end - time.time()))

    def job_status(self):
        with self.cond:
            out = []
            for j in sorted(self.jobs.values(), key=lambda x: x.seq):
                ts = self._job_tasks(j.id)
                run_h = {}
                for t in ts:
                    if t.state == "running":
                        for a in t.live.values():
                            run_h[a.host] = run_h.get(a.host, 0) + 1
                out.append({"job": j.id, "label": j.label, "state": j.state, "prio": j.prio, "weight": j.weight,
                            "pending": sum(t.state == "pending" for t in ts), "running": sum(t.state == "running" for t in ts),
                            "done": j.n_done, "failed": j.n_failed, "running_by_host": run_h,
                            "secs": round((j.t_end or time.time()) - j.t0)})
            return out

    def host_status(self):
        with self.cond:
            return {h: {c: {"slots": self.target.get((h, c), 0), "running": self.active.get((h, c), 0)} for c in ("game", "post") if (h, c) in self.target}
                    for h in self.hosts}

    # ------------------------------------------------------------------ hosts join and leave a live run
    def add_host(self, host, caps, start=None, mins=None):
        """A host joins (or comes back).  caps/start/mins: {cls: n}.  Slots start at `start` and move only by measured throughput."""
        with self.cond:
            if host not in self.hosts:
                self.hosts.append(host)
            self.fail_streak.setdefault(host, 0)
            self.dead_hosts.pop(host, None)
            for cls, n in caps.items():
                self.caps.setdefault(cls, {})[host] = n
                self.start.setdefault(cls, {})[host] = min(n, (start or {}).get(cls, n))
                self.mins.setdefault(cls, {})[host] = (mins or {}).get(cls, 1)
                self.target[(host, cls)] = self.start[cls][host]
                if self.pctl is not None and cls == "game":          # a restart begins at the host's last-known-good capacity
                    self.target[(host, cls)] = self.pctl.initial((host, cls), self.target[(host, cls)], self.mins[cls][host], self.caps[cls][host])
            self._emit(ev="host_join", host=host, caps=caps)
        self._spawn_slots(host)

    def set_slots(self, host, cls, n):
        """Live slot override: `n` slots of the class on the host (raised above the cap when needed: more slot threads start), pinned, so the
        controller leaves it alone.  n = "auto" gives the host back to the controller.  Running attempts are never touched."""
        with self.cond:
            if host not in self.hosts or (host, cls) not in self.target:
                raise KeyError(f"{host}/{cls}")
            old = self.target[(host, cls)]
            if n == "auto":
                self.pinned.discard((host, cls))
                lo, hi = self.mins.get(cls, {}).get(host, 1), self.caps.get(cls, {}).get(host, 1)
                new = max(lo, min(hi, self.start.get(cls, {}).get(host, lo)))      # the floor, never 0
                if self.pctl is not None and cls == "game":
                    new = max(new, self.pctl.initial((host, cls), new, lo, hi))   # or the saved capacity if higher
                if old < new:
                    self.target[(host, cls)] = new
                self._emit(ev="slots", host=host, cls=cls, old=old, new=max(old, new), why="auto")
                self.cond.notify_all()
                res = max(old, new)
            else:
                res = None
        if res is not None:
            self._spawn_slots(host)
            return res
        with self.cond:
            n = max(0, int(n))
            if n > self.caps.get(cls, {}).get(host, 0):
                self.caps.setdefault(cls, {})[host] = n
            self.target[(host, cls)] = n
            self.pinned.add((host, cls))
            self._emit(ev="slots", host=host, cls=cls, old=old, new=n, why="override")
            self.cond.notify_all()
        self._spawn_slots(host)
        return n

    def remove_host(self, host, kill=False):
        """A host leaves: no new attempt starts there; running ones finish (kill=True: they are killed and their tasks go back to the pool)."""
        victims = []
        with self.cond:
            for key in [k for k in self.target if k[0] == host]:
                self.target[key] = 0
            if kill:
                for t in self.tasks.values():
                    for a in t.live.values():
                        if a.host == host and not a.committing:
                            victims.append(a)
            self._emit(ev="host_leave", host=host, kill=kill)
            self.cond.notify_all()
        if victims:
            threading.Thread(target=self._kill_attempts, args=(victims,), daemon=True).start()

    def _spawn_slots(self, host):
        for cls, per in self.caps.items():
            n = per.get(host, 0)
            have = self.spawned.get((host, cls), 0)
            for i in range(have, n):
                th = threading.Thread(target=self._slot, args=(host, cls, i), daemon=True)
                th.start()
                self.threads.append(th)
            self.spawned[(host, cls)] = max(have, n)

    def close(self):
        """Serve mode: end run()."""
        with self.cond:
            self.serve = False
            self.stop = True
            self.cond.notify_all()

    def _emit(self, **kw):
        kw["t"] = round(time.time() - self.t0, 2)
        self.events.append(kw)
        if self.log_path:
            try:
                with open(self.log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(kw) + "\n")
            except OSError:
                pass

    def _slots_ok(self, host, cls):
        return self.active.get((host, cls), 0) < self.target.get((host, cls), 0) and time.time() >= self.dead_hosts.get(host, 0)

    def _alive_hosts(self, cls):
        now = time.time()
        return [h for h in self.hosts if self.target.get((h, cls), 0) > 0 and now >= self.dead_hosts.get(h, 0)]

    def _host_speed(self, cls):
        """host -> relative game speed (1.0 = the mean): per kind, the mean seconds of that kind on the host against its mean over all hosts."""
        by_kind = {}
        for (h, k), (n, s) in self.stats.items():
            if n:
                by_kind.setdefault(k, {})[h] = (n, s)
        num, den = {}, {}
        for k, hs in by_kind.items():
            tn, ts = sum(n for n, _ in hs.values()), sum(s for _, s in hs.values())
            if tn < 3 or ts <= 0:
                continue
            m = ts / tn
            for h, (n, s) in hs.items():
                if n >= 2:
                    num[h] = num.get(h, 0.0) + n
                    den[h] = den.get(h, 0.0) + n * (s / n) / m
        return {h: num[h] / den[h] for h in num if den[h] > 0}

    def _defer_to_better(self, host, cls):
        """(6 Nov) placement: a pending game goes to the host with the most free capacity first, weighted by its measured speed.  Under self.cond."""
        from bot import slot_ctl
        hosts = self._alive_hosts(cls)
        if host not in hosts or len(hosts) < 2:
            return False
        sp = self._host_speed(cls)
        scores, free = {}, {}
        for h in hosts:
            free[h] = max(0, self.target.get((h, cls), 0) - self.active.get((h, cls), 0))
            scores[h] = slot_ctl.placement_score(self.capacity_seen.get(h), sp.get(h, 1.0), free[h])
        mine = scores.get(host, 0.0)
        better = [h for h in hosts if h != host and free[h] > 0 and (scores[h] > mine or (scores[h] == mine and h < host))]
        if not better:
            return False
        pend = 0
        for t in self.tasks.values():
            if t.state != "pending" or t.cls != cls:
                continue
            j = self.jobs.get(t.job)
            if j is None or j.state != "active" or (j.hosts is not None and host not in j.hosts) or host in t.avoid:
                continue
            if not any((j.hosts is None or g in j.hosts) and g not in t.avoid for g in better):
                return False                     # a game only this host may take (the others are avoided / excluded): never held back
            pend += 1
        return slot_ctl.should_defer(host, scores, free, pend)

    def _pick(self, host, cls):
        """Next pending task of the class for this host: the job first (strict priority tier, then the job with the fewest running attempts per
        unit of weight = fair share; a job whose hosts exclude this one is skipped), inside the job the highest-priority task (a task that failed
        on this host waits for another host while one is alive).  Else a backup of the oldest slow running task of another host.  Under self.cond."""
        items, best = [], {}
        while self.heap:
            item = heapq.heappop(self.heap)
            t = self.tasks[item[2]]
            if t.state != "pending":
                continue
            items.append(item)
            j = self.jobs.get(t.job)
            if j is None or j.state != "active" or t.cls != cls or (j.hosts is not None and host not in j.hosts):
                continue
            if host in t.avoid and any(h not in t.avoid for h in self._alive_hosts(cls)):
                continue
            best.setdefault(t.job, item)
        got = None
        if best:
            run = {}
            for t in self.tasks.values():
                if t.state == "running" and t.cls == cls:
                    run[t.job] = run.get(t.job, 0) + 1
            jid = min(best, key=lambda k: (-self.jobs[k].prio, run.get(k, 0) / self.jobs[k].weight, self.jobs[k].seq))
            items.remove(best[jid])
            got = self.tasks[best[jid][2]]
            got.state = "running"        # claimed now, under the lock: the next slot's pick must see this job's share (else 4 slots all take job a)
        for it in items:
            heapq.heappush(self.heap, it)
        if got is not None:
            return got, False
        if not self.backups:
            return None, False
        pending_cls = any(self.tasks[i].state == "pending" and self.tasks[i].cls == cls and self.jobs[self.tasks[i].job].state == "active" for _, _, i in self.heap)
        if pending_cls:
            return None, False
        best = None
        now = time.time()
        # (15:35 bench: backups at 1.3 x median re-ran 70 of 140 attempts and slowed the real work on the contended hosts) a backup is for the
        # straggler only: it has run 2 x the kind's median (and backup_after), and at most 1/8 of the class's slots run as backups at once
        slots = sum(v for (h, c), v in self.target.items() if c == cls)
        if sum(1 for t in self.tasks.values() if t.state == "running" and t.cls == cls and len(t.live) >= 2) >= max(1, slots // 8):
            return None, False
        for t in self.tasks.values():
            if t.state != "running" or t.cls != cls or not t.backup or not t.live or len(t.live) >= 2 or self.jobs[t.job].state != "active" or (self.jobs[t.job].hosts is not None and host not in self.jobs[t.job].hosts) or host in {a.host for a in t.live.values()} or host in t.avoid:
                continue
            a = min(t.live.values(), key=lambda x: x.t0)
            el = now - a.t0
            d = self.kind_secs.get(t.kind, [])
            thr = max(self.backup_after, 2.0 * statistics.median(d)) if len(d) >= 3 else self.backup_after
            if el >= thr and (best is None or el > best[0]):
                best = (el, t)
        return (best[1], True) if best else (None, False)

    def _finished(self):
        return not self.heap_has_pending() and self.running == 0

    def heap_has_pending(self):
        return any(t.state == "pending" for t in self.tasks.values())

    # ------------------------------------------------------------------ one attempt
    def _stage_in(self, t, host, att):
        ins = t.inputs() if t.inputs else []
        for owner, rels in ins:
            if owner == host or not rels:
                continue
            key = (owner, host, t.root, tuple(sorted(rels)))
            with self.stage_lock:
                if self.staged.get(key):
                    continue
            q = " ".join(rels)               # raw shell words: the builder quotes, and may use globs
            src = f"cd {shlex.quote(t.root)} && tar cf - {q}"
            dst = f"mkdir -p {shlex.quote(t.root)}/stage_in/{owner} && tar xf - -C {shlex.quote(t.root)}/stage_in/{owner}"
            rc, err = self.runner.relay(owner, src, host, dst)
            if rc:
                return f"stage-in {owner}->{host} failed rc={rc} {err}"
            with self.stage_lock:
                self.staged[key] = True
        return ""

    def _inputs_dir(self, t, host, owner_of_file):
        return f"{t.root}/stage_in/{owner_of_file}" if owner_of_file != host else t.root

    def _commit(self, t, att):
        """Copy the attempt's out/ and merge/ to the owner and put them in place (flock, idempotent).  Returns an error string or ''."""
        host = att.host
        owner = t.owner(host) if t.owner else host
        ad = f"{t.root}/stage/{att.name}"
        place = f"""set -e
R={shlex.quote(t.root)}; S=$R/stage/{att.name}; mkdir -p $R/.committed
echo {b64script(MERGE_PY)} | base64 -d > $S/merge.py
{self.runner.flock_cmd}
if [ ! -e $R/.committed/{shlex.quote(t.id + '.' + self.run_id)} ]; then
  if [ -d $S/out ]; then cp -a $S/out/. $R/; fi
  if [ -d $S/merge ]; then
    cd $S/merge
    for f in $(find . -type f); do
      f=${{f#./}}; mkdir -p $R/$(dirname $f)
      case $f in
        *.jsonl) touch $R/$f; awk 'FILENAME==ARGV[1]{{s[$0]=1;next}} !($0 in s){{print;s[$0]=1}}' $R/$f $f >> $R/$f;;   # append-only and idempotent: a line already in the file (same game, same row: games are deterministic per seed) is never appended twice, whatever run or attempt delivers it
        *.json) python3 $S/merge.py $f $R/$f;;
        *) cp -a $f $R/$f;;
      esac
    done
  fi
  touch $R/.committed/{shlex.quote(t.id + '.' + self.run_id)}
fi
rm -rf $S
"""
        if owner == host:
            rc, out = self.runner.quick(host, place, 300)
            if rc:
                return f"commit on {host} rc={rc}: {out[-200:]}"
        else:
            src = f"cd {shlex.quote(ad)} && tar cf - ."
            dst = f"mkdir -p {shlex.quote(ad)} && tar xf - -C {shlex.quote(ad)} || exit 1\n" + place
            rc, err = self.runner.relay(host, src, owner, dst)
            if rc:
                return f"commit relay {host}->{owner} rc={rc}: {err}"
            self.runner.quick(host, f"rm -rf {shlex.quote(ad)}", 60)
        if t.final_check:
            rc, out = self.runner.quick(owner, t.final_check(owner), 300)
            if rc:
                self.runner.quick(owner, f"rm -f {shlex.quote(t.root)}/.committed/{shlex.quote(t.id + '.' + self.run_id)}", 60)
                return f"final check on {owner} rc={rc}: {out[-200:]}"
        t.owner_host = owner
        return ""

    def _attempt(self, t, host, backup):
        name = f"{t.id.replace(':', '_').replace(',', '_')}.{host}.{next(self.attempt_seq)}"
        att = Attempt(name, t, host, time.time())
        with self.cond:
            if t.state == "done":
                return
            if self.jobs[t.job].state == "cancelled" and not backup:      # cancelled between the pick and the start
                t.state, t.reason = "cancelled", "job cancelled"
                self._job_settle(self.jobs[t.job])
                return
            t.state = "running"
            t.live[name] = att
            t.attempts += 0 if backup else 1
            self.running += 1
            self.active[(host, t.cls)] = self.active.get((host, t.cls), 0) + 1
            self.starts[(host, t.cls)] = self.starts.get((host, t.cls), 0) + 1
        ad = f"{t.root}/stage/{name}"
        err, out, rc = "", "", None
        t_start = time.time()
        try:
            err = self._stage_in(t, host, att)
            if not err and not att.cancelled:
                script = (f"set +e; A={shlex.quote(ad)}; mkdir -p $A/out $A/merge\n( {t.script(host, ad)} )\nR=$?\nC=99\n"
                          f"if [ $R = 0 ]; then ( {t.check(host, ad)} )\nC=$?\nfi\necho \"{RESULT} $R $C\"\n")
                rc, out = self.runner.run(host, script, f"{ad}/pid", t.timeout, att.handle)
                got = [ln for ln in out.splitlines() if ln.startswith(RESULT)]
                if att.cancelled or self.jobs[t.job].state == "cancelled":
                    err = "cancelled"
                elif rc != 0 or not got:
                    err = f"ssh/run rc={rc}, no result marker: {_why(out)}"
                else:
                    r, c = got[-1].split()[1:3]
                    if r != "0":
                        err = f"command rc={r}: {_why(out)}"
                    elif c != "0":
                        err = f"output check failed rc={c}: {_why(out)}"
            if not err:
                with self.cond:            # the first attempt that passes its check commits; the others are discarded
                    if t.state == "done" or att.cancelled or self.jobs[t.job].state == "cancelled":
                        err = "cancelled"
                    else:
                        att.committing = True
                if not err:
                    err = self._commit(t, att)
                    if err:
                        att.committing = False
        except Exception as e:                                   # never a silent "done"
            err = f"exception {type(e).__name__}: {e}"
        dur = time.time() - t_start
        losers = []
        with self.cond:
            t.live.pop(name, None)
            self.running -= 1
            self.active[(host, t.cls)] -= 1
            if err == "cancelled":
                if not t.live and t.state == "running" and self.jobs[t.job].state == "cancelled":
                    t.state, t.reason = "cancelled", "job cancelled"
            elif err:
                t.avoid.add(host)
                # (5 Nov) a session the network dropped after its command started is not the host's failure (one drop failed every host's
                # games at once); a refused setup never gets here unless CONNECT_BUDGET ran out (the runner retries it)
                lost = bool(att.handle.get("lost")) and t.lost < MAX_LOST
                if lost:
                    t.lost += 1
                    if not backup:
                        t.attempts -= 1              # the network dropped it after it started: not one of the task's MAX_ATTEMPTS
                else:
                    self.fail_streak[host] = self.fail_streak.get(host, 0) + 1
                if self.fail_streak.get(host, 0) >= 6:
                    self.dead_hosts[host] = time.time() + 300
                    self.quar_t[host] = time.time()
                    self.fail_streak[host] = 0
                    self._emit(ev="host_quarantine", host=host)
                if t.state != "done":
                    if t.live:
                        pass                                       # a backup is still running: it may succeed
                    elif t.attempts >= MAX_ATTEMPTS:
                        t.state, t.reason = "failed", err
                        self.n_failed += 1
                        self._final(t, False)
                    else:
                        t.state = "pending"
                        heapq.heappush(self.heap, (-t.prio - 0.5, next(self.seq), self._key(t)))     # a retry goes first
            else:
                self.fail_streak[host] = 0
                t.state, t.host, t.t_done = "done", host, time.time()
                self.n_done += 1
                self.kind_secs.setdefault(t.kind, []).append(dur)
                s = self.stats.setdefault((host, t.kind), [0, 0.0])
                s[0] += 1
                s[1] += dur
                self.win.setdefault((host, t.cls), [0.0])[0] += t.weight
                losers = list(t.live.values())
                self.cleaning += len(losers)
                for a in losers:
                    a.cancelled = True
                self._final(t, True)
            self._job_settle(self.jobs[t.job])
            self._emit(ev="attempt", task=t.id, kind=t.kind, host=host, secs=round(dur, 2), ok=not err, backup=backup,
                       err=("" if not err else err[:1200]), **({"lost": True} if att.handle.get("lost") else {}),
                       **({"setup_failed": True} if att.handle.get("setup_failed") else {}))
            self.cond.notify_all()
        for a in losers:
            self.runner.kill(a.host, f"{t.root}/stage/{a.name}/pid", a.handle)
            self.runner.quick(a.host, f"rm -rf {shlex.quote(t.root)}/stage/{a.name}; " + (t.cleanup(a.host, f"{t.root}/stage/{a.name}") if t.cleanup else "true"), 120)
            self._emit(ev="backup_loser", task=t.id, host=a.host)
            with self.cond:
                self.cleaning -= 1
                self.cond.notify_all()
        if err and (err != "cancelled" or self.jobs[t.job].state == "cancelled"):
            # a lost session's command may still run there (its pipe to sshd outlives the PC's side): killed by its exact pid first, never
            # left a ghost with its folder gone (quick() waits out an offline PC)
            kill = f"{self.runner.kill_script(f'{ad}/pid')}; " if att.handle.get("lost") else ""
            self.runner.quick(host, kill + f"rm -rf {shlex.quote(ad)}; " + (t.cleanup(host, ad) if t.cleanup else "true"), 120)

    def _final(self, t, ok):
        """Terminal state of a task (under self.cond): the builder may add the tasks that depend on it."""
        j = self.jobs[t.job]
        if ok:
            j.n_done += 1
        else:
            j.n_failed += 1
        if j.on_final and j.state == "active":
            new = j.on_final(t, ok) or []
            for n in new:
                if j.state != "active":          # the callback stopped its own job (an SPRT decision): nothing more is queued
                    break
                n.job = t.job
                self.tasks[self._key(n)] = n
                heapq.heappush(self.heap, (-n.prio, next(self.seq), self._key(n)))

    # ------------------------------------------------------------------ slots, adaptation, progress
    def _slot(self, host, cls, idx):
        # (5 Nov) a slot thread NEVER dies: _pick raised ValueError (min() of an empty `live`) in the live daemon, 116 times, and every raise killed
        # that slot for good (hostc 0/11, hosta 1/32 slots running with 21 tasks pending).  Any exception is logged and the slot goes on.
        while True:
            t = None
            try:
                with self.cond:
                    while True:
                        if self.stop:
                            return
                        if idx < self.target.get((host, cls), 0) and self._slots_ok(host, cls) and not self._defer_to_better(host, cls):
                            t, bk = self._pick(host, cls)
                            if t is not None:
                                break
                        if self._finished() and not self.heap_has_pending() and not self.serve:
                            return
                        self.cond.wait(self.poll)
                with self.cond:
                    now = time.time()
                    at = max(now, self._start_at.get(host, 0.0)) if cls == "game" else now      # game starts only (post tasks are few)
                    if cls == "game":
                        self._start_at[host] = at + START_GAP
                if at > now:
                    time.sleep(at - now)
                self._attempt(t, host, bk)
            except Exception as e:
                self._emit(ev="slot_error", host=host, cls=cls, idx=idx, err=f"{type(e).__name__}: {e}"[:300])
                with self.cond:
                    if t is not None and t.state == "running" and not t.live:      # claimed, never started: back in the queue
                        t.state = "pending"
                        heapq.heappush(self.heap, (-t.prio, next(self.seq), self._key(t)))
                    if self.stop:
                        return
                    self.cond.wait(max(self.poll, 1.0))

    def _controller(self):
        """The slot controller, one window at a time. (5 Nov) It never dies: rlnp0's actor job lost it to a KeyError in its first window and
        ran 5 h on the starting slot counts; an exception is logged (ev controller_error) and the next window goes on. self.ctl_beat is its
        heartbeat (controller_status())."""
        prev = {}
        while not self.stop:
            self.ctl_beat = time.time()
            time.sleep(self.window)
            try:
                self._controller_window(prev)
            except Exception as e:
                self.ctl_errors += 1
                self._emit(ev="controller_error", err=f"{type(e).__name__}: {e}"[:400])
            self.ctl_beat = time.time()
            if hasattr(self.runner, "ssh_stats"):
                self._emit(ev="ssh", **self.runner.ssh_stats())

    def controller_status(self) -> dict:
        """{"alive", "beat_age_s", "errors", "pc_offline_s", "adapt"}: alive = the thread runs and beat within two windows (or the PC is
        offline: its window waits in an ssh call, see SSHRunner.wait_online). adapt False = no controller by design (alive False)."""
        th = getattr(self, "ctl_thread", None)
        age = time.time() - self.ctl_beat if self.ctl_beat else None
        off = self.runner.offline_s() if hasattr(self.runner, "offline_s") else 0.0
        fresh = age is not None and (age < 2 * self.window + 30 or off > 0)
        return {"alive": bool(th is not None and th.is_alive() and fresh), "beat_age_s": None if age is None else round(age, 1),
                "errors": self.ctl_errors, "pc_offline_s": off, "adapt": bool(self.adapt)}

    def _window_disturbed(self, host, cls, starts, cur, t0):
        """(6 Nov, rlnp0 00:34-46) A window that is not a measurement of the slot count: a quarantine or an ssh outage in it, or a mass restart
        (more game starts than 1.5 x the slots: every game came back at once, so 'games completed' fell at the same slot count and the
        controller cut hosta 32 -> 17, hostb 28 -> 7, hostc 11 -> 6 for nothing). Its history is dropped and no step is taken."""
        off = self.runner.offline_s() if hasattr(self.runner, "offline_s") else 0.0
        if off > 0 or self.quar_t.get(host, 0.0) >= t0 or self.dead_hosts.get(host, 0.0) > time.time():
            return True
        return cls == "game" and starts > 1.5 * max(1, cur)

    def _controller_window(self, prev):
        t0, self.win_t0 = self.win_t0, time.time()
        if True:
            for (host, cls) in list(self.target):
                key = (host, cls)
                if key in self.pinned:
                    continue
                if self.pctl is not None and cls == "game":
                    self._progress_step(host, cls, key)
                    continue
                with self.cond:
                    done_w = self.win.get(key, [0.0])[0]
                    self.win[key] = [0.0]
                    busy = self.active.get(key, 0) >= max(1, self.target[key] - 1) and any(t.state == "pending" and t.cls == cls for t in self.tasks.values())
                    starts, self.starts[key] = self.starts.get(key, 0), 0
                pr = self.runner.capacity(host)
                if isinstance(pr, dict) and pr:
                    self.capacity_seen[host] = pr
                    self._emit(ev="capacity", host=host, **{k: v for k, v in pr.items() if k != "host"})
                st = prev.setdefault(key, {"rate": None, "dir": +1, "hold": 0, "n": 0})
                if not busy:
                    st["rate"] = None
                    continue
                if self._window_disturbed(host, cls, starts, self.target[key], t0):
                    st["rate"], st["n"], st["hold"] = None, 0, 0     # (no history survives: the next window is a fresh start)
                    st.setdefault("hist", []).clear()
                    st["slots_last"] = None
                    continue
                rate = done_w / self.window
                lo, hi = self.mins.get(cls, {}).get(host, 1), self.caps.get(cls, {}).get(host, 1)
                cur = self.target[key]
                step = max(1, cur // 8)
                hist = st.setdefault("hist", [])
                if st["hold"] == 0 and backoff_needed(hist, rate, cur):
                    # throughput fell with the same slots: another user's job took cores.  Back off in proportion, hold, then probe up again.
                    peak = max(r for r, c in hist if c <= cur)
                    new = max(lo, min(cur - 1, int(cur * rate / peak) if peak else cur - 1))
                    st["dir"], st["hold"], st["gain"] = +1, 3, None
                    del hist[:]
                    if new != cur:
                        with self.cond:
                            self.target[key] = new
                            self.cond.notify_all()
                        self._emit(ev="slots", host=host, cls=cls, old=cur, new=new, rate=round(rate, 4), why="backoff", peak=round(peak, 4))
                    st["rate"], st["n"] = rate, st["n"] + 1
                    continue
                hist.append((rate, cur))
                del hist[:-HIST_N]
                if st["hold"] > 0:
                    st["hold"] -= 1
                elif st["rate"] is not None and st["n"] > 0:
                    gain = rate / st["rate"] if st["rate"] > 0 else 1.0
                    # (6 Nov) the gain test only compares windows at DIFFERENT slot counts: at the same count the difference is noise
                    if st.get("slots_last") not in (None, cur):
                        if st["dir"] > 0:
                            if gain < 1.03:             # more slots did not give more work: go back, do not try up again for a while
                                st["dir"], st["hold"] = -1, 3
                        else:
                            if gain < 0.95:             # fewer slots lost work: go back up
                                st["dir"], st["hold"] = +1, 3
                    new = cur + st["dir"] * step
                    # (5 Nov) slot counts follow MEASURED throughput only.  The class probe (host_capacity) is logged, never a gate or a cap: on hosta
                    # it said ~1 free core while a spin test got 40-48.  A raise that gave no gain ends in the gain test above (direction flips).
                    st["gain"] = gain
                    new = max(lo, min(hi, new))
                    if new != cur:
                        with self.cond:
                            self.target[key] = new
                            self.cond.notify_all()
                        self._emit(ev="slots", host=host, cls=cls, old=cur, new=new, rate=round(rate, 4),
                                   load=(pr.get("ours") if isinstance(pr, dict) else None))
                st["rate"], st["n"], st["slots_last"] = rate, st["n"] + 1, cur

    def _progress_step(self, host, cls, key):
        """One window of the progress controller (bot.slot_ctl) for a host's game slots."""
        pr = self.runner.progress(host)
        if pr is None:
            return
        files, mem_free = pr
        seen = self.prog_seen.setdefault(host, {})
        for f, t in files.items():
            if t > seen.get(f, 0.0):
                seen[f] = t
        cum = sum(seen.values())
        with self.cond:
            cur = self.target[key]
            wanted = any(t.state == "pending" and t.cls == cls and self.jobs[t.job].state == "active" for t in self.tasks.values())
            active = self.active.get(key, 0)
            lo, hi = self.mins.get(cls, {}).get(host, 1), self.caps.get(cls, {}).get(host, 1)
        cap = None
        if wanted or active:                      # one extra ssh per window: the cores free for us (idle-class load of others counts as free)
            cap = self.runner.capacity(host) if hasattr(self.runner, "capacity") else None
            if isinstance(cap, dict) and cap.get("nproc"):
                self.capacity_seen[host] = cap
                with self.cond:
                    cap = dict(cap, n_active=sum(v for (h, _c), v in self.active.items() if h == host) + int(self.extra_active.get(host, 0)))
                self._emit(ev="capacity", host=host, **{k: v for k, v in cap.items() if k != "host"})
            else:
                cap = None
        new, why = self.pctl.tick(key, time.time(), cum, active, wanted, cur, lo, hi, mem_free, cap)
        if new != cur:
            with self.cond:
                self.target[key] = new
                self.cond.notify_all()
            self._emit(ev="slots", host=host, cls=cls, old=cur, new=new, why=why, ctl="progress", cum=round(cum))

    def _monitor(self):
        while not self.stop:
            time.sleep(5)
            if self.job:
                try:
                    from bot import jobs
                    tot = self.total or max(1, len(self.tasks))
                    jobs.update(self.job, self.label, self.n_done, max(tot, len(self.tasks)), "tasks")
                except Exception:
                    pass

    def run(self):
        """Run until every task is done or failed.  Returns {'done','failed': {id: reason}, 'stats'}.  Kills its own remote tasks on exit."""
        for cls, per in self.caps.items():
            for h in self.hosts:
                if per.get(h, 0) > 0 and (h, cls) not in self.pinned:       # a pinned (overridden, restored) count is not reset to the start
                    self.target[(h, cls)] = min(per[h], self.start.get(cls, {}).get(h, per[h]))
                    if self.pctl is not None and cls == "game":
                        self.target[(h, cls)] = self.pctl.initial((h, cls), self.target[(h, cls)], self.mins[cls][h], per[h])
        for h in list(self.hosts):
            self._spawn_slots(h)
        ctl = []
        if self.adapt:
            self.ctl_thread = threading.Thread(target=self._controller, daemon=True, name="controller")
            ctl.append(self.ctl_thread)
        ctl.append(threading.Thread(target=self._monitor, daemon=True))
        for c in ctl:
            c.start()
        try:
            with self.cond:
                while not self.stop and (self.serve or not (self._finished() and not self.heap_has_pending())):
                    self.cond.wait(1.0)
                    if not self.serve and not self._alive_hosts("game") and not self._alive_hosts("post") and self.running == 0 and self.heap_has_pending():
                        for t in self.tasks.values():
                            if t.state == "pending":
                                t.state, t.reason = "failed", "no host with slots"
                                self.n_failed += 1
                        break
        finally:
            with self.cond:
                t_end = time.time() + 120
                while self.cleaning > 0 and time.time() < t_end:
                    self.cond.wait(0.5)
            self.shutdown()
        if self.job:
            try:
                from bot import jobs
                jobs.finish(self.job)
            except Exception:
                pass
        return {"done": self.n_done, "failed": {t.id: t.reason for t in self.tasks.values() if t.state == "failed"},
                "stats": {f"{h}/{k}": {"n": v[0], "mean_s": round(v[1] / v[0], 2)} for (h, k), v in self.stats.items()}}

    def abort(self):
        """Early stop (SPRT decided): no new attempt starts; run() returns and shutdown() kills the live ones by their pid groups."""
        with self.cond:
            self.stop = True
            self.cond.notify_all()

    def shutdown(self):
        """No orphans: every attempt still alive is killed by its pid group on its host, then the local ssh processes."""
        with self.cond:
            self.stop = True
            for j in self.jobs.values():
                j.event.set()
            live = [a for t in self.tasks.values() for a in t.live.values()]
            for a in live:
                a.cancelled = True
            self.cond.notify_all()
        self._kill_batch(live, task_cleanup=False)
        self.runner.kill_all_local()


# ---------------------------------------------------------------------------------------------------- the one engine, shared by jobs
SHARED = None                  # the long-lived Dispatcher of this process (bot/dispatch_daemon.py sets it); GateDispatch.run() submits to it
CTX = threading.local()        # per job thread: .job (id), .prio, .weight, .log (the job's own log function)

GAME_START = {"hosta": 32, "hostb": 20, "hostc": 11, "hostd": 11}     # starting slots only; the measured throughput moves them (never a cap)
POST_START = {"hosta": 12, "hostb": 8, "hostc": 3, "hostd": 3}
GAME_CEIL, POST_CEIL = 88, 64     # 88 = the Wine server's handle-table limit on games; nothing else bounds a host


def host_slots(host):
    """(caps, start, mins) per class for a host that joins the shared engine.  The class probe (host_capacity) is not used: it said ~1 core
    on hosta where a spin test got 40-48."""
    gs, ps = GAME_START.get(host, 8), POST_START.get(host, 3)
    return ({"game": GAME_CEIL, "post": POST_CEIL}, {"game": gs, "post": ps}, {"game": max(2, gs // 4), "post": max(1, ps // 2)})


class JobHandle:
    """What GateDispatch calls `disp`: abort() ends the job (an SPRT decision), killing its running games so the slots go to the other jobs now."""

    def __init__(self, disp, jid):
        self.disp, self.jid = disp, jid

    def abort(self):
        self.disp.cancel_job(self.jid, kill=True)
