"""bot/dispatch.py's ssh layer (5 Nov): the connection gate, refused setups retried inside the runner, a session lost after its command
started (not the host's failure, not one of the task's attempts), the PC offline (every call waits for one probe; nothing fails, nothing
is quarantined), the master pool's hard session cap, and the slot controller that survives an exception and reports a heartbeat."""
import os
import subprocess
import sys
import threading
import time

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bot import dispatch as D  # noqa: E402

REFUSED = "kex_exchange_identification: Connection closed by remote host\r\nConnection closed by 192.0.2.15 port 22\r\n"
NO_DNS = "ssh: Could not resolve hostname host-a.example.org: Name or service not known\r\n"
NO_NET = "ssh: connect to host compute-host.example.org port 22: Network is unreachable\r\n"
DROPPED = "game output line\nclient_loop: send disconnect: Connection reset by peer\r\n"


@pytest.fixture(autouse=True)
def fast(monkeypatch, tmp_path):
    monkeypatch.setattr(D, "BACKOFF_BASE", 0.01)
    monkeypatch.setattr(D, "BACKOFF_CAP", 0.02)
    monkeypatch.setattr(D, "MUX_DIR", str(tmp_path / "mux"))
    monkeypatch.setattr(D.SSHRunner, "PROBE_EVERY", 0.05)


class Fake(D.SSHRunner):
    """_exec answers from a script of (rc, out, up) per call (the last one repeats); _reachable from a flag."""

    def __init__(self, answers, online=True):
        super().__init__(mux=False, log=lambda *a: None)
        self.answers, self.calls, self.online = list(answers), 0, online
        self.probes = 0

    def _exec(self, argv, host, t_end, handle, direct):
        a = self.answers[min(self.calls, len(self.answers) - 1)]
        self.calls += 1
        return a(self) if callable(a) else a

    def _reachable(self, host):
        self.probes += 1
        return bool(self.online() if callable(self.online) else self.online)


def test_gate_limits_concurrent_setups_and_spaces_their_starts():
    g, lock, cur, peak, starts = D.Gate(conc=2, gap=0.04), threading.Lock(), [0], [0], []

    def one():
        g.acquire()
        with lock:
            cur[0] += 1
            peak[0] = max(peak[0], cur[0])
            starts.append(time.time())
        time.sleep(0.1)
        with lock:
            cur[0] -= 1
        g.release()
    ts = [threading.Thread(target=one) for _ in range(6)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    starts.sort()
    assert peak[0] == 2
    assert min(b - a for a, b in zip(starts, starts[1:])) >= 0.04 * 0.5 - 0.005


def test_a_refused_setup_is_retried_inside_the_runner_never_the_attempts_failure():
    r = Fake([(255, REFUSED, False), (255, REFUSED, False), (0, "hello\n", True)])
    h = {}
    assert r._call("hostc", "echo hello", 30, h) == (0, "hello\n")
    assert r.counts["setup_retries"] == 2 and not h.get("setup_failed") and not h.get("lost")


def test_a_setup_that_never_gets_through_fails_once_the_budget_is_spent(monkeypatch):
    monkeypatch.setattr(D, "CONNECT_BUDGET", 0.3)
    r = Fake([(255, REFUSED, False)])
    h = {}
    t0 = time.time()
    rc, out = r._call("hostc", "true", 30, h)
    assert rc == 255 and h.get("setup_failed") and r.counts["setup_failed"] == 1
    assert 0.3 <= time.time() - t0 < 5


def test_a_session_dropped_after_its_command_started_is_flagged_lost_and_not_retried():
    r = Fake([(255, DROPPED, True), (0, "never\n", True)])
    h = {}
    rc, out = r._call("hostb", "play", 30, h)
    assert rc == 255 and h.get("lost") and r.calls == 1 and r.counts["lost"] == 1


CLOSED_RC0 = ("bot/imitate.py:2388: UserWarning: enable_nested_tensor is True\n"
              "Connection to host-a.example.org closed by remote host.\r\n")


def test_a_mux_session_the_host_closed_with_rc_0_and_no_result_is_lost_too():
    """6 Nov 00:27:39: every actor session on all 4 hosts ended "Connection to <host> closed by remote host" with rc 0 (a mux client
    whose master the host closed) and no result marker; the rc-255-only rule counted all 81 as failures and quarantined every host for
    300 s while the learner starved. A finished command (its result line printed) is never lost, whatever happened to the session after."""
    r = Fake([(0, CLOSED_RC0, True)])
    h = {}
    assert r._call("hostc", "play", 30, h) == (0, CLOSED_RC0) and h.get("lost") and r.counts["lost"] == 1
    done = f"{D.RESULT} 0 0\n" + CLOSED_RC0
    r2 = Fake([(0, done, True)])
    h2 = {}
    assert r2._call("hostc", "play", 30, h2) == (0, done) and not h2.get("lost") and r2.counts["lost"] == 0
    r3 = Fake([(1, "Traceback: boom\n", True)])                      # an ordinary failure stays one
    h3 = {}
    r3._call("hostc", "play", 30, h3)
    assert not h3.get("lost")


@pytest.mark.parametrize("why", [NO_DNS, NO_NET])
def test_the_pc_offline_pauses_every_call_until_a_host_answers_and_the_outage_is_not_counted(why):
    """5 Nov 21:08-21:28 and ~22:00: the PC's network went; 414 attempts failed in seconds and every host was quarantined. Now each call
    waits for ONE probe (port 22 of a known host), its timeout extended by the outage, then runs."""
    state = {"off": True}
    r = Fake([lambda s: (255, why, False) if state["off"] else (0, "ok\n", True)], online=lambda: not state["off"])
    out, hs = [], [{} for _ in range(5)]

    def call(i):
        out.append(r._call(["hostc", "hostd", "hosta", "hostb", "hostc"][i], "true", 0.5, hs[i]))
    ts = [threading.Thread(target=call, args=(i,)) for i in range(5)]
    t0 = time.time()
    for t in ts:
        t.start()
    time.sleep(1.0)                                                   # longer than every call's 0.5 s timeout
    assert all(t.is_alive() for t in ts) and r.offline_s() > 0
    state["off"] = False
    for t in ts:
        t.join(10)
    assert out == [(0, "ok\n")] * 5 and time.time() - t0 >= 1.0
    assert r.counts["offline_events"] == 1 and r.counts["offline_s"] >= 0.9
    assert not any(h.get("setup_failed") or h.get("lost") for h in hs) and r.counts["setup_failed"] == 0
    assert r.offline_s() == 0.0 and r.outage is None


def test_a_dns_failure_while_the_pc_is_online_is_the_hosts_own_setup_failure(monkeypatch):
    """One host's name or route failing while another host answers is not an outage: the ordinary setup retry and budget."""
    monkeypatch.setattr(D, "CONNECT_BUDGET", 0.3)
    r = Fake([(255, NO_DNS, False)], online=True)
    h = {}
    rc, _ = r._call("hostc", "true", 30, h)
    assert rc == 255 and h.get("setup_failed") and r.counts["offline_events"] == 0 and r.counts["setup_retries"] >= 1


def test_the_masters_failure_reason_reaches_the_caller_so_an_offline_pc_is_seen_through_the_pool_too():
    state = {"off": True}

    class Pool:
        disabled, why = "", {}

        def acquire(self, host, deadline):
            if state["off"]:
                self.why[host] = NO_DNS.strip()
                return None
            m = D.Master()
            m.host, m.path = host, "/x"
            return m

        def release(self, m, retire=False):
            pass
    r = Fake([(0, "ok\n", True)], online=lambda: not state["off"])
    r.pool = Pool()
    threading.Timer(0.5, lambda: state.update(off=False)).start()
    assert r._call("hostc", "true", 0.3, {}) == (0, "ok\n")
    assert r.counts["offline_events"] == 1


def test_the_master_pool_never_puts_more_than_mux_sessions_on_one_master(monkeypatch):
    class P:
        def poll(self):
            return None

        def kill(self):
            pass

        def wait(self, *a):
            return 0
    pool = D.MuxPool("u", ".d", {"hostc": D.Gate()}, log=lambda *a: None)
    started = []

    def start(host):
        time.sleep(0.05)
        m = D.Master()
        m.host, m.name, m.path, m.p, m.live, m.retired, m.t_last = host, f"m{len(started)}", "/x", P(), 0, False, time.time()
        started.append(m)
        return m
    monkeypatch.setattr(pool, "_start", start)
    got, lock = [], threading.Lock()

    def one():
        m = pool.acquire("hostc", time.time() + 10)
        with lock:
            got.append(m)
    ts = [threading.Thread(target=one) for _ in range(20)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(10)
    assert len(got) == 20 and all(m is not None for m in got)
    assert len(started) == 3 and all(m.live <= D.MUX_SESSIONS for m in started)
    assert sorted(m.live for m in started) == [4, 8, 8]
    m0 = started[0]
    for _ in range(m0.live):
        pool.release(m0, retire=True)                               # a master with a killed session takes no new one and closes when empty
    assert m0 not in pool.masters["hostc"] and pool.stats["retired"] == 1


class LostRunner(D.LocalRunner):
    """The first `n` runs: the session dropped after the command started (rc 255, handle['lost'])."""

    def __init__(self, n):
        super().__init__(log=lambda *a: None)
        self.n, self.k = n, 0

    def run(self, host, script, pidfile, timeout, handle):
        self.k += 1
        if self.k <= self.n:
            handle["lost"] = True
            return 255, DROPPED
        return super().run(host, script, pidfile, timeout, handle)


def _bpath(p):
    p = str(p).replace("\\", "/")
    return "/" + p[0].lower() + p[2:] if len(p) > 2 and p[1] == ":" else p


def _task(root, tid):
    return D.Task(id=tid, kind="k", cls="post", root=_bpath(root), script=lambda h, a: f"echo ok > {a}/out/{tid}.txt",
                  check=lambda h, a: f"test -s {a}/out/{tid}.txt", final_check=lambda o: f"test -s {_bpath(root)}/{tid}.txt")


needs_bash = pytest.mark.skipif(subprocess.run(["bash", "-c", "base64 --version >/dev/null && tar --version >/dev/null"]).returncode != 0,
                                reason="needs bash, base64, tar")


@needs_bash
def test_lost_sessions_are_not_attempts_and_never_quarantine_the_host(tmp_path):
    n = D.MAX_ATTEMPTS + 4                                           # more drops than the task has attempts
    d = D.Dispatcher(["A"], LostRunner(n), caps={"post": {"A": 1}, "game": {}}, adapt=False, poll=0.05, log=lambda *a: None)
    t = _task(tmp_path, "t0")
    d.add([t])
    rep = d.run()
    assert rep["done"] == 1 and not rep["failed"] and t.state == "done"
    assert t.lost == n and t.attempts == 1
    assert not any(e.get("ev") == "host_quarantine" for e in d.events)
    assert sum(1 for e in d.events if e.get("ev") == "attempt" and e.get("lost")) == n


@needs_bash
def test_a_host_that_drops_every_session_still_fails_the_task_after_max_lost(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "MAX_LOST", 2)
    d = D.Dispatcher(["A"], LostRunner(10 ** 6), caps={"post": {"A": 1}, "game": {}}, adapt=False, poll=0.05, log=lambda *a: None)
    t = _task(tmp_path, "t1")
    d.add([t])
    rep = d.run()
    assert set(rep["failed"]) == {"t1"} and t.lost == 2 and t.attempts == D.MAX_ATTEMPTS


def test_the_controller_survives_an_exception_and_its_heartbeat_shows_when_it_stops(monkeypatch):
    """5 Nov: rlnp0's actor job lost its controller thread to a KeyError in the first window and ran 5 h on the starting slots, silently."""
    d = D.Dispatcher(["A"], Fake([(0, "", True)]), caps={"post": {"A": 1}, "game": {}}, adapt=True, window=0.05, poll=0.05,
                     log=lambda *a: None, serve=True)
    calls = []

    def window(prev):
        calls.append(1)
        if len(calls) == 1:
            raise KeyError("ours")
    monkeypatch.setattr(d, "_controller_window", window)
    th = threading.Thread(target=d.run, daemon=True)
    th.start()
    t_end = time.time() + 10
    while len(calls) < 3 and time.time() < t_end:
        time.sleep(0.02)
    st = d.controller_status()
    assert len(calls) >= 3 and st["alive"] and st["errors"] == 1 and st["beat_age_s"] < 2
    assert [e for e in d.events if e.get("ev") == "controller_error"][0]["err"].startswith("KeyError")
    d.ctl_beat = time.time() - 1000                                  # a controller stuck in a window: not alive
    assert not d.controller_status()["alive"]
    d.runner.outage = {"since": time.time() - 5, "seen": True, "done": False, "first": "A"}
    assert d.controller_status()["alive"] and d.controller_status()["pc_offline_s"] >= 5    # ... unless the PC is offline (it waits)
    d.runner.outage = None
    d.abort()
    th.join(10)
    t_end = time.time() + 5
    while d.ctl_thread.is_alive() and time.time() < t_end:
        time.sleep(0.02)
    assert not d.controller_status()["alive"]


class GhostRunner(D.LocalRunner):
    """The first run: its command starts and keeps running there while the session is reported lost (the network dropped the PC's side)."""

    def __init__(self):
        super().__init__(log=lambda *a: None)
        self.k = 0

    def run(self, host, script, pidfile, timeout, handle):
        self.k += 1
        if self.k > 1:
            return super().run(host, script, pidfile, timeout, handle)
        threading.Thread(target=super().run, args=(host, script, pidfile, timeout, {}), daemon=True).start()
        win = pidfile[1].upper() + ":" + pidfile[2:] if pidfile.startswith("/") and pidfile[2:3] == "/" else pidfile
        t_end = time.time() + 20
        while not (os.path.exists(win) and open(win).read().strip()) and time.time() < t_end:
            time.sleep(0.05)
        handle["lost"] = True
        return 255, DROPPED


@needs_bash
def test_a_lost_sessions_command_is_killed_there_never_left_a_ghost(tmp_path):
    flag, ghost = _bpath(tmp_path / "flag"), tmp_path / "survived"
    t = D.Task(id="g0", kind="k", cls="post", root=_bpath(tmp_path),
               script=lambda h, a: (f"if [ ! -e {flag} ]; then touch {flag}; sleep 4; touch {_bpath(ghost)}; fi; echo ok > {a}/out/g0.txt"),
               check=lambda h, a: f"test -s {a}/out/g0.txt", final_check=lambda o: f"test -s {_bpath(tmp_path)}/g0.txt")
    d = D.Dispatcher(["A"], GhostRunner(), caps={"post": {"A": 1}, "game": {}}, adapt=False, poll=0.05, log=lambda *a: None)
    d.add([t])
    rep = d.run()
    assert rep["done"] == 1 and t.lost == 1
    time.sleep(6)
    assert not ghost.exists(), "the lost attempt's command ran on after the dispatcher gave it up"
