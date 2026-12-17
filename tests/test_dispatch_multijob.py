"""The one engine, many jobs (bot/dispatch.py serve mode + bot/dispatch_daemon.py), with 'hosts' that are this machine (LocalRunner)."""
import os
import subprocess
import sys
import threading
import time

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bot import dispatch as D  # noqa: E402
from tests.test_dispatch import bpath  # noqa: E402

pytestmark = pytest.mark.skipif(subprocess.run(["bash", "-c", "base64 --version >/dev/null && tar --version >/dev/null"]).returncode != 0, reason="needs bash, base64, tar")


def jtasks(root, job, n, secs=0.3, cls="post", marker=None):
    """n tasks of a job; each appends '<job>' to the marker file when it starts and sleeps `secs`."""
    root = root / job
    root.mkdir(exist_ok=True)
    out = []
    for i in range(n):
        tid = f"t{i}"
        mk = f"echo {job} >> {bpath(marker)}; " if marker else ""
        out.append(D.Task(id=tid, kind="k", cls=cls, root=bpath(root),
                          script=lambda h, a, tid=tid, mk=mk: f"A={a}; {mk}sleep {secs}; echo {h} > $A/out/{tid}.txt",
                          check=lambda h, a, tid=tid: f"test -s {a}/out/{tid}.txt", final_check=lambda o, tid=tid, root=root: f"test -s {bpath(root)}/{tid}.txt"))
    return out


class ProbeRunner(D.LocalRunner):
    """a host whose class probe says there is nothing free (hosta, 4 Nov: free_for_us 1 while a spin test got 40-48 cores)"""

    def capacity(self, host):
        return {"nproc": 1, "ours": 0.0, "other_normal": 1.0, "other_idle": 0.0, "free_for_us": 0.0}


def engine(hosts=("A", "B"), slots=2, runner=None, adapt=False, window=0.4):
    d = D.Dispatcher([], runner or D.LocalRunner(), caps={}, start={}, mins={}, adapt=adapt, window=window, poll=0.05, serve=True, log=lambda *a: None)
    for h in hosts:
        d.add_host(h, {"post": slots}, {"post": slots}, {"post": 1})
    th = threading.Thread(target=d.run, daemon=True)
    th.start()
    return d, th


def stop(d, th):
    d.close()
    th.join(timeout=60)
    assert not th.is_alive()


def test_two_jobs_share_the_hosts_fairly(tmp_path):
    mark = tmp_path / "order.txt"
    d, th = engine()
    d.submit_job("a", jtasks(tmp_path, "a", 12, marker=mark))
    d.submit_job("b", jtasks(tmp_path, "b", 12, marker=mark))
    assert d.wait_job("a", 60) == "done" and d.wait_job("b", 60) == "done"
    first = mark.read_text().split()[:12]       # job a had a head start of the 4 slots it took before b was submitted
    assert first.count("a") >= 4 and first.count("b") >= 4, first
    stop(d, th)


def test_priority_tier_goes_first(tmp_path):
    mark = tmp_path / "order.txt"
    d, th = engine(hosts=("A",), slots=1)
    d.submit_job("low", jtasks(tmp_path, "low", 6, 0.2, marker=mark), prio=0)
    time.sleep(0.5)
    d.submit_job("high", jtasks(tmp_path, "high", 4, 0.2, marker=mark), prio=5)
    d.wait_job("low", 60), d.wait_job("high", 60)
    order = mark.read_text().split()
    pos = [i for i, x in enumerate(order) if x == "high"]
    assert pos == list(range(pos[0], pos[0] + 4)) and pos[0] <= 3, order      # all 4 high tasks run back to back right after the one in flight
    stop(d, th)


def test_freed_slots_move_to_the_remaining_job(tmp_path):
    """job 1 ends while job 2 still has queued work: from then on job 2 runs on every slot of both hosts."""
    d, th = engine(slots=2)
    d.submit_job("one", jtasks(tmp_path, "one", 4, 0.4))
    d.submit_job("two", jtasks(tmp_path, "two", 30, 0.4))
    seen = []
    while d.jobs["one"].state == "active":
        time.sleep(0.05)
    t_end = time.time()
    while time.time() - t_end < 1.5 and d.jobs["two"].state == "active":
        seen.append(sum(1 for t in d._job_tasks("two") if t.state == "running"))
        time.sleep(0.05)
    assert max(seen) == 4, seen                       # 2 hosts x 2 slots, all on job two
    stop(d, th)


def test_cancel_lets_games_finish_and_does_not_score_them(tmp_path):
    scored = []
    d, th = engine(hosts=("A",), slots=2)
    ts = jtasks(tmp_path, "c", 8, 1.0)
    d.submit_job("c", ts, on_final=lambda t, ok: scored.append(t.id) or [])
    d.submit_job("other", jtasks(tmp_path, "other", 2, 0.2))
    time.sleep(0.5)                                    # two of c's tasks are running
    d.cancel_job("c")
    assert d.wait_job("c", 30) == "cancelled"
    assert scored == [] and not (tmp_path / "c" / "t0.txt").exists()        # finished, but not committed and not scored
    assert all(t.state in ("cancelled",) for t in ts), [t.state for t in ts]
    assert d.wait_job("other", 30) == "done"           # the other job was not touched
    stop(d, th)


def test_cancel_kill_stops_the_running_attempts(tmp_path):
    hb = tmp_path / "hb"
    t = D.Task(id="long", kind="k", cls="post", root=bpath(tmp_path / "k"),
               script=lambda h, a: f"A={a}; while true; do date +%s%N > {bpath(hb)}; sleep 0.1; done", check=lambda h, a: "true")
    (tmp_path / "k").mkdir()
    d, th = engine(hosts=("A",), slots=1)
    d.submit_job("k", [t])
    time.sleep(1.0)
    assert hb.exists()
    d.cancel_job("k", kill=True)
    assert d.wait_job("k", 30) == "cancelled"
    time.sleep(1.0)
    a = hb.read_text()
    time.sleep(0.8)
    assert hb.read_text() == a, "the killed attempt is still running (orphan)"
    stop(d, th)


def test_on_final_can_end_its_own_job_and_free_the_slots(tmp_path):
    """an SPRT decision: the job's callback aborts the job (JobHandle) with games in flight; the other job takes the slots."""
    d, th = engine(hosts=("A",), slots=2)
    h = D.JobHandle(d, "sp")

    def fin(t, ok):
        if t.id == "t0":
            h.abort()
        return []
    d.submit_job("sp", jtasks(tmp_path, "sp", 20, 0.3), on_final=fin)
    d.submit_job("rest", jtasks(tmp_path, "rest", 6, 0.3))
    assert d.wait_job("sp", 60) == "cancelled" and d.wait_job("rest", 60) == "done"
    assert d.jobs["sp"].n_done <= 2
    stop(d, th)


def test_host_joins_and_leaves_a_live_run(tmp_path):
    d, th = engine(hosts=("A",), slots=1)
    ts = jtasks(tmp_path, "j", 16, 0.4)
    d.submit_job("j", ts)
    time.sleep(0.8)
    d.add_host("B", {"post": 2}, {"post": 2}, {"post": 1})              # joins while the job runs
    time.sleep(2.0)
    d.remove_host("A")                                                  # A leaves: its running task finishes, no new one starts there
    time.sleep(0.6)
    a_before = sum(1 for t in ts if t.host == "A")
    assert d.wait_job("j", 60) == "done"
    assert sum(1 for t in ts if t.host == "B") >= 4
    assert sum(1 for t in ts if t.host == "A") <= a_before + 1, "A kept getting tasks after it left"
    stop(d, th)


def test_idle_host_with_a_positive_rate_always_gets_tasks_even_when_the_class_probe_says_full(tmp_path):
    """The class probe is never a cap: the probe reports 0 free cores on every host, the controller runs, and an idle host that is measured
    producing work keeps getting tasks (slots never below 1, and not held down by the probe) while any job has queued work."""
    d, th = engine(hosts=("A",), slots=1, runner=ProbeRunner(), adapt=True, window=0.5)
    ts = jtasks(tmp_path, "w", 60, 0.25)
    d.submit_job("w", ts)
    time.sleep(0.6)
    d.add_host("idle", {"post": 8}, {"post": 1}, {"post": 1})
    t_join = time.time()
    seen_zero = False
    while d.jobs["w"].state == "active" and time.time() - t_join < 60:
        with d.cond:
            if d.target.get(("idle", "post"), 0) < 1 and any(t.state == "pending" for t in ts):
                seen_zero = True
        time.sleep(0.05)
    assert not seen_zero
    assert sum(1 for t in ts if t.host == "idle") >= 5
    grew = [e for e in d.events if e.get("ev") == "slots" and e["host"] == "idle"]
    assert not any(e["new"] < 1 for e in grew)
    stop(d, th)


def test_same_task_ids_in_two_jobs_and_serve_mode_stays_up_when_idle(tmp_path):
    d, th = engine()
    time.sleep(0.5)
    assert th.is_alive()                                # nothing queued: the engine is still up
    d.submit_job("x", jtasks(tmp_path, "x", 3, 0.1))
    d.submit_job("y", jtasks(tmp_path, "y", 3, 0.1))    # both have t0, t1, t2
    assert d.wait_job("x", 30) == "done" and d.wait_job("y", 30) == "done"
    time.sleep(0.3)
    d.submit_job("z", jtasks(tmp_path, "z", 2, 0.1))    # a job after the others ended
    assert d.wait_job("z", 30) == "done"
    stop(d, th)


def test_daemon_wire_submit_status_cancel(tmp_path):
    from bot import dispatch_daemon as DM
    ran = []

    def fake_main(argv):
        ran.append(argv)
        gd_tasks = jtasks(tmp_path, argv[0], 6, 0.3)
        j = D.SHARED.submit_job(D.CTX.job + ":r", gd_tasks, prio=D.CTX.prio, weight=D.CTX.weight)
        D.SHARED.wait_job(j.id)
        print("SPRT done " + argv[0])
        return 0
    state = str(tmp_path / "state")
    dm = DM.Daemon([], state, runner=D.LocalRunner(), adapt=False, main=fake_main)
    dm.disp.add_host("A", {"post": 2}, {"post": 2}, {"post": 1})
    srv = DM.Server(("127.0.0.1", 0), DM._H)
    srv.daemon = dm
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    os.makedirs(state, exist_ok=True)
    with open(os.path.join(state, "daemon.json"), "w") as f:
        f.write('{"port": %d}' % srv.server_address[1])
    r = DM.call("submit", state, argv=["one"], name="one")
    r2 = DM.call("submit", state, argv=["two"], name="two", prio=1)
    assert r["ok"] and r2["ok"]
    time.sleep(0.6)
    st = DM.call("status", state)
    assert {j["job"] for j in st["jobs"]} == {"one", "two"} and "A" in st["hosts"]
    assert DM.call("cancel", state, job="one")["state"] == "cancelled"
    t0 = time.time()
    while DM.call("status", state, job="two")["jobs"][0]["state"] == "running" and time.time() - t0 < 60:
        time.sleep(0.2)
    two = DM.call("status", state, job="two")["jobs"][0]
    assert two["state"] == "done" and two["result"] == "SPRT done two"
    assert DM.call("stop", state)["ok"]
    srv.shutdown()


def test_pick_with_a_claimed_task_that_has_no_live_attempt_yet_does_not_raise(tmp_path):
    """live daemon 4 Nov: _pick's backup branch took min() of an empty `live` (task claimed 'running', attempt not started) and killed the slot thread"""
    d = D.Dispatcher([], D.LocalRunner(), caps={}, start={}, mins={}, adapt=False, serve=True, log=lambda *a: None)
    d.add_host("A", {"post": 2}, {"post": 2}, {"post": 1})
    ts = jtasks(tmp_path, "c", 2, 0.1)
    d.submit_job("c", ts)
    with d.cond:
        ts[0].state, ts[0].backup = "running", True        # claimed by another slot, nothing in live yet
        ts[0].live.clear()
        d.heap.clear()
        assert d._pick("A", "post") == (None, False)


def test_a_slot_thread_survives_an_exception_and_the_task_is_not_lost(tmp_path):
    d, th = engine(hosts=("A",), slots=2)
    real, boom = d._attempt, {"n": 0}

    def flaky(t, host, bk):
        boom["n"] += 1
        if boom["n"] <= 3:
            raise RuntimeError("injected")
        return real(t, host, bk)
    d._attempt = flaky
    d.submit_job("s", jtasks(tmp_path, "s", 6, 0.1))
    assert d.wait_job("s", 60) == "done"
    assert sum(1 for e in d.events if e.get("ev") == "slot_error") == 3
    assert sum(1 for t in d.threads if t.is_alive()) >= 2
    stop(d, th)


def _daemon(tmp_path, fake_main, slots=2, state="state"):
    from bot import dispatch_daemon as DM
    st = str(tmp_path / state)
    dm = DM.Daemon([], st, runner=D.LocalRunner(), adapt=False, main=fake_main)
    dm.disp.add_host("A", {"post": slots}, {"post": slots}, {"post": 1})
    return DM, dm, st


def _wait_state(dm, jid, states, t=30):
    t0 = time.time()
    while dm.jobs[jid]["state"] not in states and time.time() - t0 < t:
        time.sleep(0.05)
    return dm.jobs[jid]["state"]


def test_replace_archives_a_finished_job_and_refuses_a_running_one(tmp_path):
    DM, dm, st = _daemon(tmp_path, lambda argv: 1 if argv[0] == "bad" else 0)
    dm.submit(["bad"], name="x")
    assert _wait_state(dm, "x", ("failed",)) == "failed"
    with pytest.raises(ValueError):
        dm.submit(["good"], name="x")                       # a duplicate name stays refused without --replace
    dm.submit(["good"], name="x", replace=True)
    assert _wait_state(dm, "x", ("done",)) == "done" and len(dm.archive) == 1 and dm.archive[0]["state"] == "failed"
    dm.main = lambda argv: (time.sleep(5), 0)[1]
    dm.submit(["slow"], name="y")
    with pytest.raises(ValueError):
        dm.submit(["z"], name="y", replace=True)           # a running job is never replaced
    dm.cancel("y", kill=True)


def test_restart_that_keeps_jobs_resumes_only_unfinished_ones_and_keeps_the_suspect_flag(tmp_path):
    release = threading.Event()

    def fake(argv):
        if argv[0] == "long":
            D.SHARED.wait_job(D.SHARED.submit_job(D.CTX.job + ":r", jtasks(tmp_path, "long", 40, 0.3), prio=0).id)
            return 0
        return 0
    DM, dm, st = _daemon(tmp_path, fake)
    dm.submit(["quick"], name="quick")
    dm.submit(["long"], name="long")
    assert _wait_state(dm, "quick", ("done",)) == "done"
    dm.mark_suspect("long", "adjudicated games were dropped")
    time.sleep(0.5)
    assert dm.stop(keep=True)["ok"]
    assert dm.jobs["long"]["state"] == "interrupted"                       # not cancelled
    rows = {r["job"]: r for r in __import__("json").load(open(os.path.join(st, "jobs.json")))}
    assert rows["quick"]["state"] == "done" and rows["long"]["state"] == "running" and rows["long"]["suspect"]
    DM2, dm2, _ = _daemon(tmp_path, fake)
    dm2.state = st
    assert dm2.resume() == ["long"]                                         # the finished job is not run again
    assert dm2.jobs["long"]["suspect"] == "adjudicated games were dropped"
    assert dm2.status("long")["jobs"][0]["result"].startswith("SUSPECT")
    dm2.cancel("long", kill=True)


def test_slots_override_pins_the_count_and_raises_above_the_cap(tmp_path):
    DM, dm, st = _daemon(tmp_path, lambda argv: 0, slots=1)
    assert dm.disp.set_slots("A", "post", 3) == 3
    assert dm.disp.target[("A", "post")] == 3 and ("A", "post") in dm.disp.pinned and dm.disp.caps["post"]["A"] == 3
    assert dm.disp.spawned[("A", "post")] == 3                              # three slot threads exist
    assert dm.disp.set_slots("A", "post", "auto") == 3 and ("A", "post") not in dm.disp.pinned
    with pytest.raises(KeyError):
        dm.disp.set_slots("nohost", "post", 1)


def test_strict_priority_is_work_conserving_lower_tier_fills_slots_the_higher_tier_cannot_use(tmp_path):
    """a high tier with 2 tasks and 6 slots: the other 4 slots run the low tier at once (priority orders tasks, never leaves a slot idle)"""
    mark = tmp_path / "order.txt"
    d, th = engine(hosts=("A",), slots=6)
    d.submit_job("high", jtasks(tmp_path, "high", 2, 1.5, marker=mark), prio=5)
    d.submit_job("low", jtasks(tmp_path, "low", 12, 1.5, marker=mark), prio=0)
    time.sleep(0.8)
    started = mark.read_text().split()
    assert started.count("high") == 2 and started.count("low") == 4, started          # all 6 slots busy within 0.8 s
    assert d.wait_job("high", 60) == "done" and d.wait_job("low", 60) == "done"
    stop(d, th)


def test_a_submit_with_the_spec_of_a_live_job_is_refused_unless_replace(tmp_path):
    DM, dm, st = _daemon(tmp_path, lambda argv: (time.sleep(3), 0)[1])
    a = ["--model", "m.pt", "--tag", "t1", "--level", "hard_nocheat+oil", "--extra", "--units-decode any", "--tree", "e7eefb737b30"]
    dm.submit(a, name="one")
    b = [x if x != "t1" else "t2" for x in a]
    with pytest.raises(ValueError, match="same spec"):
        dm.submit(b, name="two")                                    # other tag and name, same spec
    dm.submit(b[:-1] + ["e7eefb7"], name="three", replace=True)     # explicit override (the tree sha given short counts as the same)
    dm.submit([x if x != "hard_nocheat+oil" else "medium_nocheat+oil" for x in a], name="four")     # another level is another spec
    assert {"one", "three", "four"} <= set(dm.jobs) and "two" not in dm.jobs
    for j in list(dm.jobs):
        dm.cancel(j, kill=True)


def test_cancelled_job_with_a_setup_crash_reports_cancelled(tmp_path):
    def boom(argv):
        D.CTX.cancel.wait(5)
        raise FileNotFoundError("gate_provenance.json")
    DM, dm, st = _daemon(tmp_path, boom)
    dm.submit(["--model", "m", "--level", "l"], name="x")
    dm.cancel("x", kill=True)
    _wait_state(dm, "x", "cancelled")
    assert dm.status("x")["jobs"][0]["result"].startswith("cancelled") and "FileNotFound" not in dm.status("x")["jobs"][0]["result"]


def test_slot_override_survives_a_restart_and_auto_clears_it(tmp_path):
    """5 Nov: `slots HOST CLS 0` drains a host for a deploy; a keep-restart gave the slots back and a game could land mid-deploy"""
    from bot import dispatch_daemon as DM
    state = str(tmp_path / "state")
    dm = DM.Daemon(["A"], state, runner=D.LocalRunner(), adapt=False)
    before = dm.disp.target[("A", "game")]
    assert dm.handle({"op": "slots", "host": "A", "cls": "game", "n": 0})["ok"]
    assert dm.disp.target[("A", "game")] == 0
    dm.disp.stop = True
    dm2 = DM.Daemon(["A"], state, runner=D.LocalRunner(), adapt=False)         # the restart
    assert dm2.disp.target[("A", "game")] == 0, "the drain was forgotten by the restart"
    assert dm2.disp.target[("A", "post")] > 0                                  # only the overridden class
    dm2.handle({"op": "slots", "host": "A", "cls": "game", "n": "auto"})
    dm2.disp.stop = True
    dm3 = DM.Daemon(["A"], state, runner=D.LocalRunner(), adapt=False)
    assert dm3.disp.target[("A", "game")] == before
    dm3.disp.stop = True


def test_slots_auto_never_leaves_a_drained_host_at_zero(tmp_path):
    """5 Nov: `slots HOST CLS auto` after a drain left the target at 0 and the host idle with jobs waiting"""
    from bot import dispatch_daemon as DM
    dm = DM.Daemon(["A"], str(tmp_path / "state"), runner=D.LocalRunner(), adapt=False)
    before = dm.disp.target[("A", "game")]
    dm.handle({"op": "slots", "host": "A", "cls": "game", "n": 0})
    assert dm.disp.target[("A", "game")] == 0
    r = dm.handle({"op": "slots", "host": "A", "cls": "game", "n": "auto"})
    assert r["slots"] >= 1 and dm.disp.target[("A", "game")] == before
    dm.disp.stop = True
