"""Synthetic util series for every alarm, and the backlog auto-start rules."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import backlog as BL  # noqa: E402
import util_monitor as UM  # noqa: E402


def sample(t, **kw):
    s = {"t": t, "gpu": 90.0, "train": False, "bl_gpu": 0, "bl_host": 0, "queue": 0, "jobs_running": 0, "result_age_s": 0, "stale_n": 0,
         "hosts": {"a": {"ok": True, "ours": 10, "usable": 10}}, "diag": "", "daemon": True, "commit_pct": 50}
    s.update(kw)
    return s


def feed(series, **fixed):
    """series: list of (minutes, overrides).  Returns [(minute, kind, name, text)]."""
    e, out, m = UM.AlarmEngine(), [], 0
    for mins, kw in series:
        for _ in range(mins):
            for k, n, tx in e.step(sample(m * 60, **{**fixed, **kw})):
                out.append((m, k, n, tx))
            m += 1
    return out


def names(ev, kind="RAISE"):
    return [n for _, k, n, _ in ev if k == kind]


def test_gpu_underused_fires_once_after_5min_with_diag_and_clears():
    ev = feed([(10, dict(train=True, gpu=30.0, diag="data wait: loader is synchronous")), (3, dict(train=True, gpu=95.0))])
    assert names(ev) == ["GPU-UNDERUSED"]
    assert ev[0][0] == 5 and "data wait" in ev[0][3]
    assert names(ev, "CLEAR") == ["GPU-UNDERUSED"]


def test_gpu_underused_not_without_training_and_not_when_short():
    assert not names(feed([(30, dict(train=False, gpu=2.0))]))
    assert not names(feed([(4, dict(train=True, gpu=10.0)), (5, dict(train=True, gpu=99.0))]))


def test_gpu_idle_with_backlog_10min():
    ev = feed([(15, dict(train=False, bl_gpu=1))])
    assert names(ev) == ["GPU-IDLE-WITH-BACKLOG"] and ev[0][0] == 10
    assert not names(feed([(30, dict(train=False, bl_gpu=0))]))


def test_hosts_underused_needs_queue_or_backlog_and_10min():
    low = {"a": {"ok": True, "ours": 5, "usable": 10}}
    ev = feed([(12, dict(hosts=low, queue=3))])
    assert names(ev) == ["HOSTS-UNDERUSED"] and ev[0][0] == 10
    assert names(feed([(12, dict(hosts=low, bl_host=1))])) == ["HOSTS-UNDERUSED"]
    assert not names(feed([(30, dict(hosts=low))]))                                     # idle but nothing to run: not an alarm
    assert not names(feed([(30, dict(hosts={"a": {"ok": True, "ours": 8, "usable": 10}}, queue=3))]))   # 80% is fine
    assert not names(feed([(30, dict(hosts={"a": {"ok": False}}, queue=3))]))           # unreachable host: no usable capacity known


def test_no_progress_45min_only_when_jobs_run():
    ev = feed([(10, dict(train=True, result_age_s=2000)), (3, dict(train=True, result_age_s=2800))])
    assert names(ev) == ["NO-PROGRESS"]
    assert not names(feed([(10, dict(result_age_s=9999))]))                             # nothing claims to run
    assert names(feed([(3, dict(jobs_running=2, result_age_s=3000))])) == ["NO-PROGRESS"]


def test_stale_watchers_once_per_episode_no_spam():
    ev = feed([(30, dict(stale_n=3, stale_max_h=5.0)), (3, dict(stale_n=0))])
    assert names(ev) == ["STALE-WATCHERS"] and names(ev, "CLEAR") == ["STALE-WATCHERS"]


def test_flapping_does_not_respam_and_gap_resets_timer():
    e = UM.AlarmEngine()
    out = []
    for m in range(40):
        s = sample(m * 60, train=True, gpu=20.0 if m != 20 else 99.0)       # one good minute: one false sample is not a clear
        out += e.step(s)
    assert [k for k, _, _ in out] == ["RAISE"]
    e = UM.AlarmEngine()
    assert not e.step(sample(0, train=True, gpu=1.0)) and not e.step(sample(600, train=True, gpu=1.0))   # 10 min hole restarts the timer


# ---------------------------------------------------------------------------------------------------------------------------- backlog
def item(**kw):
    d = {"id": "bl001", "type": "gpu_local_short", "spec": {"data": "C:/d", "out": "C:/o", "max_minutes": 15}, "priority": 0, "approved_by": "user 4 Nov",
         "iteration": "it1", "status": "pending", "paused": False, "created": 1}
    d.update(kw)
    return d


@pytest.mark.parametrize("bad", [
    item(type="modal_train"), item(type="rl_train"), item(approved_by=""), item(approved_by="  "), item(iteration=""),
    item(spec={"data": "C:/d", "out": "C:/o", "max_minutes": 45}), item(spec={"data": "C:/d", "out": "C:/o"}),
    item(spec={"data": "C:/d", "out": "C:/o", "max_minutes": 10, "extra": ["--backend", "modal"]}),
    item(type="analysis", spec={"cmd": ["python", "-m", "bot.rl_train"]}),
    item(type="analysis", spec={"cmd": ["python", "bot/roll.py"]}),
    item(type="host_eval", spec={"argv": ["--rl", "--model", "m.pt"]}),
    item(type="host_eval", spec={"argv": ["--model", "C:/x/modal_ckpt.pt"]}),
    item(type="whatever"),
])
def test_forbidden_items_are_never_startable(bad):
    assert BL.forbidden_reason(bad) and not BL.startable(bad)
    assert BL.pick([bad], BL.resource_of(bad)) is None


def test_allowed_items_and_paused_and_status():
    assert not BL.forbidden_reason(item())
    assert not BL.forbidden_reason(item(type="host_eval", spec={"argv": ["--model", "m.pt", "--sprt"]}))
    assert not BL.forbidden_reason(item(type="analysis", spec={"cmd": ["python", "x.py"], "max_minutes": 5}))
    assert not BL.startable(item(paused=True)) and not BL.startable(item(status="running")) and not BL.startable(item(status="done"))


def test_pick_priority_then_age():
    a, b, c = item(id="a", priority=1, created=5), item(id="b", priority=3, created=9), item(id="c", priority=3, created=2)
    assert BL.pick([a, b, c], "gpu")["id"] == "c"
    assert BL.pick([a, b, c], "host") is None


def test_add_refuses_unapproved_and_cli_roundtrip(tmp_path):
    f = str(tmp_path / "b.jsonl")
    with pytest.raises(ValueError):
        BL.add("gpu_local_short", {"data": "d", "out": "o", "max_minutes": 5}, "", "it1", path=f)
    with pytest.raises(ValueError):
        BL.add("rl", {"x": 1}, "me", "it1", path=f)
    i = BL.add("host_eval", {"argv": ["--model", "m.pt"]}, "user", "it2", path=f)
    assert BL.pending_counts(BL.load(f)) == {"gpu": 0, "host": 1, "analysis": 0}
    BL.main(["--file", f, "pause", i])
    assert BL.pending_counts(BL.load(f))["host"] == 0
    BL.main(["--file", f, "resume", i])
    assert BL.pending_counts(BL.load(f))["host"] == 1
    BL.main(["--file", f, "remove", i])
    assert BL.load(f) == []


def make_monitor(tmp_path, monkeypatch, items):
    monkeypatch.setattr(BL, "UTIL_DIR", str(tmp_path))
    monkeypatch.setattr(BL, "BACKLOG", str(tmp_path / "b.jsonl"))
    monkeypatch.setattr(UM, "UTIL_DIR", str(tmp_path))
    monkeypatch.setattr(UM, "EVENTS", str(tmp_path / "ev.jsonl"))
    BL._write(items, BL.BACKLOG)
    m = UM.Monitor(dispatch_state=str(tmp_path), probe_hosts=False)
    m.started = []
    monkeypatch.setattr(m, "start", lambda it, now: m.started.append(it["id"]) or "ref")
    return m


def test_autostart_gpu_only_after_two_idle_samples_and_only_valid(tmp_path, monkeypatch):
    m = make_monitor(tmp_path, monkeypatch, [item(id="bad", type="rl_train", priority=99), item(id="ok")])
    s = sample(0, gpu=2.0)
    assert m.autostart(s, 1000) is None            # first idle sample
    assert m.autostart(s, 1060) == "ok" and m.started == ["ok"]


def test_autostart_not_while_training_or_busy(tmp_path, monkeypatch):
    m = make_monitor(tmp_path, monkeypatch, [item()])
    for k in range(5):
        assert m.autostart(sample(0, train=True, gpu=40.0), 1000 + 60 * k) is None
    m2 = make_monitor(tmp_path, monkeypatch, [item()])
    for k in range(5):
        assert m2.autostart(sample(0, gpu=80.0), 1000 + 60 * k) is None     # GPU busy with something we did not start


def test_autostart_host_needs_idle_hosts_and_empty_queue(tmp_path, monkeypatch):
    low = {"a": {"ok": True, "ours": 1, "usable": 10}}
    h = item(id="h1", type="host_eval", spec={"argv": ["--model", "m.pt"]})
    m = make_monitor(tmp_path, monkeypatch, [h])
    assert m.autostart(sample(0, hosts=low, queue=4), 1000) is None
    assert m.autostart(sample(0, daemon=False, hosts=low), 1000) is None      # dispatcher down: cannot submit
    assert m.autostart(sample(0), 1000) is None                                # hosts full
    assert m.autostart(sample(0, hosts=low), 1000) == "h1"


def test_autostart_never_modal_or_rl_whatever_the_resource(tmp_path, monkeypatch):
    bad = [item(id="m", type="modal", spec={"x": 1}), item(id="r", type="analysis", spec={"cmd": ["python", "bot/roll.py"]}),
           item(id="g", spec={"data": "d", "out": "o", "max_minutes": 10, "extra": ["--modal"]}),
           item(id="n", approved_by="")]
    m = make_monitor(tmp_path, monkeypatch, bad)
    for k in range(6):
        m.autostart(sample(0, gpu=1.0, hosts={"a": {"ok": True, "ours": 0, "usable": 10}}), 1000 + 200 * k)
    assert m.started == []


def test_single_instance_lock(tmp_path):
    a, b = UM.SingleInstance(str(tmp_path / "l")), UM.SingleInstance(str(tmp_path / "l"))
    assert a.acquire() and not b.acquire()
    a.f.close()


# ---------------------------------------------------------------------------------------------------------- train_local auto-resume wait
def test_resume_wait_summary_parsing():
    import time as T
    now = T.time()
    sm = {"started": T.strftime("%Y-%m-%d %H:%M:%S", T.localtime(now - 700)), "stops": [{"t": 100, "reason": "commit margin"}], "resumes": [], "stop_reason": "x"}
    rw = UM.resume_wait_from_summary(sm, now)
    assert rw["reason"] == "commit margin" and 590 <= rw["wait_s"] <= 610
    assert UM.resume_wait_from_summary({**sm, "resumes": [{"t": 1}]}, now) is None           # resumed
    assert UM.resume_wait_from_summary({**sm, "stop_reason": "x; no room for 30 min: gave up"}, now) is None
    assert UM.resume_wait_from_summary({"started": sm["started"]}, now) is None


def test_resume_wait_is_info_not_underused_or_noprogress():
    rw = {"reason": "paging stop", "wait_s": 300}
    ev = feed([(60, dict(train=True, gpu=12.0, resume_wait=rw, result_age_s=9000, jobs_running=1))])
    assert names(ev, "NOTE") == ["GPU-RESUME-WAIT"] and "paging stop" in ev[0][3] and "INFO" in ev[0][3]
    assert not names(ev) and not names(ev, "CLEAR")                      # no real alarm of any kind
    ev = feed([(3, dict(train=True, gpu=12.0, resume_wait=rw)), (3, dict(train=True, gpu=95.0))])
    assert [k for _, k, _, _ in ev] == ["NOTE", "NOTE"]                   # raised once, ended once


def test_resume_wait_timeout_and_gave_up_are_real_alarms():
    ev = feed([(3, dict(train=True, gpu=1.0, resume_wait={"reason": "r", "wait_s": 2500}))])
    assert names(ev) == ["GPU-RESUME-TIMEOUT"] and not names(ev, "NOTE")
    ev = feed([(3, dict(train=False, gpu=1.0, gave_up="paging: gave up after 3 stops"))])
    assert names(ev) == ["TRAIN-GAVE-UP"]


def test_stuck_jobs_helper():
    j = [{"job": "a", "state": "running", "pending": 0, "running": 0, "done": 5}, {"job": "b", "state": "running", "pending": 2, "running": 0},
         {"job": "c", "state": "running", "pending": 0, "running": 0, "done": 9, "cap": 9}, {"job": "d", "state": "done", "pending": 0, "running": 0},
         {"job": "e", "state": "running", "pending": 0, "running": 3}]
    assert UM.stuck_jobs(j) == ["a"]


def test_job_stuck_after_5min_once_and_clears():
    ev = feed([(8, dict(stuck_jobs=["a"], jobs_running=1, dj_running=1)), (3, dict())])
    assert names(ev) == ["JOB-STUCK"] and ev[0][0] == 5 and names(ev, "CLEAR") == ["JOB-STUCK"]
    assert not names(feed([(4, dict(stuck_jobs=["a"])), (5, dict())]))


def test_hosts_idle_with_jobs_despite_empty_queue():
    zero = {"a": {"ok": True, "ours": 0, "usable": 10}, "b": {"ok": True, "ours": 0, "usable": 10}}
    ev = feed([(8, dict(hosts=zero, dj_running=2, jobs_running=2, queue=0))])
    assert names(ev) == ["HOSTS-IDLE-WITH-JOBS"] and ev[0][0] == 5
    assert not names(feed([(20, dict(hosts=zero, dj_running=0))]))                                  # no job running: just idle
    assert not names(feed([(20, dict(hosts={"a": {"ok": True, "ours": 1, "usable": 10}}, dj_running=2))]))
    assert not names(feed([(20, dict(hosts={"a": {"ok": False}}, dj_running=2))]))                  # nothing reachable: unknown, not idle


# ------------------------------------------------------------------------------------------------ replay of the real 23:51-00:05 state (4-5 Nov)
def test_replay_real_2351_0005_state_fires_stuck_alarms():
    """Real util.jsonl samples of the live incident: daemon up, 2 dispatcher jobs 'running', queue 0, every host at 0 tasks for 14 min.
    The samples predate the dj_running / stuck_jobs fields, so they are derived the way the monitor derives them from the daemon status: dj_running = jobs_running
    minus the training job; stuck = a running job while queue 0 and no task running anywhere (the row-level check cannot be replayed, rows were not recorded)."""
    import json
    rows = [json.loads(l) for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "util_2351_0005.jsonl"))]
    assert len(rows) >= 14 and all(host_ours == 0 for r in rows for host_ours in [UM.host_totals(r)[0]])
    old, new, ev_old, ev_new = UM.AlarmEngine(), UM.AlarmEngine(), [], []
    for r in rows:
        ev_old += old.step(dict(r))                                   # the monitor as it was at 00:05: neither alarm exists in its inputs
        dj = max(0, (r["jobs_running"] or 0) - (1 if r["train"] else 0))
        ev_new += new.step(dict(r, dj_running=dj, stuck_jobs=["job"] if dj and not r["queue"] else [], train=False if dj else r["train"]))
    assert not [n for k, n, _ in ev_old if n in ("JOB-STUCK", "HOSTS-IDLE-WITH-JOBS")]                   # the gap: HOSTS-UNDERUSED silent (queue 0), NO-PROGRESS 45 min
    fired = {n: i for i, (k, n, _) in enumerate(ev_new) if k == "RAISE"}
    assert "JOB-STUCK" in fired and "HOSTS-IDLE-WITH-JOBS" in fired
    first = [r["ts"][11:16] for r in rows]
    assert first[0] == "23:51"


def test_dispatch_down_alarm_and_requeue(tmp_path, monkeypatch):
    assert names(feed([(5, dict(dispatch_down=True, daemon=False))])) == ["DISPATCH-DOWN"]
    assert not names(feed([(30, dict(dispatch_down=False, daemon=False))]))                          # never had a daemon: no alarm
    m = make_monitor(tmp_path, monkeypatch, [item(id="h1", type="host_eval", spec={"argv": ["--model", "m.pt"]}, status="running", ref="job1", started=1)])
    monkeypatch.setattr(UM, "daemon_status", lambda state: {"jobs": [], "hosts": {}})                # daemon restarted: job unknown
    m.reap(2000)
    got = BL.load()[0]
    assert got["status"] == "pending" and got["requeued"] == 1
    BL.set_fields("h1", status="running", requeued=UM.MAX_REQUEUE)
    m.reap(2001)
    assert BL.load()[0]["status"] == "failed"


def test_wedged_daemon_gets_no_new_backlog_work(tmp_path, monkeypatch):
    low = {"a": {"ok": True, "ours": 0, "usable": 10}}
    m = make_monitor(tmp_path, monkeypatch, [item(id="h1", type="host_eval", spec={"argv": ["--model", "m.pt"]})])
    assert m.autostart(sample(0, hosts=low, stuck_jobs=["x"]), 1000) is None
    assert m.autostart(sample(0, hosts=low, stuck_jobs=[]), 1000) == "h1"


def test_heartbeat_monitor_down_once_and_clear(tmp_path):
    import util_heartbeat as HB
    hb, st, al = str(tmp_path / "hb.json"), str(tmp_path / "st.json"), str(tmp_path / "alerts.log")
    kw = dict(heartbeat=hb, state=st, alerts=al)
    assert HB.check(1000, **kw) == "RAISE"                 # no heartbeat file at all
    assert HB.check(1100, **kw) is None                    # once per episode
    HB.write({"t": 1200, "pid": 7}, hb)
    assert HB.check(1250, **kw) == "CLEAR" and HB.check(1300, **kw) is None
    assert HB.check(1500, **kw) == "RAISE"                 # 300 s stale
    lines = open(al).read().splitlines()
    assert [l.split()[1] for l in lines] == ["RAISE", "CLEAR", "RAISE"] and all("MONITOR-DOWN" in l for l in lines)


# ---------------------------------------------------------------------------------------------------------- orphaned scans (4-5 Nov 00:35 incident)
NOW = 10_000_000.0
INCIDENT = [      # the three leftovers the operator killed by hand; their parents were gone
    {"pid": 111, "name": "find.exe", "cmd": "find / -name wake_when_needed.sh", "create_time": NOW - 5400, "parent_alive": False},
    {"pid": 222, "name": "find.exe", "cmd": "find / -name backlog*.json* -path *WarRoom*", "create_time": NOW - 1200, "parent_alive": False},
    {"pid": 333, "name": "du.exe", "cmd": "du -sm /d/WarRoomArchive", "create_time": NOW - 960, "parent_alive": False},
]


def test_incident_scans_raise_orphan_alarm_and_are_all_killable():
    o = UM.orphan_scans(INCIDENT, NOW)
    assert [x["pid"] for x in o] == [111, 222, 333] and all(x["killable"] for x in o)
    ev = feed([(2, dict(orphan_scans=o))])
    assert names(ev) == ["ORPHAN-SCAN"] and "pid 111" in ev[0][3] and "wake_when_needed.sh" in ev[0][3]


def test_orphan_rules_young_live_old_live_and_never_kill_others():
    young = {"pid": 1, "name": "find.exe", "cmd": "find . -name x", "create_time": NOW - 30, "parent_alive": True}
    old_live = dict(young, pid=2, create_time=NOW - 700)
    old_dead = dict(young, create_time=NOW - 700, parent_alive=False)
    dead_young = dict(old_dead, pid=3)
    grep_dead = dict(old_dead, pid=4, name="grep.exe", cmd="grep -r foo /c", parent_alive=False)
    find_exec = dict(old_dead, pid=5, cmd="find /c/tmp -name x -exec rm {} ;", parent_alive=False)
    find_del = dict(old_dead, pid=6, cmd="find /c/tmp -delete", parent_alive=False)
    ls_r = dict(old_dead, pid=7, name="ls.exe", cmd="ls -laR /d", parent_alive=False)
    ls_plain = dict(old_dead, pid=8, name="ls.exe", cmd="ls -la /d", parent_alive=False)
    python = dict(young, pid=9, name="python.exe", cmd="python train.py", parent_alive=False, create_time=NOW - 9999)
    got = {x["pid"]: x for x in UM.orphan_scans([young, old_live, dead_young, grep_dead, find_exec, find_del, ls_r, ls_plain, python], NOW)}
    assert 1 not in got and 9 not in got                       # young + live parent: nothing; python is never a scan
    assert not got[2]["killable"]                              # old but its parent lives: alarm only
    assert got[3]["killable"] and got[7]["killable"] and got[8]["killable"] is False
    assert got[4]["killable"]                                                                # dead-parent grep -r is a read-only scan
    assert not got[5]["killable"] and not got[6]["killable"]                                 # writing finds: alarm only


def test_orphan_kill_uses_exact_pid_and_create_time():
    import subprocess
    import psutil
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        ct = psutil.Process(p.pid).create_time()
        assert not UM.kill_exact(p.pid, ct + 100)             # recycled-pid guard: other create time, untouched
        assert p.poll() is None
        assert UM.kill_exact(p.pid, ct)
        p.wait(10)
    finally:
        if p.poll() is None:
            p.kill()


# ---------------------------------------------------------------------------------------------------------- reset / attach / adopt (no double submit)
LIVE = {"jobs": [{"job": "rb_v7ab139_hard_b", "state": "running", "pending": 5, "running": 3, "done": 1},
                 {"job": "rb_v6tc_hard", "state": "running", "pending": 5, "running": 3, "done": 0},
                 {"job": "rb_v7ab139_medium", "state": "running", "pending": 5, "running": 3, "done": 0}], "hosts": {}}


def hitem(i, tag, **kw):
    return item(id=i, type="host_eval", spec={"argv": ["--model", "m.pt", "--tag", tag]}, **kw)


def test_attach_reset_cli(tmp_path):
    f = str(tmp_path / "b.jsonl")
    i = BL.add("host_eval", {"argv": ["--tag", "t1"]}, "user", "it", path=f)
    BL.main(["--file", f, "attach", i, "t1_b"])
    it = BL.load(f)[0]
    assert it["status"] == "running" and it["job"] == "t1_b"
    BL.main(["--file", f, "reset", i])
    it = BL.load(f)[0]
    assert it["status"] == "pending" and not it["job"] and BL.startable(it)


def test_attached_items_survive_reap_and_never_resubmit(tmp_path, monkeypatch):
    items = [hitem("bl001", "rb_v7ab139_hard", status="running", job="rb_v7ab139_hard_b", started=1),
             hitem("bl002", "rb_v6tc_hard", status="running", job="rb_v6tc_hard", started=1),
             hitem("bl003", "rb_v7ab139_medium", status="running", job="rb_v7ab139_medium", started=1)]
    m = make_monitor(tmp_path, monkeypatch, items)
    monkeypatch.setattr(UM, "daemon_status", lambda state: LIVE)
    m.reap(5000)
    assert [i["status"] for i in BL.load()] == ["running"] * 3
    low = {"a": {"ok": True, "ours": 0, "usable": 10}}
    assert m.autostart(sample(0, hosts=low), 9000) is None and m.started == []


def test_loss_requeue_then_adopts_live_job_instead_of_double_submit(tmp_path, monkeypatch):
    m = make_monitor(tmp_path, monkeypatch, [hitem("bl001", "rb_v7ab139_hard", status="running", job="gone", started=1)])
    monkeypatch.undo()
    monkeypatch.setattr(BL, "UTIL_DIR", str(tmp_path))
    monkeypatch.setattr(BL, "BACKLOG", str(tmp_path / "b.jsonl"))
    monkeypatch.setattr(UM, "UTIL_DIR", str(tmp_path))
    monkeypatch.setattr(UM, "EVENTS", str(tmp_path / "ev.jsonl"))
    monkeypatch.setattr(UM, "daemon_status", lambda state: {"jobs": [], "hosts": {}})
    m = UM.Monitor(dispatch_state=str(tmp_path), probe_hosts=False)
    m.reap(2000)                                                     # daemon lost it -> pending
    assert BL.load()[0]["status"] == "pending"
    submitted = []
    monkeypatch.setattr(UM, "run", lambda cmd, timeout=20: submitted.append(cmd) or (0, "x\n"))
    monkeypatch.setattr(UM, "daemon_status", lambda state: LIVE)     # meanwhile the operator started it by hand as rb_v7ab139_hard_b
    assert m.start(BL.load()[0], 2100) == "rb_v7ab139_hard_b"
    assert submitted == [] and BL.load()[0]["job"] == "rb_v7ab139_hard_b" and BL.load()[0]["status"] == "running"
    assert UM.find_live_job(LIVE, {"argv": ["--tag", "nothere"]}) == ""


# ---------------------------------------------------------------------------------------------------------- orphaned watcher pipelines (5 Nov 00:31: 17 tail/grep)
def pipe(pid, name, cmd, age, alive=False):
    return {"pid": pid, "name": name, "cmd": cmd, "create_time": NOW - age, "parent_alive": alive}


def real_orphans_17():
    """The 17 of 5 Nov: tail -F of smoke_driver.log / launcher.out / dispatch job logs, each piped to grep, started 22:33-23:25, seen at 00:31 (parent shell gone)."""
    logs = ["smoke_driver.log", "launcher.out", "dispatch/jobs/rb_v7ab139_hard_b.log", "dispatch/jobs/it09a_hard.log"]
    out = []
    for k in range(9):
        age = (58 + 4 * k) * 60 + 7 * k                    # 58 .. 90 min
        out.append(pipe(100 + 2 * k, "tail.exe", f"tail -F /c/Users/you/WarRoom/logs/{logs[k % 4]}", age))
        if k < 8:
            out.append(pipe(101 + 2 * k, "grep.exe", "grep --line-buffered -E 'DONE|ERROR|Traceback'", age))
    return out


def test_17_real_orphans_are_killed_and_alarm_once():
    f = real_orphans_17()
    assert len(f) == 17
    o = UM.orphan_scans(f, NOW)
    assert len(o) == 17 and all(x["killable"] for x in o)
    assert names(feed([(2, dict(orphan_scans=o))])) == ["ORPHAN-SCAN"]


def test_false_positives_of_5_nov_00_33_are_left_alone():
    subst = pipe(29012, "tail.exe", "tail -n 0 -F /c/WarRoomBot/alerts.log", 80)            # live alert watcher: exec 3< <(tail -F ...) -> dead parent pid, still read
    short = pipe(38592, "tail.exe", "tail -4", 25)
    assert UM.orphan_scans([subst, short], NOW) == []
    assert UM.orphan_scans([pipe(1, "tail.exe", "tail -4", 599), pipe(2, "grep.exe", "grep x f", 599), pipe(3, "find.exe", "find . -name x", 599)], NOW) == []
    # even a long-lived process-substitution watcher is only judged after 30 min (tail -F), other pipes after 10
    assert UM.orphan_scans([pipe(4, "tail.exe", "tail -F x.log", 1200)], NOW) == []
    assert UM.orphan_scans([pipe(5, "tail.exe", "tail -F x.log", 1801)], NOW)[0]["killable"]
    assert UM.orphan_scans([pipe(6, "grep.exe", "grep x f", 601)], NOW)[0]["killable"]
    assert UM.orphan_scans([pipe(7, "tail.exe", "tail -F x.log", 99999, alive=True)], NOW) == []     # a live watcher is none of our business
    assert not UM.orphan_scans([pipe(8, "grep.exe", "grep -r x /c/a", 700, alive=True)], NOW)[0]["killable"]    # old live grep: alarm only


def test_writing_sed_awk_never_auto_killed():
    for name, cmd in [("sed.exe", "sed -i s/a/b/ file"), ("sed.exe", "sed --in-place s/a/b/ f"), ("awk.exe", "awk {print>\"out\"} in"), ("awk.exe", "awk BEGIN{system(\"rm x\")}")]:
        o = UM.orphan_scans([pipe(1, name, cmd, 3600)], NOW)
        assert not o or not o[0]["killable"], cmd


def test_refill_guard_adds_the_next_rebench_after_ten_idle_minutes(tmp_path, monkeypatch):
    done = item(id="bl001", type="host_eval", status="done", ended=5, iteration="it9", spec={"argv": ["--model", "m.pt", "--tag", "t", "--fixed-n", "180"], "name": "t_x"})
    m = make_monitor(tmp_path, monkeypatch, [done])
    idle = {"a": {"ok": True, "ours": 0, "usable": 10}}
    assert m.refill_guard(sample(0, hosts=idle), 1000) is None            # idle only just now
    assert m.refill_guard(sample(0, hosts=idle), 1000 + 599) is None
    assert m.refill_guard(sample(0, hosts=idle, queue=3), 1000 + 700) is None   # work queued: the idle clock resets
    assert m.refill_guard(sample(0, hosts=idle), 2000) is None
    new = m.refill_guard(sample(0, hosts=idle), 2000 + 601)
    it = [i for i in BL.load() if i["id"] == new][0]
    assert it["spec"]["argv"][-1] == "240" and it["spec"]["name"] == "t_x_n240" and it["approved_by"] and it["status"] == "pending"
    assert m.refill_guard(sample(0, hosts=idle), 2000 + 2000) is None      # a startable item exists now: no second one


def test_refill_item_stops_at_the_cap_and_ignores_unapproved():
    mk = lambda n, **k: item(id="b", type="host_eval", status="done", spec={"argv": ["--fixed-n", str(n)]}, **k)
    assert BL.refill_item([mk(540)]) is not None and BL.refill_item([mk(600)]) is None
    assert BL.refill_item([mk(180, approved_by="")]) is None
