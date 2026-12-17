"""System 3's actors job (bot/rl_actors.py) and the dispatcher's batched kills (bot/dispatch.py), without hosts (docs/RL_PIPELINE.md).

    python -m pytest tests/test_rl_actors.py
a. slots follow the learner: finished games are not replaced while its backlog is over the cap, at least one game per host keeps running,
   the held games come back under 0.8 of the cap, a stale status is no cap, a stopped job issues nothing
b. kills are batched: ONE kill_many call per host, the hosts in parallel, every attempt's stage folder (and the task's cleanup) in it
c. the ssh kill script waits once for all of a host's attempts (TERM all, 2 s, KILL all), every pidfile quoted
d. a cancelled job's running attempts on two 'hosts' (this machine) are all dead afterwards: no orphan keeps writing its heartbeat
"""
import json
import os
import sys
import threading
import time
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import dispatch as D  # noqa: E402
from bot import rl_actors as RA  # noqa: E402


def bpath(p):
    return str(p).replace("\\", "/")


def status(p, queue_n, unsent):
    p.write_text(json.dumps({"queue_n": queue_n, "hosts": {h: {"unsent": u} for h, u in unsent.items()}}))


def test_a_slots_follow_the_learner_backlog(tmp_path):
    st = tmp_path / "status.json"
    job = RA.ActorJob("t", ["h1", "h2"], "/tree", max_backlog=100, status_path=str(st), log=lambda *a: None)
    ts = [job.task() for _ in range(6)]
    assert job.live == 6
    assert job.learner_backlog() is None
    assert len(job.on_final(ts[0], True)) == 1 and job.live == 6 and job.held == 0      # no status yet: replaced
    status(st, 90, {"h1": 20, "h2": 5})
    assert job.learner_backlog() == 115                                                   # 115 segments wait for the learner (> 100)
    for t in ts[1:5]:
        assert job.on_final(t, True) == []
    assert job.held == 4 and job.live == 2
    assert len(job.on_final(ts[5], False)) == 1                                           # live 1 < 2 hosts: replaced all the same
    assert job.held == 4 and job.live == 2 and job.n_failed == 1 and job.n_ok == 5
    assert job.top_up() == [] and job.held == 4                                           # 115 is not under 0.8 x 100
    status(st, 70, {"h1": 9, "h2": 0})
    new = job.top_up()                                                                    # 79 < 80: the 4 held games come back
    assert len(new) == 4 and job.held == 0 and job.live == 6
    assert len({t.id for t in ts + new}) == 10                                            # every game its own id (its seeds)
    status(st, 500, {})
    old = time.time() - 600
    os.utime(st, (old, old))
    assert job.learner_backlog() is None                                                  # a stale status (no learner): no cap
    assert len(job.on_final(new[0], True)) == 1
    job.stopped = True
    assert job.on_final(new[1], True) == [] and job.top_up() == []
    assert [s[1:] for s in job.backlog_samples] == [(115, 4, 2), (79, 0, 6), (None, 0, 5)]


class KillRecorder(D.LocalRunner):
    def __init__(self):
        super().__init__()
        self.calls, self.mu = [], threading.Lock()

    def kill_many(self, host, items, after=""):
        t0 = time.time()
        time.sleep(1.0)
        with self.mu:
            self.calls.append((host, sorted(pf for pf, _ in items), after, t0))


def test_b_kills_are_batched_per_host_and_parallel():
    task = NS(root="/r", cleanup=lambda h, sd: f"echo cleaned {sd}")
    victims = [NS(host=h, task=task, name=f"a{i}", handle={}) for i, h in enumerate("AABCCC")]
    d = D.Dispatcher([], KillRecorder(), caps={}, start={}, mins={}, serve=True, log=lambda *a: None)
    t0 = time.time()
    d._kill_batch(victims, task_cleanup=True)
    dt = time.time() - t0
    calls = {c[0]: c for c in d.runner.calls}
    assert sorted(calls) == ["A", "B", "C"] and len(d.runner.calls) == 3                 # one ssh per host
    assert dt < 2.5, dt                                                                   # the hosts in parallel (1 s each)
    assert calls["C"][1] == ["/r/stage/a3/pid", "/r/stage/a4/pid", "/r/stage/a5/pid"]
    assert "rm -rf /r/stage/a3" in calls["C"][2] and "echo cleaned /r/stage/a5" in calls["C"][2]
    d.runner.calls.clear()
    d._kill_batch(victims[:2], task_cleanup=False)                                        # shutdown(): the stage folders only
    assert len(d.runner.calls) == 1 and "cleaned" not in d.runner.calls[0][2] and "rm -rf /r/stage/a1" in d.runner.calls[0][2]


def test_c_ssh_kill_script_waits_once():
    s = D.SSHRunner().kill_many_script(["/r/stage/a 1/pid", "/r/stage/b/pid"])
    assert s.count("sleep 2") == 1 and s.index("-TERM") < s.index("sleep 2") < s.index("-KILL")
    assert s.count("'/r/stage/a 1/pid'") == 2 and s.count("/r/stage/b/pid") == 2


def test_d_cancel_kills_every_running_attempt(tmp_path):
    hb = [tmp_path / f"hb{i}" for i in range(4)]
    root = tmp_path / "k"
    root.mkdir()
    ts = [D.Task(id=f"long{i}", kind="k", cls="post", root=bpath(root),
                 script=lambda h, a, i=i: f"while true; do date +%s%N > {bpath(hb[i])}; sleep 0.1; done", check=lambda h, a: "true")
          for i in range(4)]
    d = D.Dispatcher([], D.LocalRunner(), caps={}, start={}, mins={}, adapt=False, window=0.4, poll=0.05, serve=True, log=lambda *a: None)
    for h in ("A", "B"):
        d.add_host(h, {"post": 2}, {"post": 2}, {"post": 1})
    th = threading.Thread(target=d.run, daemon=True)
    th.start()
    d.submit_job("k", ts)
    t_end = time.time() + 30
    while not all(p.exists() for p in hb) and time.time() < t_end:
        time.sleep(0.2)
    assert all(p.exists() for p in hb)
    d.cancel_job("k", kill=True)
    assert d.wait_job("k", 60) == "cancelled"
    time.sleep(1.5)
    snap = [p.read_text() for p in hb]
    time.sleep(0.8)
    assert [p.read_text() for p in hb] == snap, "a killed attempt is still running (orphan)"
    d.close()
    th.join(60)
    assert not th.is_alive()


if __name__ == "__main__":
    import tempfile
    from pathlib import Path
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            if "tmp_path" in fn.__code__.co_varnames[:fn.__code__.co_argcount]:
                fn(Path(tempfile.mkdtemp()))
            else:
                fn()
            print(name, "ok")


def test_e_canary_passes_only_a_whole_tape():
    """(5 Nov) the canary: one real game with the job's own flags before any actor starts; a broken tape, an error, too few segments,
    a broken chain or no record at all stops the job (a broken tape once reached 77 actors)."""
    job = RA.ActorJob("cz", ["hostc"], "/t/tree", 64, ["hard_nocheat+oil"], extra="--units-decode any --no-plan", exe="X.exe")

    class Fake:
        def __init__(self, out, rc=0):
            self.out, self.rc, self.scripts = out, rc, []

        def quick(self, host, script, timeout=120):
            self.scripts.append((host, script))
            return self.rc, self.out
    good = {"segments": 5, "decisions": 312, "broken": None, "error": "", "chain_bad": 0, "lost_decisions": 0, "length_s": 480.0}
    cases = [(good, True, ""), (dict(good, broken="IndexError: tuple index out of range"), False, "broken tape"),
             (dict(good, error="RuntimeError: x"), False, "error"), (dict(good, segments=2), False, "segments < 3"),
             (dict(good, chain_bad=1), False, "chain_bad"), (None, False, "no record")]
    for rec, ok, why in cases:
        fk = Fake(("RC=0\n" + json.dumps(rec) + "\nLOG tail\n") if rec is not None else "RC=1\nLOG Traceback: boom\n")
        r = RA.canary(job, "hostc", minutes=8, min_segments=3, runner=fk, log=lambda *x: None)
        assert r["ok"] is ok and why in r["why"], (rec, r["why"])
        host, sc = fk.scripts[0]
        assert host == "hostc" and "WARROOM_PLAY_EXE=X.exe" in sc and "/t/tree/tools/rl/actor_task.sh" in sc and "spool_hostc" in sc
        assert "--units-decode any --no-plan --minutes 8" in sc and "hard_nocheat+oil" in sc and " 64 " in sc
        assert "rm -rf" in sc, "the canary leaves nothing behind"


def test_canary_bar_scales_with_the_game_length():
    """6 Nov: a 5-minute canary made 2 segments (107-123 decisions at T=64) and failed 'segments < 3' on a coin flip."""
    assert RA.canary_min_segments(5, 64, 3) == 2
    assert RA.canary_min_segments(8, 64, 3) == 3
    assert RA.canary_min_segments(1, 64, 3) == 2 and RA.canary_min_segments(30, 64, 3) == 3
    job = RA.ActorJob("cz", ["hostc"], "/t/tree", 64, ["hard_nocheat+oil"], extra="--no-plan", exe="X.exe")
    rec = {"segments": 2, "decisions": 107, "broken": None, "error": "", "chain_bad": 0, "lost_decisions": 0, "length_s": 300.0}

    class Fake:
        def quick(self, host, script, timeout=120):
            return 0, "RC=0\n" + json.dumps(rec) + "\n"
    assert RA.canary(job, "hostc", minutes=5, min_segments=3, runner=Fake(), log=lambda *x: None)["ok"]
    rec["segments"] = 1
    assert not RA.canary(job, "hostc", minutes=5, min_segments=3, runner=Fake(), log=lambda *x: None)["ok"]


def test_f_the_cap_counts_fresh_segments_only(tmp_path, monkeypatch):
    """(5 Nov) rlnp0's policy block began with ~8800 warm-up segments waiting; 4802 of them were dropped stale, unread, and the cap
    held the games that would have made fresh data. The cap counts raw x (1 - the stale share of the learner's recent screening)."""
    st = tmp_path / "status.json"
    job = RA.ActorJob("t", ["h1", "h2"], "/tree", max_backlog=100, status_path=str(st), log=lambda *a: None)

    def put(queue_n, stale, learned, **kw):
        st.write_text(json.dumps({"queue_n": queue_n, "hosts": {"h1": {"unsent": 0}}, "counts": {"stale_dropped": stale,
                                  "learned_segments": learned}, **kw}))
    put(500, 1000, 5000)
    assert job.learner_backlog() == 500 and job.last_backlog == (500, 500, 0.0)          # no screening seen yet: all of it counts
    put(500, 1090, 5010)
    assert job.learner_backlog() == 50 and job.last_backlog[2] == 0.9                    # 90 of the last 100 screened were stale
    ts = [job.task() for _ in range(4)]
    assert len(job.on_final(ts[0], True)) == 1 and job.held == 0                          # 50 fresh < 100: the game is replaced
    put(500, 1092, 5110)                                                                 # the stale part passes: 92 stale of 202 in the window
    assert job.learner_backlog() == int(round(500 * (1 - 92 / 202)))
    put(500, 3, 40)                                                                       # a new learner: its counters started again
    assert job.learner_backlog() == 500 and job.last_backlog[2] == 0.0
    put(500, 3, 40, backlog_fresh=7)                                                      # a learner that counts it itself
    assert job.learner_backlog() == 7
    monkeypatch.setattr(RA, "STALE_WINDOW_S", 0.2)
    job2 = RA.ActorJob("t2", ["h1"], "/tree", max_backlog=100, status_path=str(st), log=lambda *a: None)
    for stale, learned in ((0, 0), (100, 0), (100, 0)):
        put(300, stale, learned)
        job2.learner_backlog()
        time.sleep(0.15)
    put(300, 100, 100)
    time.sleep(0.1)
    assert job2.learner_backlog() == 300                                                  # the old stale burst left the window


def test_h_no_learner_the_cap_counts_this_jobs_spool_segments(tmp_path):
    """(5 Nov) block 2's actors start while the GPU is busy, before the learner: with no learner status the cap used to be off, so the
    hosts would fill their spools without bound. With spool_cap the cap counts this job's own unsent segments on the hosts."""
    class R:
        def __init__(self):
            self.n, self.cmds, self.down = {"h1": 0, "h2": 0}, [], set()

        def quick(self, h, cmd, timeout):
            self.cmds.append((h, cmd))
            return (255, "ssh: no route") if h in self.down else (0, f"{self.n[h]}\n")
    st, r = tmp_path / "status.json", R()
    job = RA.ActorJob("t", ["h1", "h2"], "/tree", max_backlog=100, status_path=str(st), log=lambda *a: None, runner=r, spool_cap=True)
    ts = [job.task() for _ in range(6)]
    assert job.learner_backlog() is None                                                  # not counted yet: no cap
    r.n = {"h1": 70, "h2": 50}
    job.count_spools()
    assert job.learner_backlog() == 120 and job.last_backlog == (120, 120, None)
    h, cmd = r.cmds[0]
    assert f"{job.R}/spool_{h}/in" in cmd and f"-newermt @{int(job.t0)}" in cmd           # only this job's segments, on each host's spool
    new = job.on_final(ts[0], True)                                                       # per host (6 Nov): h1 70 > its cap 50, h2 50 is not
    assert len(new) == 1 and new[0].avoid == {"h1"} and job.held == 0
    r.n = {"h1": 70, "h2": 60}
    job.count_spools()
    assert job.on_final(ts[1], True) == [] and job.held == 1                              # both over their caps: the game is not replaced
    r.n, r.down = {"h1": 10, "h2": 0}, {"h2"}
    job.count_spools()
    assert job.learner_backlog() == 70                                                    # h2 did not answer: its last count (60) stays
    back = job.top_up()
    assert len(back) == 1 and job.held == 0 and back[0].avoid == {"h2"}                   # h1 10 < 0.8 x 50: back, on h1
    status(st, 500, {"h1": 0})
    assert job.learner_backlog() == 500 and job.hosts_over() is None                      # a learner is running: its status decides
    job2 = RA.ActorJob("t2", ["h1"], "/tree", max_backlog=100, status_path=str(tmp_path / "none.json"), log=lambda *a: None, runner=r)
    job2.spool_n = {"h1": 999}
    assert job2.learner_backlog() is None                                                 # spool_cap off: no learner = no cap, as before


def test_i_a_stale_pile_of_3000_holds_no_fresh_game(tmp_path):
    """(6 Nov) block 2's learner started with 3166 segments waiting (block 1's leftovers in front): the cap counted them all and held 80
    of 86 games on every host. The learner now counts per host only what it will still learn (version inside --max-lag); the cap is
    per host (each host's share of max_backlog by its games): a host over it gets no new game, a game is held only when all are over."""
    st = tmp_path / "status.json"
    hosts = ["hosta", "hostb", "hostc", "hostd"]
    job = RA.ActorJob("t", hosts, "/tree", max_backlog=600, status_path=str(st), log=lambda *a: None)
    job.share = {"hosta": 0.4, "hostb": 0.3, "hostc": 0.15, "hostd": 0.15}         # run() sets it from the start slots

    def put(fresh, unsent):
        st.write_text(json.dumps({"queue_n": 1200, "backlog_fresh": sum(fresh.values()),
                                  "hosts": {h: {"unsent": unsent[h], "fresh": fresh[h]} for h in hosts}}))
    # a stale pile of 3000 (1200 queued, 1800 unsent, all of it over --max-lag), nothing fresh yet
    put({h: 0 for h in hosts}, {"hosta": 1300, "hostb": 200, "hostc": 150, "hostd": 150})
    ts = [job.task() for _ in range(40)]
    for t in ts:
        new = job.on_final(t, True)
        assert len(new) == 1 and not new[0].avoid, "a stale pile held a fresh game"
    assert job.held == 0 and job.learner_backlog() == 0
    # hosta's own fresh backlog is over its cap (240): its replacement game avoids hosta, the others still play
    put({"hosta": 300, "hostb": 10, "hostc": 5, "hostd": 0}, {"hosta": 100, "hostb": 0, "hostc": 0, "hostd": 0})
    new = job.on_final(job.task(), True)
    assert len(new) == 1 and new[0].avoid == {"hosta"} and job.held == 0
    # every host over its cap: held (at least one game per host keeps running)
    put({"hosta": 300, "hostb": 200, "hostc": 100, "hostd": 100}, {h: 0 for h in hosts})
    assert job.on_final(job.task(), True) == [] and job.held == 1
    put({"hosta": 300, "hostb": 200, "hostc": 100, "hostd": 50}, {h: 0 for h in hosts})   # hostd 50 < 0.8 x 90: room again
    back = job.top_up()
    assert len(back) == 1 and job.held == 0 and back[0].avoid == {"hosta", "hostb", "hostc"}
    # an older learner without per-host numbers: the total decides, as before
    st.write_text(json.dumps({"queue_n": 700, "hosts": {"hosta": {"unsent": 0}}}))
    assert job.hosts_over() is None or job.learner_backlog() is not None
    assert job.learner_backlog() == 700 and job.hosts_over() is None


def test_g_status_file_with_the_controller_heartbeat_and_alarms(tmp_path, monkeypatch):
    monkeypatch.setattr(RA, "PC_RL", str(tmp_path))
    monkeypatch.setattr(RA, "ALERTS", str(tmp_path / "alerts.log"))
    (tmp_path / "t").mkdir()

    class R:
        off = 0.0

        def ssh_stats(self):
            return {"lost": 2, "offline_now_s": self.off}
    ctl = {"alive": True, "beat_age_s": 3.0, "errors": 0, "pc_offline_s": 0.0, "adapt": True}
    d = NS(controller_status=lambda: dict(ctl), cond=threading.Lock(), target={("h1", "game"): 7}, active={("h1", "game"): 6},
           dead_hosts={"h1": time.time() + 100})
    job = RA.ActorJob("t", ["h1"], "/tree", runner=R(), status_path=str(tmp_path / "none.json"), log=lambda *a: None)
    ctl.update(alive=False, beat_age_s=None)                                               # its thread has not beaten yet: no alarm
    job.write_status(d)
    ctl.update(alive=True, beat_age_s=3.0)
    s = job.write_status(d)
    on_disk = json.loads((tmp_path / "t" / "actors_status.json").read_text())
    assert on_disk["controller"]["alive"] and on_disk["slots"] == {"h1": 7} and on_disk["running"] == {"h1": 6}
    assert on_disk["quarantined"] == ["h1"] and on_disk["ssh"]["lost"] == 2 and s["games_ok"] == 0
    assert not (tmp_path / "alerts.log").exists()
    ctl.update(alive=False, beat_age_s=900.0)
    job.write_status(d)
    job.write_status(d)                                                                   # raised once, not every 5 s
    R.off = 42.0
    job.write_status(d)
    ctl.update(alive=True, beat_age_s=2.0)
    R.off = 0.0
    job.write_status(d)
    lines = (tmp_path / "alerts.log").read_text().splitlines()
    assert [ln.split()[1:3] for ln in lines] == [["RAISE", "ACTORS-CONTROLLER-DEAD"], ["RAISE", "PC-OFFLINE"], ["CLEAR", "ACTORS-CONTROLLER-DEAD"],
                                                 ["CLEAR", "PC-OFFLINE"]]
