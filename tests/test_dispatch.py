"""bot/dispatch.py with 'hosts' that are this machine (LocalRunner): pull scheduling, the done-only-after-check rule, retries, backup tasks."""
import os
import subprocess
import sys
import time

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bot import dispatch as D  # noqa: E402

pytestmark = pytest.mark.skipif(subprocess.run(["bash", "-c", "base64 --version >/dev/null && tar --version >/dev/null"]).returncode != 0, reason="needs bash, base64, tar")


def bpath(p):
    """a path bash (git bash on Windows) understands"""
    p = str(p).replace("\\", "/")
    return "/" + p[0].lower() + p[2:] if len(p) > 2 and p[1] == ":" else p


def mk(root, tid, body, check=None, cls="post", **kw):
    """task writing into its stage out/ dir: script `body` (shell, $A = attempt dir), check default: out/<tid>.txt is non-empty"""
    return D.Task(id=tid, kind=kw.pop("kind", "k"), cls=cls, root=bpath(root), script=lambda h, a: f"A={a}; {body}",
                  check=lambda h, a: check or f"test -s {a}/out/{tid}.txt", final_check=lambda o: f"test -s {bpath(root)}/{tid}.txt", **kw)


def run(root, tasks, hosts=("A", "B"), slots=2, **kw):
    d = D.Dispatcher(list(hosts), D.LocalRunner(), caps={"post": {h: slots for h in hosts}, "game": {}}, adapt=False, poll=0.05,
                     log=lambda *a: None, **kw)
    d.add(tasks)
    return d, d.run()


def test_tasks_done_and_committed(tmp_path):
    ts = [mk(tmp_path, f"t{i}", f"echo hello{i} > $A/out/t{i}.txt") for i in range(8)]
    d, rep = run(tmp_path, ts)
    assert rep["done"] == 8 and not rep["failed"]
    for i in range(8):
        assert (tmp_path / f"t{i}.txt").read_text().strip() == f"hello{i}"
    assert not (tmp_path / "stage").exists() or not any((tmp_path / "stage").iterdir())


def test_crash_is_retried_never_done(tmp_path):
    """The 4 Nov class: the step raised, the 'done' was written anyway.  A task that crashes (rc != 0) after writing its output is retried
    on the pool and, when it crashes every time, ends FAILED with its reason; its output is never put in place and never counted done."""
    always = mk(tmp_path, "crash", "echo partial > $A/out/crash.txt; python -c \"raise AttributeError('rs_score')\"; exit $?")
    flaky_flag = bpath(tmp_path / "flag")
    flaky = mk(tmp_path, "flaky", f"if [ -e {flaky_flag} ]; then echo ok > $A/out/flaky.txt; else touch {flaky_flag}; echo partial > $A/out/flaky.txt; exit 3; fi")
    good = mk(tmp_path, "good", "echo ok > $A/out/good.txt")
    d, rep = run(tmp_path, [always, flaky, good])
    assert rep["done"] == 2
    assert set(rep["failed"]) == {"crash"} and "rc=" in rep["failed"]["crash"]
    assert always.state == "failed" and always.attempts == D.MAX_ATTEMPTS
    assert flaky.state == "done" and flaky.attempts == 2          # retried after the crash, then passed
    assert not (tmp_path / "crash.txt").exists()                  # the crashed attempt's output was never committed
    assert not list((tmp_path / ".committed").glob("crash.*"))
    assert list((tmp_path / ".committed").glob("flaky.*"))
    fails = [e for e in d.events if e.get("ev") == "attempt" and e["task"] == "crash"]
    assert len(fails) == D.MAX_ATTEMPTS and not any(e["ok"] for e in fails)


def test_rc0_but_bad_output_is_not_done(tmp_path):
    """rc=0 is not enough: the check (here: a non-empty output) decides."""
    t = mk(tmp_path, "empty", ": > $A/out/empty.txt")
    d, rep = run(tmp_path, [t])
    assert rep["done"] == 0 and "empty" in rep["failed"] and "check failed" in rep["failed"]["empty"]
    assert not (tmp_path / "empty.txt").exists()


def test_no_result_marker_is_not_done(tmp_path):
    """A script that ends the whole shell early (exit 0 from the wrapper's level cannot happen, but a killed run has no marker): not done."""
    t = mk(tmp_path, "killed", "echo x > $A/out/killed.txt; kill -9 $$")
    d, rep = run(tmp_path, [t])
    assert rep["done"] == 0 and "killed" in rep["failed"]


def test_final_check_failure_is_not_done(tmp_path):
    t = mk(tmp_path, "gone", "echo x > $A/out/gone.txt")
    t.final_check = lambda o: "false"
    d, rep = run(tmp_path, [t])
    assert rep["done"] == 0 and "final check" in rep["failed"]["gone"]


def test_pull_gives_the_fast_host_more_tasks(tmp_path):
    ts = [mk(tmp_path, f"p{i}", f"{'sleep 0.9' if False else ''} echo {i} > $A/out/p{i}.txt") for i in range(0)]
    ts = []
    for i in range(24):
        ts.append(D.Task(id=f"p{i}", kind="k", cls="post", root=bpath(tmp_path),
                         script=lambda h, a, i=i: f"A={a}; sleep {1.2 if h == 'A' else 0.2}; echo {i} > $A/out/p{i}.txt",
                         check=lambda h, a, i=i: f"test -s {a}/out/p{i}.txt"))
    d, rep = run(tmp_path, ts, slots=1)
    n = {h: sum(1 for t in ts if t.host == h) for h in "AB"}
    assert rep["done"] == 24 and n["B"] > 2 * n["A"], n


def test_backup_task_first_result_wins_and_loser_is_killed(tmp_path):
    """The last task sits on the slow host A; B is idle: it is re-issued on B, B's result wins, A's process tree is killed (no orphan)."""
    hb = tmp_path / "heartbeat"
    slow = D.Task(id="slow", kind="k", cls="post", root=bpath(tmp_path),
                  script=lambda h, a: (f"A={a}; if [ {h} = A ]; then while true; do date +%s%N > {bpath(hb)}; sleep 0.2; done; "
                                       f"else sleep 0.5; echo {h} > $A/out/slow.txt; fi"),
                  check=lambda h, a: f"test -s {a}/out/slow.txt")
    d = D.Dispatcher(["A", "B"], D.LocalRunner(), caps={"post": {"A": 1, "B": 1}, "game": {}}, start={"post": {"A": 1, "B": 0}},
                     adapt=False, poll=0.05, backup_after=1.0, log=lambda *a: None)
    d.add([slow])

    def release():                                    # B joins after A has the task
        time.sleep(1.0)
        with d.cond:
            d.target[("B", "post")] = 1
            d.cond.notify_all()
    import threading
    threading.Thread(target=release, daemon=True).start()
    t0 = time.time()
    rep = d.run()
    assert rep["done"] == 1 and slow.host == "B" and time.time() - t0 < 30
    assert (tmp_path / "slow.txt").read_text().strip() == "B"
    assert any(e.get("ev") == "backup_loser" for e in d.events)
    a = hb.read_text()
    time.sleep(1.0)
    assert hb.read_text() == a, "the loser is still writing its heartbeat"


def test_backoff_on_throughput_drop_bbr():
    from bot.dispatch import backoff_needed
    hist = [(1.0, 8), (1.1, 8), (1.0, 8)]
    assert not backoff_needed(hist, 0.9, 8)          # noise
    assert backoff_needed(hist, 0.5, 8)              # another user's job took cores: rate halved at the same slots
    assert not backoff_needed([(1.0, 12)], 0.2, 8)   # the peak had more slots; fewer slots is expected to be slower, and too little history
    assert not backoff_needed([(1.0, 12), (1.0, 12)], 0.2, 8)
    assert not backoff_needed([], 0.0, 8)


def test_progress_controller_drives_game_slots_from_the_probe_and_keeps_cumulative_progress(tmp_path):
    """flag path: runner.progress() -> Dispatcher._progress_step -> ProgressSlots; a deleted samples file does not lose progress"""
    from bot.slot_ctl import ProgressSlots

    class R(D.LocalRunner):
        t = 0.0
        files = {}

        def progress(self, host):
            return dict(self.files), 1.0

        def capacity(self, host):                       # no core probe: the rate rule alone (the core-guided path has its own tests)
            return None

    r = R()
    p = ProgressSlots(str(tmp_path / "cap.json"))
    d = D.Dispatcher([], r, caps={}, adapt=False, poll=0.05, log=lambda *a: None, pctl=p)
    d.add_host("A", {"game": 64}, start={"game": 8}, mins={"game": 2})
    d.add([mk(tmp_path, f"g{i}", "true", cls="game") for i in range(200)])
    key = ("A", "game")
    d.active[key] = 8
    clock, gen = [0.0], 0
    import bot.dispatch as DD
    real = DD.time.time
    DD.time.time = lambda: clock[0]
    try:
        for i in range(14):
            clock[0] += 60
            n = d.target[key]
            d.active[key] = n
            for j in range(min(n, 40)):                                         # every running game advances 60 s per window; capacity 40
                k = f"g{gen}f{j}"
                r.files[k] = r.files.get(k, 0.0) + 60.0
            if i == 7:
                gen += 1
                r.files = {}                                                       # samples files vanished: cumulative progress must not drop
            d._progress_step("A", "game", key)
    finally:
        DD.time.time = real
        d.stop = True
    assert 30 <= d.target[key] <= 44, d.target[key]
    assert ProgressSlots(str(tmp_path / "cap.json")).initial(key, 8, 2, 64) >= 30


def test_jsonl_merge_is_idempotent_across_runs_and_attempts(tmp_path):
    """a row (res.jsonl line) is appended once however many runs/attempts deliver it (35 exact within-host duplicates came from SPRT replays after
    restarts, each delivering the same deterministic row under a new run id); a different row for the same seed is still kept."""
    rows = ['{"game": 15, "won": true}', '{"game": 16, "won": false}']

    def once(rowlines):
        body = "mkdir -p $A/merge $A/out; printf '%s\n' " + " ".join(f"'{r}'" for r in rowlines) + " > $A/merge/res.jsonl; echo x > $A/out/t.txt"
        run(tmp_path, [mk(tmp_path, "t", body)], hosts=("A",), slots=1)
        time.sleep(1.1)                                # a new Dispatcher gets a new run id (int seconds)

    once(rows)
    once(rows)                                         # replay after a restart: same rows, new run id
    once(rows[:1] + ['{"game": 21, "won": true}'])
    got = (tmp_path / "res.jsonl").read_text().splitlines()
    assert got == rows + ['{"game": 21, "won": true}'], got


def _ctl_dispatcher():
    import types
    from bot import dispatch as D
    d = D.Dispatcher(["A"], D.LocalRunner(), caps={"game": {"A": 48}}, mins={"game": {"A": 4}}, adapt=False, window=120.0, log=lambda *a: None)
    key = ("A", "game")
    d.target[key] = 32
    d.active[key] = 32
    d.tasks["x"] = types.SimpleNamespace(state="pending", cls="game", job="main")
    return d, key


def test_controller_skips_a_mass_restart_and_does_not_test_gain_at_the_same_slots():
    """rlnp0 6 Nov 00:34: after an ssh outage every game restarted at once; 'games completed' fell at the same slots and the controller
    cut hosta 32 -> 17. A disturbed window is skipped with its history dropped; a gain test needs two different slot counts."""
    d, key = _ctl_dispatcher()
    prev = {}
    for rate in (10.0, 10.0, 13.0):                       # three clean windows: probing up (+4 each time, nothing is flipped)
        d.win[key] = [rate * 120]
        d.active[key] = d.target[key]
        d._controller_window(prev)
    assert d.target[key] > 32
    t = d.target[key]
    d.active[key] = t
    d.starts[key] = 100                                   # a mass restart: 100 game starts in one window, and almost nothing completed
    d.win[key] = [1.0 * 120]
    d._controller_window(prev)
    assert d.target[key] == t and prev[key]["hist"] == [], "a mass-restart window must not move the slots or leave history"
    d.quar_t["A"] = d.win_t0 + 1                          # a quarantine inside the next window
    d.win[key] = [0.5 * 120]
    d._controller_window(prev)
    assert d.target[key] == t


def test_controller_same_slots_noise_does_not_flip_direction():
    d, key = _ctl_dispatcher()
    d.target[key] = 48                                    # at the cap: the count cannot change, so every window is at the same slots
    prev = {}
    for rate in (10.0, 8.0, 9.0, 7.5):
        d.win[key] = [rate * 120]
        d._controller_window(prev)
    assert prev[key]["dir"] == +1 and d.target[key] == 48


def test_controller_slot_event_survives_a_dict_capacity_probe():
    """rlnp0 5-6 Nov: the slot event read pr[0] of runner.capacity(), which is a dict: KeyError: 0 killed the controller thread at its first
    slot move (traceback in actors.err).  The probe is read by key, any shape, and the move still happens."""
    d, key = _ctl_dispatcher()
    for probe in ({"host": "A", "ours": 3.0, "others": 1.0}, [1.0, 2.0], None, 7, {}):
        d.runner = type("R", (), {"capacity": lambda self, h, p=probe: p})()
        d.target[key] = 32
        prev = {}
        for rate in (10.0, 13.0, 16.0):
            d.win[key] = [rate * 120]
            d.active[key] = d.target[key]
            d._controller_window(prev)
        assert d.target[key] > 32, probe
