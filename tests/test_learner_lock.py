"""bot/learner_lock.py: ONE learner on the PC, whatever starts it, on any device (the operator's class fix, 4 Nov). Real processes on a
temporary lock file (WARROOM_LEARNER_LOCK), never the PC's own lock.

    python -m pytest tests/test_learner_lock.py
a. two learners cannot hold it at once: the second refuses (naming the holder) or, with a wait, gets it only after the first has ended
b. atomic: six processes started together, exactly one holds it
c. stale: a dead holder's lock and an old corrupt file are taken over; a writer mid-write (a fresh empty file) is not
d. inherited: a launcher's child learner runs under the launcher's lock and does not release it; the same process may take it again
e. no-op where there is no lock folder (a Linux host)
f. every learner entry point refuses while another process holds it: bot.imitate train, bot.online train, bot.gpu_learner, bot.impala,
   and tools/train_local.py rl (the preflight names the lock)
"""
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bot import learner_lock as LL  # noqa: E402

HOLD = ("import sys, time; sys.path.insert(0, %r)\n"
        "from bot import learner_lock as L\n"
        "go = sys.argv[4] if len(sys.argv) > 4 else ''\n"
        "while go and not __import__('os').path.exists(go): time.sleep(0.01)\n"
        "h = L.acquire(sys.argv[1], out='t', wait_s=float(sys.argv[2]))\n"
        "print('GOT', h.owned, h.inherited, flush=True)\n"
        "time.sleep(float(sys.argv[3]))\n") % ROOT


def env_for(lock):
    e = {k: v for k, v in os.environ.items() if k != "PYTEST_CURRENT_TEST"}     # a learner outside pytest: a refusal is a SystemExit
    e["WARROOM_LEARNER_LOCK"] = str(lock)
    e["WARROOM_LOCK_WAIT_S"] = "0"                 # imitate waits 600 s by default (auto-resume); the test must refuse at once
    e["PYTHONPATH"] = ROOT
    return e


def hold(lock, who="A", wait=0.0, secs=4.0, go=""):
    return subprocess.Popen([sys.executable, "-c", HOLD, who, str(wait), str(secs)] + ([go] if go else []), env=env_for(lock),
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=ROOT)


def wait_held_by(lock, pid, t=20.0):
    t_end = time.time() + t
    while time.time() < t_end:
        rec, _ = LL.read(str(lock))
        if rec and rec.get("pid") == pid:
            return rec
        time.sleep(0.05)
    raise AssertionError(f"the lock was not taken by {pid}")


def test_a_two_learners_never_hold_it_at_once(tmp_path):
    lock = tmp_path / "gpu_train.lock"
    a = hold(lock, "A", 0, 4)
    wait_held_by(lock, a.pid)
    b = hold(lock, "B", 0, 0)
    out, err = b.communicate(timeout=60)
    assert b.returncode != 0 and "GOT" not in out and "another learner holds" in err and f"pid {a.pid}" in err, (out, err)
    t0 = time.time()
    c = hold(lock, "C", 30, 0)
    out_c, err_c = c.communicate(timeout=90)
    a.communicate(timeout=60)
    assert "GOT True False" in out_c, err_c
    assert time.time() - t0 > 1.0                       # C waited for A to end, then held it
    assert not lock.exists()                            # and released it at its exit


def test_b_atomic(tmp_path):
    lock, go = tmp_path / "gpu_train.lock", tmp_path / "go"
    ps = [hold(lock, f"P{i}", 0, 3, go=str(go)) for i in range(6)]
    time.sleep(3.0)                                     # every interpreter up and spinning on the go file
    go.write_text("go")
    outs = [p.communicate(timeout=90) for p in ps]
    got = [i for i, (o, _) in enumerate(outs) if "GOT True" in o]
    assert len(got) == 1, outs
    assert all("another learner holds" in e for i, (_, e) in enumerate(outs) if i not in got)


def test_c_stale_and_mid_write(tmp_path, monkeypatch):
    lock = tmp_path / "gpu_train.lock"
    monkeypatch.setenv("WARROOM_LEARNER_LOCK", str(lock))
    p = subprocess.Popen([sys.executable, "-c", "print(1)"], stdout=subprocess.PIPE)
    import psutil
    ct = psutil.Process(p.pid).create_time()
    p.communicate()
    lock.write_text(json.dumps({"pid": p.pid, "ctime": ct, "out": "dead", "who": "dead"}))
    h = LL.acquire("test", wait_s=0)                    # the holder is dead: taken over
    assert h.owned and LL.read(str(lock))[0]["pid"] == os.getpid()
    h.release()
    assert not lock.exists()
    lock.write_text("{corrupt")
    old = time.time() - 60
    os.utime(lock, (old, old))
    h = LL.acquire("test", wait_s=0)                    # an old corrupt file: taken over
    assert h.owned
    h.release()
    lock.write_text("")                                 # a writer between its create and its write ...
    a = hold(tmp_path / "other.lock", "A", 0, 6)        # (a live process to name as the holder)
    wait_held_by(tmp_path / "other.lock", a.pid)
    ct_a = psutil.Process(a.pid).create_time()
    q = hold(lock, "Q", 0, 0)
    time.sleep(1.0)
    lock.write_text(json.dumps({"pid": a.pid, "ctime": ct_a, "out": "live", "who": "A"}))   # ... then writes a live record
    out, err = q.communicate(timeout=60)
    assert "GOT" not in out and "another learner holds" in err, (out, err)
    a.communicate(timeout=60)


def test_d_inherited_and_reentrant(tmp_path, monkeypatch):
    lock = tmp_path / "gpu_train.lock"
    parent = ("import subprocess, sys, time; sys.path.insert(0, %r)\n"
              "from bot import learner_lock as L\n"
              "h = L.acquire('launcher', out='t')\n"
              "c = subprocess.run([sys.executable, '-c', %r, 'child', '0', '0'], capture_output=True, text=True)\n"
              "print('CHILD', c.stdout.strip(), c.returncode, flush=True)\n"
              "r, _ = L.read()\n"
              "print('AFTER', r['pid'] == __import__('os').getpid(), flush=True)\n") % (ROOT, HOLD)
    p = subprocess.run([sys.executable, "-c", parent], env=env_for(lock), capture_output=True, text=True, timeout=120, cwd=ROOT)
    assert "CHILD GOT False True 0" in p.stdout, p.stdout + p.stderr     # the child learner runs under the launcher's lock
    assert "AFTER True" in p.stdout                                      # and leaves it to the launcher
    assert not lock.exists()                                             # released at the launcher's exit
    monkeypatch.setenv("WARROOM_LEARNER_LOCK", str(lock))
    h1 = LL.acquire("online.train")
    h2 = LL.acquire("GpuLearner")                                        # the same process again
    assert h1.owned and not h2.owned and h2.inherited
    h2.release()
    assert lock.exists()
    h1.release()
    assert not lock.exists()


def test_e_no_lock_folder_is_a_no_op(tmp_path, monkeypatch):
    monkeypatch.setenv("WARROOM_LEARNER_LOCK", str(tmp_path / "no_such_dir" / "gpu_train.lock"))
    h = LL.acquire("host learner")
    assert h.skipped and not h.owned and not (tmp_path / "no_such_dir").exists()


ENTRY = {
    "bot.imitate train": "import types; from bot import imitate; imitate.train(types.SimpleNamespace(out='x', stream=True))",
    "bot.online train": "import types; from bot import online; online.train(types.SimpleNamespace(run='x'))",
    "bot.gpu_learner": "import types; from bot import gpu_learner as G; G.GpuLearner(types.SimpleNamespace(run='x', device='cpu', model='x'), {})",
    "bot.impala": ("from bot import impala as I; a = I.build_parser().parse_args(['--run', 'x', '--model', 'x', '--hosts', 'h', '--remote-run', 'x', "
                   "'--tree', 'x', '--device', 'cpu']); I.Learner(a)"),
}


def test_f_every_entry_point_refuses_a_second_learner(tmp_path):
    lock = tmp_path / "gpu_train.lock"
    a = hold(lock, "A", 0, 120)
    wait_held_by(lock, a.pid)
    try:
        for k, code in ENTRY.items():           # one at a time: each imports torch (~1.2 GB of commit), the PC's other jobs share it
            p = subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, %r); " % ROOT + code], env=env_for(lock), cwd=ROOT,
                               capture_output=True, text=True, timeout=300)
            assert p.returncode != 0 and "another learner holds" in p.stderr and f"pid {a.pid}" in p.stderr and k in p.stderr, (k, p.stderr[-600:])
        tl = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "train_local.py"), "rl", "--run", str(tmp_path / "rl"), "--max-minutes", "1",
                             "--dry-run", "--", "--model", "x", "--hosts", "h", "--remote-run", "x", "--tree", "x"],
                            env=dict(env_for(lock), WARROOM_BOT_DIR=str(tmp_path)), cwd=ROOT, capture_output=True, text=True, timeout=300)
        out = tl.stdout + tl.stderr
        assert tl.returncode != 0 and f"pid {a.pid}" in out and "REFUSED" in out, out[-800:]
    finally:
        a.kill()
        a.communicate()
