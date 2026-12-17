"""tools/host_capacity.py: capacity = cores not used by us or by normal-priority others; idle-class load is free.  Fake process tables."""
import inspect
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import host_capacity as H  # noqa: E402
from bot import dispatch as D  # noqa: E402

ME, OTHER = 1000, 2000
NPROC, CLK, DT = 128, 100, 2.0


def table(rows):
    """rows: [(uid, policy, nice, cores, n_threads)] -> (snapshot at t0, snapshot at t0+DT) with the CPU each group used spread over its threads"""
    s1, s2, pid = {}, {}, 1
    for uid, pol, nice, cores, n in rows:
        for i in range(n):
            s1[(pid, pid + i)] = (uid, pol, nice, 1000)
            s2[(pid, pid + i)] = (uid, pol, nice, 1000 + int(cores / n * CLK * DT))
        pid += 1
    return s1, s2


def test_idle_class_others_are_free():
    """others at 90% of the cores in SCHED_IDLE (or nice 19): free capacity is nproc - ours (- reserve), not 'full'"""
    s1, s2 = table([(ME, 0, 19, 20, 40), (OTHER, H.SCHED_IDLE, 0, 0.9 * NPROC, 128), (OTHER + 1, 0, 19, 3, 6), (OTHER + 2, 0, 0, 3, 6)])
    r = H.summarize(s1, s2, DT, NPROC, ME, CLK, reserve=1.0)
    assert abs(r["ours"] - 20) < 0.5 and abs(r["other_idle"] - (0.9 * NPROC + 3)) < 0.5 and abs(r["other_normal"] - 3) < 0.5
    assert abs(r["free_for_us"] - (NPROC - 20 - 3 - 1)) < 1.0, r


def test_normal_priority_others_are_not_free():
    s1, s2 = table([(ME, 0, 19, 20, 40), (OTHER, 0, 0, 90, 128)])
    r = H.summarize(s1, s2, DT, NPROC, ME, CLK, reserve=1.0)
    assert r["other_normal"] > 89 and r["other_idle"] == 0 and r["free_for_us"] < NPROC - 20 - 89 + 0.5


def test_classification_is_per_thread():
    """a process with SCHED_IDLE on its main thread and nice-0 workers (vtorra a.out on hosta) is normal load: its workers count"""
    s1, s2 = table([(ME, 0, 19, 10, 20), (OTHER, 0, 0, 100, 128), (OTHER, H.SCHED_IDLE, 0, 1, 1)])
    r = H.summarize(s1, s2, DT, NPROC, ME, CLK)
    assert r["other_normal"] > 99 and r["other_idle"] < 2


def test_never_negative_and_ours_not_idle():
    s1, s2 = table([(ME, H.SCHED_IDLE, 19, 60, 60), (OTHER, 0, 0, 100, 100)])
    r = H.summarize(s1, s2, DT, NPROC, ME, CLK)
    assert r["free_for_us"] == 0.0 and r["ours"] > 59 and r["other_idle"] == 0


def test_admission_does_not_read_loadavg():
    """The dispatcher's capacity code must not look at the load average (a host full of idle-class threads reads 'full')."""
    for fn in (D.SSHRunner.capacity, D.LocalRunner.capacity, D.Dispatcher._controller, H.measure, H.summarize, H.snapshot):
        assert "loadavg" not in inspect.getsource(fn)
    assert "loadavg" not in open(os.path.join(ROOT, "tools", "host_capacity.py")).read()


def test_real_proc_here_if_linux():
    if not os.path.isdir("/proc/self/task"):
        return
    s = H.snapshot()
    assert any(k[0] == os.getpid() for k in s)


def test_probe_command_is_short_and_runs():
    """7 Nov: the plain script (4.5 KB) went over the ssh command limit and every capacity probe failed for hours."""
    from bot.dispatch import capacity_command, b64script
    src = open(os.path.join(ROOT, "tools", "host_capacity.py"), "rb").read()
    cmd = capacity_command(src)
    assert len(b64script(cmd)) < 5000 and "loadavg" not in cmd
    import base64, zlib
    z = cmd.split()[1]
    assert zlib.decompress(base64.b64decode(z)) == src          # what the host decompresses is the script
