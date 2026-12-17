"""System 3 transport and broadcast on fake hosts (a local spool and a local `python -m bot.stream serve` per host, local bash for the
broadcast), docs/RL_PIPELINE.md. No ssh, no game, CPU only.

(a) order and no loss: files written while the stream runs arrive as seq 1..N, in journal order, byte-identical.
(b) resume: the server is killed 3 times mid-stream (also mid-frame); the client reconnects from delivered + 1: every seq once, in order.
(c) acks: acked files are deleted and the journal compacted; a new server on the same spool keeps the ids of the unacked files.
(d) checksum: a byte flipped in transit (first connection) is refused, the client reconnects and gets the right bytes.
(e) backpressure: while the learner side does not accept frames, the server sends at most `window` beyond what was delivered.
(f) a journaled file that disappears is reported as missing (counted), never silently skipped.
(g) broadcast: parallel push, md5-checked, atomic; a second push of the same bytes is skipped but runs `after`; pushes to different
    destinations of one host overlap in time, two to the same destination never do; v7_gate's push_tools of two tags no longer
    serialise (the 80 s wait).

    python tests/test_rl_stream.py      (or: python -m pytest tests/test_rl_stream.py)
"""
from __future__ import annotations

import pytest

import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from bot import broadcast as BC  # noqa: E402
from bot import stream as ST  # noqa: E402

PY = sys.executable
BASH = shutil.which("bash") or r"C:\Program Files\Git\bin\bash.exe"


def _server_argv(spool, extra=()):
    def argv_of(start):
        return [PY, "-m", "bot.stream", "serve", "--spool", spool, "--from", str(start), "--poll", "0.05", "--stat-s", "0.3", *extra]
    return argv_of


def _client(spool, sink, window=8, start=1, argv_of=None):
    av = argv_of or _server_argv(spool)
    c = ST.StreamClient("fake", cmd_of=lambda s: s, on_frame=sink, start=start, window=window, argv_of=av, log=lambda *a: None,
                        backoff=(0.2, 0.5))
    return c


def _write(spool, name, data):
    d = os.path.join(spool, "in")
    os.makedirs(d, exist_ok=True)
    tmp = os.path.join(d, "." + name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, os.path.join(d, name))


def _wait(cond, timeout=60.0, every=0.05):
    t_end = time.time() + timeout
    while time.time() < t_end:
        if cond():
            return True
        time.sleep(every)
    return False


def _env():
    os.environ["PYTHONPATH"] = ROOT + os.pathsep + os.environ.get("PYTHONPATH", "")


def _payloads(n, seed=0):
    import random
    r = random.Random(seed)
    return [(f"ep{i // 5}.{i % 5:05d}.seg", bytes(r.getrandbits(8) for _ in range(r.randint(1, 3000)))) for i in range(n)]


def test_a_order_no_loss():
    _env()
    spool = tempfile.mkdtemp(prefix="rlst_a_")
    got, lock = [], threading.Lock()

    def sink(h, seq, blob, info):
        with lock:
            got.append((seq, blob))
    c = _client(spool, sink)
    c.start()
    want = _payloads(40)
    for i, (n, b) in enumerate(want):
        _write(spool, n, b)
        if i % 7 == 0:
            time.sleep(0.05)
    assert _wait(lambda: len(got) >= 40), len(got)
    c.stop()
    j = ST.Journal(spool)
    names = [j.by_seq[s][0] for s in sorted(j.by_seq)]
    assert [s for s, _ in got] == list(range(1, 41))
    by_name = dict(want)
    assert [b for _, b in got] == [by_name[n] for n in names]
    assert c.stats["dups"] == 0 and c.stats["gaps"] == 0 and c.stats["bad_sum"] == 0
    shutil.rmtree(spool, ignore_errors=True)


def test_b_resume_after_kills():
    _env()
    spool = tempfile.mkdtemp(prefix="rlst_b_")
    want = _payloads(60, seed=1)
    for n, b in want:
        _write(spool, n, b)
    got = []

    def sink(h, seq, blob, info):
        got.append(seq)
        time.sleep(0.01)                     # slow enough that the kills land mid-stream
    c = _client(spool, sink, window=4)
    c.start()
    for k in range(3):
        assert _wait(lambda: len(got) >= 12 * (k + 1)), len(got)
        p = c.proc
        if p is not None:
            p.kill()                             # the "network" dies; may cut a frame
    assert _wait(lambda: len(got) >= 60, timeout=90), len(got)
    time.sleep(0.5)
    c.stop()
    assert got == list(range(1, 61)), got[:20]
    assert c.stats["connects"] >= 4
    shutil.rmtree(spool, ignore_errors=True)


def test_c_acks_and_journal_ids_survive():
    _env()
    spool = tempfile.mkdtemp(prefix="rlst_c_")
    want = _payloads(30, seed=2)
    for n, b in want:
        _write(spool, n, b)
    got = {}
    c = _client(spool, lambda h, s, b, i: got.__setitem__(s, b), window=64)
    c.start()
    assert _wait(lambda: len(got) >= 30)
    ids = {s: ST.Journal(spool).by_seq[s][0] for s in got}
    c.ack(20)
    assert _wait(lambda: len(os.listdir(os.path.join(spool, "in"))) == 10), os.listdir(os.path.join(spool, "in"))
    c.stop()
    j = ST.Journal(spool)
    assert j.acked == 20 and sorted(j.by_seq) == list(range(21, 31))
    got2 = {}
    c2 = _client(spool, lambda h, s, b, i: got2.__setitem__(s, b), start=21, window=64)
    c2.start()
    assert _wait(lambda: len(got2) >= 10)
    c2.stop()
    assert sorted(got2) == list(range(21, 31))
    assert all(got2[s] == got[s] and ST.Journal(spool).by_seq[s][0] == ids[s] for s in got2)
    shutil.rmtree(spool, ignore_errors=True)


FLIP = r"""
import os, subprocess, sys
mark = sys.argv[1]
p = subprocess.Popen(sys.argv[2:], stdin=sys.stdin, stdout=subprocess.PIPE)
first = not os.path.exists(mark)
open(mark, "a").close()
out = sys.stdout.buffer
done = False
while True:
    line = p.stdout.readline()
    if not line:
        break
    out.write(line); out.flush()
    if line.startswith(b'{"seq"'):
        import json
        n = json.loads(line)["size"]
        data = p.stdout.read(n)
        if first and not done:
            data = bytes([data[0] ^ 0xFF]) + data[1:]
            done = True
        out.write(data); out.flush()
p.kill()
"""


def test_d_checksum_refused_and_resent():
    _env()
    spool = tempfile.mkdtemp(prefix="rlst_d_")
    want = _payloads(8, seed=3)
    for n, b in want:
        _write(spool, n, b)
    flip = os.path.join(spool, "flip.py")
    with open(flip, "w") as f:
        f.write(FLIP)
    mark = os.path.join(spool, "flipped")
    inner = _server_argv(spool)
    got = {}
    c = _client(spool, lambda h, s, b, i: got.__setitem__(s, b), argv_of=lambda start: [PY, flip, mark] + inner(start))
    c.start()
    assert _wait(lambda: len(got) >= 8)
    c.stop()
    j = ST.Journal(spool)
    assert c.stats["bad_sum"] == 1 and c.stats["connects"] >= 2
    assert all(hashlib.sha256(got[s]).hexdigest() == j.by_seq[s][2] for s in got)
    shutil.rmtree(spool, ignore_errors=True)


def test_e_backpressure():
    _env()
    spool = tempfile.mkdtemp(prefix="rlst_e_")
    for n, b in _payloads(50, seed=4):
        _write(spool, n, b)
    gate = threading.Event()
    got = []

    def sink(h, seq, blob, info):
        if seq > 10:
            gate.wait(30)                      # the learner's queue is full
        got.append(seq)
    c = _client(spool, sink, window=6)
    c.start()
    assert _wait(lambda: len(got) >= 10)
    time.sleep(1.5)                            # several stat periods: the server has had every chance to send more
    st = c.stats["stat"]
    assert st is not None and st["sent"] <= 10 + 1 + 6, st      # delivered 10, one frame held in on_frame, at most window more
    assert st["unsent"] >= 50 - (10 + 1 + 6), st
    gate.set()
    assert _wait(lambda: len(got) >= 50)
    c.stop()
    assert got == list(range(1, 51))
    shutil.rmtree(spool, ignore_errors=True)


def test_f_missing_is_reported():
    _env()
    spool = tempfile.mkdtemp(prefix="rlst_f_")
    want = _payloads(6, seed=5)
    for n, b in want:
        _write(spool, n, b)
    ST.Journal(spool).scan()                       # journaled now (as a server would)
    j = ST.Journal(spool)
    os.remove(os.path.join(spool, "in", j.by_seq[3][0]))
    got = []
    c = _client(spool, lambda h, s, b, i: got.append(s))
    c.start()
    assert _wait(lambda: len(got) >= 5)
    c.stop()
    assert got == [1, 2, 4, 5, 6] and c.stats["missing"] == 1 and c.delivered == 6
    shutil.rmtree(spool, ignore_errors=True)


def _bash_argv(root):
    """A fake 'host': its paths live under root (a local dir), commands run in Git Bash."""
    def argv_of(host, cmd):
        return [BASH, "-c", cmd]
    return argv_of


def test_g_broadcast():
    root = tempfile.mkdtemp(prefix="rlbc_").replace("\\", "/")
    src = os.path.join(root, "w.pt")
    with open(src, "wb") as f:
        f.write(os.urandom(200_000))
    hosts = ["h1", "h2", "h3"]
    dest = lambda h: f"{root}/{h}/weights/x.pt"
    res = {}
    for h in hosts:                                           # one destination per fake host (the real hosts share one path)
        res.update(BC.push([h], src, dest(h), after=f"echo v1 > {root}/{h}/LATEST", argv_of=_bash_argv(root)))
    assert all(r["ok"] and not r["skipped"] for r in res.values()), res
    for h in hosts:
        assert BC.md5_file(dest(h)) == BC.md5_file(src) and open(f"{root}/{h}/LATEST").read().strip() == "v1"
        assert not [n for n in os.listdir(f"{root}/{h}/weights") if ".part." in n]
    r2 = BC.push(["h1"], src, dest("h1"), after=f"echo v2 > {root}/h1/LATEST", argv_of=_bash_argv(root))
    assert r2["h1"]["ok"] and r2["h1"]["skipped"] and open(f"{root}/h1/LATEST").read().strip() == "v2"
    with open(src, "ab") as f:
        f.write(b"more")
    r3 = BC.push(["h1"], src, dest("h1"), argv_of=_bash_argv(root))
    assert r3["h1"]["ok"] and not r3["h1"]["skipped"] and BC.md5_file(dest("h1")) == BC.md5_file(src)
    # locks: a slow fake host; two destinations overlap, one destination serialises (the intervals in which each lock is HELD)
    held: list = []

    class Rec:
        def __init__(self, key, lk):
            self.key, self.lk = key, lk

        def __enter__(self):
            self.lk.acquire()
            self.t0 = time.time()

        def __exit__(self, *e):
            held.append((self.key[1], self.t0, time.time()))
            self.lk.release()
    real = BC.key_lock
    BC.key_lock = lambda key: Rec(key, real(key))

    def slow(host, cmd):
        return [BASH, "-c", "sleep 0.6; " + cmd]
    try:
        def go(d):
            BC.push(["slowhost"], src, d, argv_of=slow)
        th = [threading.Thread(target=go, args=(f"{root}/s/{x}.pt",)) for x in ("a", "b")]
        for t in th:
            t.start()
        for t in th:
            t.join()
        (ka, a0, a1), (kb, b0, b1) = held
        assert ka != kb and min(a1, b1) > max(a0, b0), held          # different destinations: held at the same time
        held.clear()
        os.remove(f"{root}/s/a.pt")
        th = [threading.Thread(target=go, args=(f"{root}/s/a.pt",)) for _ in range(2)]
        for t in th:
            t.start()
        for t in th:
            t.join()
        (k1, c0, c1), (k2, d0, d1) = sorted(held, key=lambda x: x[1])
        assert k1 == k2 and c1 <= d0, held                            # one destination: never held at the same time
    finally:
        BC.key_lock = real
    shutil.rmtree(root, ignore_errors=True)


@pytest.mark.skip(reason="v7-rl-pseudo merge: bot/v7_gate.py is the 5 Nov gate line's (keylock + content-addressed pushes: one model md5 is pushed once per host and copied host-side), which replaced system 3's per-destination _dest_lock; this fake models the old push path")
def test_h_v7_gate_pushes_do_not_serialise():
    """Two tags' push_tools on the same host at once: with the old global PUSH_LOCK the second waited the whole first push."""
    from bot import v7_gate as V
    calls = []

    spans = []

    class FakeSub:
        DEVNULL = subprocess.DEVNULL

        @staticmethod
        def run(argv, **kw):
            calls.append(argv)
            t0 = time.time()
            time.sleep(0.5)                       # an scp
            spans.append((" ".join(argv), t0, time.time()))
            return subprocess.CompletedProcess(argv, 0, "", "")
    tools = {}

    def fake_ssh(h, cmd, check=True, timeout=600):
        time.sleep(0.05)
        if "md5sum" in cmd and "/tools" in cmd:
            return "\n".join(f"{m}  {n}" for n, m in tools.items()) if calls else ""
        if "md5sum" in cmd and "/models/" in cmd:
            tag = cmd.split("/models/")[1].split(".pt")[0]     # (the tools scp's LF dir also names the tag: match the model path)
            return f"{model_md5}  x" if any(f"/models/{tag}.pt" in " ".join(c) for c in calls) else ""
        return ""
    src = os.path.join(ROOT, "tools", "gate")
    model = os.path.join(tempfile.mkdtemp(prefix="rlv7_"), "m.pt")
    with open(model, "wb") as f:
        f.write(os.urandom(1000))
    model_md5 = V.md5_local(model)
    for f in V.gate_tools(src):
        tools[f] = V.lf_md5(os.path.join(src, f))
    old_ssh, old_sub = V.ssh, V.subprocess
    V.ssh, V.subprocess = fake_ssh, FakeSub
    errs = []

    def job(tag):
        try:
            V.push_tools(["hx"], model, tag, src, {})
        except Exception as e:                      # a thread's error must fail the test, not just print
            errs.append(repr(e))
    try:
        th = [threading.Thread(target=job, args=(tag,)) for tag in ("tagC", "tagD")]
        for t in th:
            t.start()
        for t in th:
            t.join(60)
    finally:
        V.ssh, V.subprocess = old_ssh, old_sub
    assert not errs, errs
    tool_scps = [s for s in spans if "/tools/" in s[0]]
    model_scps = [s for s in spans if "/models/" in s[0]]
    # the shared tools dir is written once (the second job finds them there), the two tags' models are copied at the same time:
    # under the old global PUSH_LOCK the second job's model copy started only after the whole first push had ended
    assert len(tool_scps) == 1, tool_scps
    (_, a0, a1), (_, b0, b1) = model_scps
    assert min(a1, b1) > max(a0, b0), model_scps


if __name__ == "__main__":
    for k, fn in sorted(globals().items()):
        if k.startswith("test_") and callable(fn):
            t0 = time.time()
            fn()
            print("PASS", k, f"{time.time() - t0:.1f}s")


def test_i_paced_broadcast():
    """(5 Nov) set_rate: the pushes of every thread share one upload cap; the bytes that arrive are the same (md5) and the time is at
    least bytes / cap; 0 = no cap again."""
    root = tempfile.mkdtemp(prefix="rlbcp_").replace("\\", "/")
    src = os.path.join(root, "w.pt")
    with open(src, "wb") as f:
        f.write(os.urandom(3 * 2 ** 20))                     # 3 MB to each of 2 fake hosts: 6 MB at 4 MB/s >= 1.5 s
    dest = lambda h: f"{root}/{h}/weights/x.pt"
    try:
        BC.set_rate(4.0)
        t0 = time.time()
        res = {}
        th = [threading.Thread(target=lambda h=h: res.update(BC.push([h], src, dest(h), after=f"echo ok > {root}/{h}/LATEST",
                                                                     argv_of=_bash_argv(root)))) for h in ("p1", "p2")]
        for t in th:
            t.start()
        for t in th:
            t.join()
        dt = time.time() - t0
        assert all(r["ok"] and not r["skipped"] for r in res.values()), res
        for h in ("p1", "p2"):
            assert BC.md5_file(dest(h)) == BC.md5_file(src) and open(f"{root}/{h}/LATEST").read().strip() == "ok"
        assert dt >= 1.4, f"6 MB at a 4 MB/s cap took {dt:.2f} s"
    finally:
        BC.set_rate(0.0)
    t0 = time.time()
    r = BC.push(["p3"], src, dest("p3"), argv_of=_bash_argv(root))
    assert r["p3"]["ok"] and BC.md5_file(dest("p3")) == BC.md5_file(src)
    shutil.rmtree(root, ignore_errors=True)


def test_j_the_server_counts_unsent_segments_by_version():
    """(6 Nov) the learner caps each host's games on its FRESH backlog: the server reports its unsent segments by policy version
    (unsent_v, [[v, n], ...], -1 = no header), read from each file's header line when it is journaled, kept in the journal (a 5th
    field), and for a journal of the older 4-field format read again from the files; the compacted journal keeps the version."""
    from bot import segment as S
    tmp = tempfile.mkdtemp(prefix="rl_stream_v_")
    try:
        spool = os.path.join(tmp, "spool")
        w = S.SpoolWriter(spool)
        for k, v in enumerate([5, 5, 7, 9]):
            w({"ep": "e", "k": k}, S.encode({"ep": "e", "k": k, "v": v}, {"n": 0}))
        with open(os.path.join(spool, "in", "junk.seg"), "wb") as f:
            f.write(b"\x00\x01 no header line")
        j = ST.Journal(spool)
        assert j.scan() == 5 and j.unsent_v(1) == [[-1, 1], [5, 2], [7, 1], [9, 1]]
        jpath = os.path.join(spool, "journal")
        assert all(len(ln.split()) == 5 for ln in open(jpath))
        assert ST.Journal(spool).unsent_v(1) == [[-1, 1], [5, 2], [7, 1], [9, 1]]          # reloaded from the 5-field journal
        old = "".join(" ".join(ln.split()[:4]) + "\n" for ln in open(jpath))
        with open(jpath, "w") as f:                                                        # a journal written by the older server
            f.write(old)
        j2 = ST.Journal(spool)
        assert j2.unsent_v(1) == [[-1, 1], [5, 2], [7, 1], [9, 1]]                         # versions read from the files' headers
        first_two = sorted(j2.by_seq)[:2]
        j2.ack(first_two[-1])
        assert all(len(ln.split()) == 5 for ln in open(jpath)) and sum(n for _, n in ST.Journal(spool).unsent_v(1)) == 3
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
