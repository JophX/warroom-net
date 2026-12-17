"""System 3's learner side on fake actors and fake hosts (docs/RL_PIPELINE.md), CPU only: no ssh, no game.

(a) stick_lstm: the actor's recurrence (a books_kept model keeps its LSTM step only on decisions it committed) step for step against
    nn.LSTM run one decision at a time with that rollback; all steps kept = nn.LSTM over the whole sequence.
(b) seg_forward with every step kept is gpu_learner.forward (lp and cores) on the same decisions and start states.
(c) Segmenter: a game cut into segments of T: every decision learned exactly once and in order, the bootstrap decision is the next
    segment's first, the stick flags are the actor's, the start state is the actor's own object, the terminal reward is on the last
    decision, done / cut and f_prev are right; a per-decision reward (shaping) is refused.
(d) Ledger (watermark + ids above it, out of order) and SegQueue (bounds, timed put = backpressure, take what is there, unget order).
(e) End to end: two fake hosts (local spools, local `bot.stream serve`, local bash for the broadcast), fake actors writing segments
    while the learner (lr 0) runs: every segment learned exactly once, also across a stop and a resume from last.pt (no duplicate, none
    lost); the replay check (learner lp v the actor's) is exact to float32 rounding, while nn.LSTM over every decision (the old
    learner's recurrence) is not on books_kept segments; a host's stale segments (lag > --max-lag) are dropped, consumed and acked
    (deleted on the host); LATEST.json and the weights are on every fake host; the weights are bit-identical after the run.
(g) --min-batch: segments that trickle in (three fake hosts, one segment every 0.8 s each) give steps of 1-2 segments without it, and
    with it every step but the run's tail holds the minimum of usable segments (a deferred second segment of an episode does not count),
    still every segment learned exactly once.
(h) UPGO in the learner (--upgo, AlphaStar's win-loss stream only): with no reward and a zero critic its advantage is 0, so the policy's
    gradient is the one without UPGO; with the games' rewards its term is finite, it changes the gradient, and on the zero critic its
    sum is -sum_t G^U_t lp_t with G^U from online.upgo's recursion on each segment (the bootstrap V = 0).

    python tests/test_impala.py      (or: python -m pytest tests/test_impala.py)
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import threading
import time

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "tests")):
    if p not in sys.path:
        sys.path.insert(0, p)
import test_staleness as TS  # noqa: E402  (the synthetic decisions and weights of the staleness tests)
from bot import gpu_learner as G  # noqa: E402
from bot import impala as IM  # noqa: E402
from bot import segment as S  # noqa: E402

PY = sys.executable
BASH = shutil.which("bash") or r"C:\Program Files\Git\bin\bash.exe"
torch.set_num_threads(2)


def _net(seed=1):
    w = TS._weights(seed)
    net, value = G._net(w, "cpu")
    return w, net, value


# ---------------------------------------------------------------- the actor's computations, one decision at a time
def actor_step(net, dec, s_in):
    """What Policy._act computes for one decision: encode, net.remember (nn.LSTM, one step, from the Policy's state), the heads' draws."""
    b = G._collate([dec["enc"]], "cpu")
    with torch.no_grad():
        c, ents, m, xy = net.encode(b)
        y, s_out = net.lstm(c.float().reshape(1, 1, -1), s_in)
        core = c + y.reshape(1, -1).to(c.dtype)
        lp = G._score(net, [dec], core, ents, m, xy, b["valid"], "cpu")
    return float(lp[0]), s_out


class FakeRec:
    """In place of the stub-net Recorder: the decision's tape comes from a list."""

    def __init__(self, decs):
        self.it, self.c, self.cur = iter(decs), None, None

    def replay_one(self, obs, trace):
        self.cur, self.c = next(self.it), 1


class FakePol:
    books_kept = True

    def __init__(self):
        self.state = self._state0 = None


def fake_game(net, ep, n_dec, T, emit, v, md5, seed, p_stick=0.7, end=("won", 1.0), host="h"):
    """A books_kept actor: each decision steps the memory from its input state; a step it did not commit (p 1 - p_stick) is rolled back.
    Returns (segments as (header, body) via emit, the actor's lps, sticks, frames)."""
    rng = np.random.default_rng(seed)
    decs = [TS._dec(rng, int(rng.integers(3, 9))) for _ in range(n_dec)]
    seg = S.Segmenter(T, emit, "unused.pt", {}, meta={"ep": ep, "g": seed, "host": host, "level": "easy", "v": v, "md5": md5,
                                                       "cfg_md5": S.cfg_md5(TS.CFG)})
    seg.rec, seg.books, seg.memory = FakeRec(decs), True, True
    pol = FakePol()
    s_in, f, lps, sticks, frames = None, 0, [], [], []
    for d in decs:
        pol._state0 = s_in
        lp, s_out = actor_step(net, d, s_in)
        keep = bool(rng.random() < p_stick)
        pol.state = s_out if keep else s_in
        f += int(rng.integers(30, 600))
        seg.row(None, {"trace": None, "lp": lp, "f": f, "reward": 0.0}, pol, None)
        assert seg.broken is None, seg.broken
        lps.append(lp)
        sticks.append(keep)
        frames.append(f)
        s_in = pol.state
    if end[0] == "cut":
        seg.end(0.0, cut=True, result={"won": None})
    else:
        seg.end(end[1], cut=False, result={"won": end[0] == "won"})
    return seg, decs, lps, sticks, frames


# ---------------------------------------------------------------- (a)
def test_a_stick_lstm_is_the_actors_recurrence():
    _, net, _ = _net()
    g = torch.Generator().manual_seed(3)
    B, L, d = 4, 9, TS.CFG["d"]
    x = torch.randn(B, L, d, generator=g)
    stick = torch.rand(B, L, generator=g) < 0.6
    h0, c0 = torch.randn(B, d, generator=g) * 0.1, torch.randn(B, d, generator=g) * 0.1
    with torch.no_grad():
        y, hin, cin = IM.stick_lstm(net, x, stick, h0, c0)
        for b in range(B):
            st = (h0[b].reshape(1, 1, d), c0[b].reshape(1, 1, d))
            for t in range(L):
                assert torch.allclose(hin[b, t], st[0].reshape(d), atol=1e-6) and torch.allclose(cin[b, t], st[1].reshape(d), atol=1e-6)
                yy, s_out = net.lstm(x[b, t].reshape(1, 1, d), st)
                assert torch.allclose(y[b, t], yy.reshape(d), atol=1e-6), (b, t, float((y[b, t] - yy.reshape(d)).abs().max()))
                st = s_out if bool(stick[b, t]) else st
        y1, _, _ = IM.stick_lstm(net, x, torch.ones(B, L, dtype=torch.bool), h0, c0)
        y2, _ = net.lstm(x, (h0[None], c0[None]))
        assert torch.allclose(y1, y2, atol=1e-6), float((y1 - y2).abs().max())


def test_a2_fast_stick_lstm_matches_the_loop():
    """stick_lstm on cuDNN runs (host flags) v stick_lstm_loop: outputs at every real step, the state before each segment's last step, and the
    gradients to x / h0 / c0 / the LSTM weights, on random flags (incl. none kept, all kept, ragged lengths) and on cuda if present."""
    _, net, _ = _net()
    devs = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dv in devs:
        n2 = _net()[1].to(dv)
        g = torch.Generator().manual_seed(5)
        d = TS.CFG["d"]
        for lens, pk in (([9, 5, 9, 2, 7], 0.6), ([8, 8, 8], 1.0), ([6, 6, 3], 0.0), ([64, 40, 64, 17], 0.93), ([1, 2], 0.5)):
            B, L = len(lens), max(lens)
            stk = (torch.rand(B, L, generator=g) < pk).numpy()
            x0 = torch.randn(B, L, d, generator=g)
            h00, c00 = torch.randn(B, d, generator=g) * 0.1, torch.randn(B, d, generator=g) * 0.1
            valid = torch.zeros(B, L, dtype=torch.bool)
            for b, n in enumerate(lens):
                valid[b, :n] = True
            res = []
            for fast in (False, True):
                x, h0, c0 = (t.clone().to(dv).requires_grad_() for t in (x0, h00, c00))
                n2.zero_grad()
                st = torch.from_numpy(stk).to(dv)
                if fast:
                    y, hin, cin = IM.stick_lstm(n2, x, st, h0, c0, host=(stk, lens))
                else:
                    y, hin, cin = IM.stick_lstm_loop(n2, x, st, h0, c0)
                w = torch.randn(B, L, d, generator=torch.Generator().manual_seed(9)).to(dv) * valid.to(dv)[..., None]
                (y * w).sum().backward()
                last = torch.tensor([n - 1 for n in lens])
                ar = torch.arange(B)
                res.append((y.detach().cpu() * valid[..., None], hin[ar, last].detach().cpu(), cin[ar, last].detach().cpu(), x.grad.cpu() * valid[..., None],
                            h0.grad.cpu(), c0.grad.cpu(), n2.lstm.weight_hh_l0.grad.cpu(), n2.lstm.weight_ih_l0.grad.cpu()))
            for i, (a, b) in enumerate(zip(*res)):
                assert torch.allclose(a, b, atol=2e-5, rtol=1e-4), (dv, lens, pk, i, float((a - b).abs().max()))


# ---------------------------------------------------------------- (b)
class _Seg:
    def __init__(self, decs, stick, state0, n, boot=False):
        self.body = {"decs": decs, "stick": stick, "state0": state0, "n": n, "reward": np.zeros(n, np.float32), "played": np.zeros(len(decs), np.float32),
                     "f": np.arange(len(decs)) * 60 + 60, "f_prev": None}
        self.n, self.boot, self.done, self.cut = n, boot, not boot, False
        self.h = {"ep": "e", "k": 0}


def _args(**kw):
    a = IM.build_parser().parse_args(["--run", "x", "--model", "x", "--hosts", "h", "--remote-run", "x", "--tree", "x", "--device", "cpu"])
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def test_b_all_kept_is_gpu_learner_forward():
    _, net, value = _net()
    rng = np.random.default_rng(5)
    chunks = [[TS._dec(rng, int(rng.integers(3, 10))) for _ in range(n)] for n in (7, 3, 5)]
    states = [None, (torch.randn(TS.CFG["d"]) * 0.1, torch.randn(TS.CFG["d"]) * 0.1), None]
    with torch.no_grad():
        lp_ref, _, c_ref, _ = G.forward(net, value, chunks, states, "cpu")
        segs = [_Seg(ch, np.ones(len(ch), np.uint8), None if s is None else (s[0].numpy(), s[1].numpy()), len(ch)) for ch, s in zip(chunks, states)]
        mb = IM.build_mb(segs, "cpu", TS.CFG["d"], _args())
        lp, c, _, _ = IM.seg_forward(net, mb, "cpu", mb.h0, mb.c0)
    assert torch.allclose(lp, lp_ref, atol=2e-5), float((lp - lp_ref).abs().max())
    assert torch.allclose(c, c_ref, atol=2e-5), float((c - c_ref).abs().max())


# ---------------------------------------------------------------- (c)
def test_c_segmenter_cuts_a_game_right():
    _, net, _ = _net()
    for n_dec, T, end in ((23, 5, ("won", 1.0)), (10, 5, ("lost", -1.0)), (11, 5, ("cut", 0.0)), (1, 4, ("won", 1.0)), (6, 1, ("lost", -1.0))):
        out = []
        seg, decs, lps, sticks, frames = fake_game(net, "e1", n_dec, T, lambda h, b: out.append(S.decode(b)), 0, "m", seed=n_dec * 7 + T,
                                                   end=end)
        learned = []
        for k, (h, body) in enumerate(out):
            assert h["k"] == k and h["ep"] == "e1" and h["first"] == (k == 0)
            n = body["n"]
            assert len(body["decs"]) == n + (1 if body["boot"] else 0) and len(body["reward"]) == n and n >= 1
            last = k == len(out) - 1
            assert body["boot"] == (not last), "only the last segment has no bootstrap"
            assert h["done"] == (last and end[0] != "cut") and h["cut"] == (last and end[0] == "cut")
            base = sum(o[1]["n"] for o in out[:k])
            for t in range(len(body["decs"])):
                assert body["decs"][t] is not None
                np.testing.assert_allclose(body["played"][t], lps[base + t], rtol=0, atol=0)
                assert body["f"][t] == frames[base + t]
            for t in range(len(body["decs"]) - 1):       # the stick of every decision but the segment's last is the actor's choice
                assert bool(body["stick"][t]) == sticks[base + t], (k, t)
            if k > 0:
                assert body["f_prev"] == frames[base - 1]
            r = np.asarray(body["reward"])
            assert (r[:-1] == 0).all() and r[-1] == (end[1] if last else 0.0)
            learned += list(range(base, base + n))
        assert learned == list(range(n_dec)), "every decision learned once, in order"
        assert sum(o[1]["n"] for o in out) == n_dec and len(out) == -(-n_dec // T)
    # a per-decision reward before the end (shaping) is refused: rewards must be final when a segment leaves
    seg = S.Segmenter(4, lambda h, b: None, "unused.pt", {}, meta={"ep": "e2", "v": 0, "md5": "m", "cfg_md5": "c"})
    seg.rec, seg.books, seg.memory = FakeRec([TS._dec(np.random.default_rng(0), 4)]), True, True
    seg.row(None, {"trace": None, "lp": 0.0, "f": 60, "reward": 0.5}, FakePol(), None)
    assert seg.broken and "reward before the game's end" in seg.broken


# ---------------------------------------------------------------- (d)
def test_d_ledger_and_queue():
    L = IM.Ledger()
    for s in (3, 1, 5, 2):
        L.mark("a", s)
    assert L.state()["a"] == {"w": 3, "extra": [5]} and L.consumed("a", 2) and L.consumed("a", 5) and not L.consumed("a", 4)
    L.mark("a", 4)
    assert L.state()["a"] == {"w": 5, "extra": []}
    L2 = IM.Ledger(L.state())
    assert L2.consumed("a", 5) and not L2.consumed("a", 6) and not L2.consumed("b", 1)
    q = IM.SegQueue(max_n=3, max_bytes=100)
    mk = lambda i, n: IM.Raw("h", i, b"x" * n, 0.0)
    assert q.put(mk(1, 40), 0.1) and q.put(mk(2, 40), 0.1)
    t0 = time.time()
    assert not q.put(mk(3, 40), 0.3), "over the byte bound: put waits, then refuses"
    assert time.time() - t0 >= 0.25 and q.full_waits == 1
    got = []
    th = threading.Thread(target=lambda: got.append(q.put(mk(3, 40), 5.0)))
    th.start()
    time.sleep(0.2)
    xs = q.take(1, 0.1)                              # room: the waiting put goes through
    th.join(5)
    assert [x.seq for x in xs] == [1] and got == [True] and q.depth() == (2, 80)
    xs = q.take(10, 0.1)
    assert [x.seq for x in xs] == [2, 3], "take returns what is there, in order"
    assert q.take(4, 0.2) == []
    q.unget(xs)
    assert [x.seq for x in q.take(10, 0.1)] == [2, 3], "unget keeps the order"


# ---------------------------------------------------------------- (f)
def test_f_move_bias_on_the_tape():
    """The play config's --move-bias: SegRecorder records the type draw with its offset, _score adds it back to the net's type logits,
    so the learner's log-probability is the biased distribution's the Policy drew from; any other change to the logits still raises."""
    from bot.imitate import OT
    from bot import online as O
    T0 = G.tag("type", -1)
    nT = len(O.S.ORDERS)
    rec = S.SegRecorder.__new__(S.SegRecorder)
    rec.move_bias, rec.temp, rec.trace, rec.cur = 1.39, 0.8, [], {"samples": []}
    lg = torch.full((nT,), T0)
    lg[OT["move"]] -= 1.39                            # what imitate.move_biased does to the stub's tagged logits
    lg[5] = -1e4                                      # a masked type
    rec.replay = iter([2])
    assert rec._sample(lg) == 2
    smp = rec.cur["samples"][-1]
    assert smp[0] == "type" and smp[6] == {OT["move"]: -1.39} and smp[2] is not None and not smp[2][5]
    bad = torch.full((nT,), T0)
    bad[OT["move"] + 1] -= 1.39                       # not the move entry: not the bias, never guessed
    rec.replay = iter([2])
    try:
        rec._sample(bad)
        raise AssertionError("a changed logit that is not the move bias must raise")
    except RuntimeError:
        pass
    # _score with the offset = log_softmax((type logits - 1.39 at move, masked) / T) at the draw
    _, net, _ = _net()
    d = TS._dec(np.random.default_rng(11), 6)
    a_typ = int(d["samples"][0][3])
    mask = np.ones(nT, bool)
    mask[5] = a_typ == 5
    d["samples"][0] = ("type", -1, None if mask.all() else mask, a_typ, 0.8, nT, {OT["move"]: -1.39})
    b = G._collate([d["enc"]], "cpu")
    with torch.no_grad():
        c, ents, m, xy = net.encode(b)
        draws = []
        G._score(net, [d], c, ents, m, xy, b["valid"], "cpu", draws=draws)
        tl = net.type_head(c)[0].float()
        tl[OT["move"]] -= 1.39
        want = torch.log_softmax(tl.masked_fill(~torch.as_tensor(mask), -1e4) / 0.8, -1)[a_typ]
    got = [v for di, si, v in draws if si == 0][0]
    assert abs(got - float(want)) < 1e-6, (got, float(want))


# ---------------------------------------------------------------- (e)
def _learner_args(tmp, hosts, model, **kw):
    a = IM.build_parser().parse_args(["--run", os.path.join(tmp, "pc"), "--model", model, "--hosts", ",".join(hosts),
                                      "--remote-run", tmp.replace("\\", "/") + "/{host}", "--tree", ROOT.replace("\\", "/"), "--device", "cpu",
                                      "--batch", "4", "--mb", "2", "--publish-s", "1.5", "--ckpt-s", "2", "--stat-s", "1", "--wait-s", "0.2",
                                      "--max-minutes", "3", "--max-lag", "50", "--window", "4", "--diag-batches", "1000", "--kl", "0.1"])
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def _run_learner(a, expect, timeout=150):
    os.environ["PYTHONPATH"] = ROOT + os.pathsep + os.environ.get("PYTHONPATH", "")
    sp = lambda h: (lambda start: [PY, "-m", "bot.stream", "serve", "--spool", f"{a.remote_run.format(host=h)}/spool_{h}", "--from", str(start),
                                   "--poll", "0.05", "--stat-s", "0.3"])
    L = IM.Learner(a, stream_argv_of=sp, bc_argv_of=lambda h, cmd: [BASH, "-c", cmd], log=lambda *x: None)
    learned = []
    orig = L.ledger.mark

    def mark(host, seq):                             # every consumed id, to check exactly-once across runs
        learned.append((host, seq))
        orig(host, seq)
    L.ledger.mark = mark
    out = {}
    th = threading.Thread(target=lambda: out.update(L.run()))
    th.start()
    t_end = time.time() + timeout
    while time.time() < t_end and th.is_alive():
        if expect(L):
            open(os.path.join(a.run, "STOP"), "w").close()
            break
        time.sleep(0.2)
    th.join(120)
    assert not th.is_alive(), "the learner did not stop"
    return L, out, learned


def test_e_end_to_end_exactly_once_resume_staleness():
    tmp = tempfile.mkdtemp(prefix="rl_impala_")
    try:
        w, net, value = _net(1)
        model = os.path.join(tmp, "model.pt")
        torch.save(w, model)
        md5 = IM.content_md5(w["state"], w["value"])
        hosts = ["h1", "h2", "hs"]
        spool = lambda h: os.path.join(tmp, h, f"spool_{h}")
        writers = {h: S.SpoolWriter(spool(h)) for h in hosts}
        made = {h: 0 for h in hosts}

        def emit_to(h):
            def f(hd, blob):
                made[h] += 1
                writers[h](hd, blob)
            return f
        # before the learner starts: two games per host (one books_kept chain each), the stale host's played with very old weights
        games = [("h1", 31, ("won", 1.0)), ("h1", 17, ("lost", -1.0)), ("h2", 26, ("cut", 0.0)), ("h2", 9, ("won", 1.0)), ("hs", 12, ("lost", -1.0))]
        for i, (h, n, end) in enumerate(games):
            fake_game(net, f"{h}-g{i}", n, 5, emit_to(h), -1000 if h == "hs" else 0, md5, seed=100 + i, end=end, host=h)
        first = dict(made)
        a = _learner_args(tmp, hosts, model, frozen_lag=0)     # lr 0 never moves the policy: the stale drop is steps - v here (test k: policy lag)
        # run 1: stop after about half of h1/h2's segments
        half = (first["h1"] + first["h2"]) // 2
        L1, out1, ids1 = _run_learner(a, lambda L: L.c["learned_segments"] >= half)
        assert out1["learned_segments"] >= half and out1["weights_unchanged"], out1
        # more games while nothing runs: they wait in the host spools
        for i, (h, n, end) in enumerate([("h1", 14, ("won", 1.0)), ("h2", 21, ("lost", -1.0))]):
            fake_game(net, f"{h}-late{i}", n, 5, emit_to(h), 0, md5, seed=300 + i, end=end, host=h)
        total = made["h1"] + made["h2"] + made["hs"]
        # run 2: resumes from last.pt and learns the rest
        L2, out2, ids2 = _run_learner(a, lambda L: len(L.ledger.state()) == 3 and sum(x["w"] for x in L.ledger.state().values()) >= total)
        assert L2.reg_last == out1["steps"] > 0, ("a resumed run counts --register-every from where it resumed", L2.reg_last, out1["steps"])
        both = ids1 + ids2
        assert len(both) == len(set(both)), "a segment consumed twice"
        assert sorted(both) == sorted([(h, s) for h in hosts for s in range(1, made[h] + 1)]), "a segment lost"
        learned = out1["learned_segments"] + out2["learned_segments"]
        dropped = out1["counts"].get("stale_dropped", 0) + out2["counts"].get("stale_dropped", 0)
        assert learned == made["h1"] + made["h2"] and dropped == made["hs"], (learned, dropped, made)
        assert out2["weights_unchanged"] and out2["weights_md5_start"] == out1["weights_md5_start"] == md5
        # the replay check: the learner's batched forward with the stick recurrence = the actor's per-decision lp (float32 rounding)
        for o in (out1, out2):
            rc = o["replay_check"]
            assert rc["decisions"] > 0 and rc["max_abs"] < 1e-4, rc
            bk = o["books_kept_diag"]
            assert bk["stick_recurrence"]["max_abs"] < 1e-4 and bk["plain_lstm_every_decision"]["max_abs"] > 1e-3, bk
        # the reference's memory was carried across segments (not the fallback) for the episodes learned in one run
        assert out1["counts"].get("ref_carried", 0) + out2["counts"].get("ref_carried", 0) > 0
        # acks: what the checkpoints consumed is gone from the host spools (the stale host's too)
        for h in hosts:
            left = [f for f in os.listdir(os.path.join(spool(h), "in")) if f.endswith(".seg")]
            assert len(left) == 0, (h, left)
            assert os.path.isfile(os.path.join(tmp, h, "LATEST.json")) and os.path.isfile(os.path.join(tmp, h, "weights", f"{md5}.pt"))
        pubs = out1["publishes"] + out2["publishes"]
        assert pubs and all(p["md5"] == md5 for p in pubs) and any(p["skipped"] for p in pubs[1:]), "lr 0: one file, later pushes skipped"
        assert out2["counts"].get("dup_consumed", 0) >= 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)



# ---------------------------------------------------------------- (g)
def _trickle_run(min_batch: int):
    tmp = tempfile.mkdtemp(prefix="rl_impala_mb_")
    try:
        w, net, value = _net(1)
        model = os.path.join(tmp, "model.pt")
        torch.save(w, model)
        md5 = IM.content_md5(w["state"], w["value"])
        hosts = ["t1", "t2", "t3"]
        writers = {h: S.SpoolWriter(os.path.join(tmp, h, f"spool_{h}")) for h in hosts}
        made = {h: 0 for h in hosts}
        done = threading.Event()
        # the games are played first, one after another (the model in threads at once tripped CPython's AST recursion check once),
        # and the hosts' writers then hand their segments over slowly
        segs = {h: [] for h in hosts}
        for i, h in enumerate(hosts):
            for j in range(4):
                fake_game(net, f"{h}-g{j}", 13, 5, lambda hd, blob, h=h: segs[h].append((hd, blob)), 0, md5, seed=500 + 10 * i + j, host=h)

        def host_actor(i, h):
            for hd, blob in segs[h]:
                time.sleep(0.8)                      # one segment every 0.8 s per host: the actors slowed down
                writers[h](hd, blob)
                made[h] += 1

        a = _learner_args(tmp, hosts, model, min_batch=min_batch, min_batch_wait_s=5.0)
        th = [threading.Thread(target=host_actor, args=(i, h), daemon=True) for i, h in enumerate(hosts)]

        def expect(L):
            if not getattr(expect, "started", False):
                expect.started = True
                for t in th:
                    t.start()
                threading.Thread(target=lambda: ([t.join() for t in th], done.set()), daemon=True).start()
            return done.is_set() and L.c["learned_segments"] >= sum(made.values())
        L, out, ids = _run_learner(a, expect)
        assert done.is_set(), "the fake actors did not finish"
        assert sum(made.values()) == sum(len(x) for x in segs.values()) == 36, made
        assert len(ids) == len(set(ids)) and out["learned_segments"] == sum(made.values()), (out["learned_segments"], made)
        return out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_g_min_batch_holds_steps_to_the_minimum():
    base = _trickle_run(0)
    small = sum(c for k, c in base["segments_per_step"].items() if int(k) < 3)
    assert small >= 3, ("the trickle should give small steps without --min-batch", base["segments_per_step"])
    out = _trickle_run(3)
    sps = {int(k): c for k, c in out["segments_per_step"].items()}
    under = sum(c for k, c in sps.items() if k < 3)
    assert under <= 1 and out["counts"].get("batch_under_min", 0) == under, (sps, out["counts"])
    assert sum(sps.values()) < sum(int(c) for c in base["segments_per_step"].values()), "fewer, fuller steps"
    assert out["min_batch"] == 3



# ---------------------------------------------------------------- (h)
def test_h_upgo_in_the_learner():
    tmp = tempfile.mkdtemp(prefix="rl_impala_upgo_")
    old_lock = os.environ.get("WARROOM_LEARNER_LOCK")
    os.environ["WARROOM_LEARNER_LOCK"] = os.path.join(tmp, "gpu_train.lock")
    try:
        w, net, value = _net(1)
        model = os.path.join(tmp, "model.pt")
        torch.save(w, model)
        md5 = IM.content_md5(w["state"], w["value"])
        blobs = []
        for i, (n, end) in enumerate(((23, ("won", 1.0)), (17, ("lost", -1.0)), (12, ("cut", 0.0)))):
            fake_game(net, f"g{i}", n, 5, lambda hd, b: blobs.append(b), 0, md5, seed=70 + i, end=end, host="h1")
        a = _learner_args(tmp, ["h1"], model)
        L = IM.Learner(a, stream_argv_of=lambda h: None, bc_argv_of=lambda h, cmd: None, log=lambda *x: None)
        for p_ in L.value.parameters():                  # a zero critic: V = 0 everywhere, the bootstrap too
            with torch.no_grad():
                p_.zero_()
        seq = iter(range(1, 10 ** 6))

        def segs_of(edit=None):
            out = []
            for b in blobs:
                h, body = S.decode(b)
                if edit is not None:
                    edit(h, body)
                sg = L.screen(IM.Raw("h1", next(seq), S.encode(h, body), 0.0))
                assert sg is not None, L.first_err
                out.append(sg)
            return out

        def step(segs, upgo):
            a.upgo = upgo
            c0 = dict(L.c)
            mbs = [IM.build_mb(segs[i:i + 1], L.dev, L.net.d, a, a.enc_mb) for i in range(len(segs))]
            r = L.train(segs, mbs, None)
            return r, {k: L.c[k] - c0.get(k, 0) for k in L.c if k.startswith("sum_")}, mbs

        def no_reward(h, body):
            body["reward"] = np.zeros_like(np.asarray(body["reward"], np.float32))
        r0, d0, _ = step(segs_of(no_reward), 0.0)
        r1, d1, _ = step(segs_of(no_reward), 1.0)
        assert d1["sum_upgo"] == 0.0 and abs(r1["grad_p"] - r0["grad_p"]) <= 1e-9 * max(1.0, r0["grad_p"]), (d1["sum_upgo"], r0, r1)
        r0, d0, _ = step(segs_of(), 0.0)
        r1, d1, mbs = step(segs_of(), 1.0)
        assert np.isfinite(d1["sum_upgo"]) and d1["sum_upgo"] != 0.0
        assert abs(r1["grad_p"] - r0["grad_p"]) > 1e-4 * r0["grad_p"], (r0["grad_p"], r1["grad_p"])
        # the zero critic: A^U = min(1, rho) G^U with rho = 1 (lr 0, the actor's weights), G^U by online.upgo's recursion per segment
        from bot import online as ON
        want = 0.0
        for mb in mbs:
            with torch.no_grad():
                lp, _, _, _ = IM.seg_forward(L.net, mb, L.dev, mb.h0, mb.c0)
            lpl = lp[mb.idx].double().numpy()
            r_, g_, m_ = (x.double().numpy() for x in (mb.r, mb.g, mb.mask))
            for b in range(r_.shape[0]):
                k = int(m_[b].sum())
                G = np.zeros(k)
                for t in range(k - 1, -1, -1):              # at a segment's last real step G = r + g V_next = r (V = 0)
                    G[t] = r_[b, t] if t == k - 1 else r_[b, t] + g_[b, t] * (G[t + 1] if r_[b, t + 1] >= 0 else 0.0)
                if k and np.all(g_[b, :k - 1] == g_[b, :k - 1]):
                    ref = ON.upgo(r_[b, :k].astype(np.float32), np.zeros(k, np.float32), 1.0, cut=True, dt=None)
                    assert np.allclose(ref[-1], G[-1]), (ref, G)
                want += float(-(G * lpl[b, :k]).sum())
        assert abs(d1["sum_upgo"] - want) <= 1e-4 * max(1.0, abs(want)), (d1["sum_upgo"], want)
        L.lock.release()
    finally:
        if old_lock is None:
            os.environ.pop("WARROOM_LEARNER_LOCK", None)
        else:
            os.environ["WARROOM_LEARNER_LOCK"] = old_lock
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------- (i), (j), (k)
def _small_learner(tmp, **kw):
    os.makedirs(tmp, exist_ok=True)
    w, net, value = _net(1)
    model = os.path.join(tmp, "model.pt")
    if not os.path.isfile(model):
        torch.save(w, model)
    md5 = IM.content_md5(w["state"], w["value"])
    a = _learner_args(tmp, ["h1"], model, **kw)
    L = IM.Learner(a, stream_argv_of=lambda h: None, bc_argv_of=lambda h, cmd: None, log=lambda *x: None)
    return L, a, net, md5


def _segs(L, net, md5, seeds=(70, 71, 72)):
    blobs = []
    for i, (n, end) in enumerate(((23, ("won", 1.0)), (17, ("lost", -1.0)), (12, ("cut", 0.0)))):
        fake_game(net, f"g{i}", n, 5, lambda hd, b: blobs.append(b), 0, md5, seed=seeds[i], end=end, host="h1")
    out = []
    for k, b in enumerate(blobs):
        sg = L.screen(IM.Raw("h1", k + 1, b, 0.0))
        assert sg is not None, L.first_err
        out.append(sg)
    return out


def _with_lock(fn):
    def run():
        tmp = tempfile.mkdtemp(prefix="rl_impala_oom_")
        old = os.environ.get("WARROOM_LEARNER_LOCK")
        os.environ["WARROOM_LEARNER_LOCK"] = os.path.join(tmp, "gpu_train.lock")
        try:
            fn(tmp)
        finally:
            if old is None:
                os.environ.pop("WARROOM_LEARNER_LOCK", None)
            else:
                os.environ["WARROOM_LEARNER_LOCK"] = old
            shutil.rmtree(tmp, ignore_errors=True)
    run.__name__ = fn.__name__
    return run


@_with_lock
def test_i_oom_redoes_the_step_in_smaller_micro_batches(tmp):
    """(i) A CUDA out-of-memory error in a step: the same segments again in micro-batches of half the size, the same gradients and losses
    as the step without it, the reference's carried memory as after a clean step; at one segment per micro-batch the batch is consumed
    unlearned (counted, acked), and the weights do not move."""
    kw = dict(lr=1e-3, value_lr=1e-3, approved="test (i)")
    res = []
    for inject in ("none", "once", "always", "none1"):
        L, a, net, md5 = _small_learner(os.path.join(tmp, inject), **kw)
        segs = _segs(L, net, md5)
        a.mb = 1 if inject == "none1" else 2
        mbs = [IM.build_mb(segs[i:i + a.mb], L.dev, L.net.d, a, a.enc_mb) for i in range(0, len(segs), a.mb)]
        orig, calls = IM.seg_forward, {"n": 0}

        def boom(net_, mb, *x, **y):
            calls["n"] += 1
            if inject == "always" or (inject == "once" and len(mb.segs) > 1):
                raise IM.OOM_ERRORS[0]("CUDA out of memory. Tried to allocate 526.00 MiB (test)")
            return orig(net_, mb, *x, **y)
        marked = []
        om = L.ledger.mark
        L.ledger.mark = lambda h, q: (marked.append((h, q)), om(h, q))
        w0 = [p_.detach().clone() for p_ in L.net.parameters()]
        IM.seg_forward = boom
        try:
            r = L.train(segs, mbs, None)
        finally:
            IM.seg_forward = orig
        res.append((inject, L, r, dict(L.c), {k: (v[0], v[1].clone()) for k, v in L.carry.items()}, marked, w0))
        L.lock.release()
    (_, L2m, r2m, c2m, k2m, m2m, _), (_, L1, r1, c1, k1, m1, _), (_, L2, r2, c2, k2, m2, w2), (_, L0, r0, c0, k0, m0, _) = res
    # the retried step (micro-batches of 2, out of memory, again in 1s) is the clean step in micro-batches of 1
    assert c0.get("oom", 0) == 0 and c1["oom"] == 1 and L1.steps == L0.steps == 1, (c0, c1)
    for k in ("sum_pg", "sum_v_loss", "sum_kl_term"):
        assert abs(c1[k] - c0[k]) <= 1e-6 * max(1.0, abs(c0[k])), (k, c0[k], c1[k])
        assert abs(c2m[k] - c0[k]) <= 1e-3 * max(1.0, abs(c0[k])), ("micro-batches of 2 v 1: float32 rounding only", k, c2m[k], c0[k])
    assert abs(r1["grad_p"] - r0["grad_p"]) <= 1e-6 * r0["grad_p"] and abs(r1["grad_v"] - r0["grad_v"]) <= 1e-6 * max(1e-9, r0["grad_v"])
    assert all(torch.equal(p_, q_) for p_, q_ in zip(L1.net.parameters(), L0.net.parameters())), "the same update as the clean step"
    n = len(m0)
    assert n > 3 and c1["learned_segments"] == c0["learned_segments"] == n and c1.get("ref_carried", 0) == c0.get("ref_carried", 0)
    assert k1.keys() == k0.keys() and all(k1[e][0] == k0[e][0] and torch.allclose(k1[e][1], k0[e][1], atol=1e-6) for e in k0)
    assert sorted(m1) == sorted(m0) == [("h1", q) for q in range(1, n + 1)]
    assert c2["oom"] == 2 and c2["oom_skipped_segments"] == n and L2.steps == 0 and c2.get("learned_segments", 0) == 0, c2
    assert sorted(m2) == [("h1", q) for q in range(1, n + 1)] and r2.get("oom_skipped")
    assert all(torch.equal(p_, q_) for p_, q_ in zip(L2.net.parameters(), w2)), "a skipped batch moved the weights"


def test_j_critic_monitor_rows_on_disk():
    """(j) The critic monitor writes each finished game as it ends ([sum V, n, sum V^2] per phase and critic), a cut episode writes
    nothing, and a new monitor on the file starts from its last `window` games: the same summary."""
    tmp = tempfile.mkdtemp(prefix="rl_mon_")
    try:
        path = os.path.join(tmp, "critic_games.jsonl")
        m = IM.CriticMonitor(("V", "V_P"), window=4, path=path)
        rng = np.random.default_rng(3)
        for g in range(6):
            tau = np.sort(rng.uniform(0, 1500, 40))
            m.add(f"e{g}", tau[:20], {"V": rng.normal(0, 0.5, 20), "V_P": rng.normal(0, 0.5, 20)})
            m.add(f"e{g}", tau[20:], {"V": rng.normal(0, 0.5, 20), "V_P": rng.normal(0, 0.5, 20)})
            m.finish(f"e{g}", 1.0 if g % 2 else -1.0, step=10 * g)
        m.add("cut", [5.0], {"V": [0.1], "V_P": [0.2]})
        m.drop("cut")
        rows = [__import__("json").loads(x) for x in open(path, encoding="utf-8")]
        assert len(rows) == 6 and [r["step"] for r in rows] == [0, 10, 20, 30, 40, 50]
        r0 = np.asarray(rows[0]["V"])
        assert r0.shape == (4, 3) and r0[:, 1].sum() == 40 and np.all(r0[:, 2] >= r0[:, 0] ** 2 / np.maximum(r0[:, 1], 1) - 1e-9)
        with open(path, "a", encoding="utf-8") as f:
            f.write('{"ep": "half')                    # a line cut by a crash
        m2 = IM.CriticMonitor(("V", "V_P"), window=4, path=path)
        assert m2.reloaded == 6 and len(m2.done) == 4 and m2.summary() == m.summary()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


@_with_lock
def test_k_policy_lag_counts_policy_steps_only(tmp):
    """(k) frozen_until: a fresh learner and one resumed with the policy still equal to its model start frozen at their step; lr 0 steps keep
    it there, so a segment of any version before it has lag = steps - frozen_until; the first lr > 0 step ends it; a resumed policy that moved
    keeps the checkpoint's value."""
    L, a, net, md5 = _small_learner(tmp)
    assert L.frozen_until == 0 and L.lag_of(0) == 0
    segs = _segs(L, net, md5)
    for _ in range(3):                                   # lr 0 (the critic-only warm-up): the policy does not move
        L.train(segs[:1], [IM.build_mb(segs[:1], L.dev, L.net.d, a, a.enc_mb)], None)
    assert L.steps == 3 and L.frozen_until == 3 and L.lag_of(0) == 0 and L.lag_of(2, 10) == 7
    L.checkpoint()
    L.lock.release()
    L2, a2, _, _ = _small_learner(tmp, lr=1e-3, approved="test (k)")
    assert L2.steps == 3 and L2.frozen_until == 3, "the resumed policy equals the model: frozen at the resume step"
    L2.train(segs[1:2], [IM.build_mb(segs[1:2], L2.dev, L2.net.d, a2, a2.enc_mb)], None)
    assert L2.steps == 4 and L2.frozen_until == 3 and L2.lag_of(0) == 1 and L2.lag_of(4) == 0
    L2.checkpoint()
    L2.lock.release()
    L3, _, _, _ = _small_learner(tmp, lr=1e-3, approved="test (k)")
    assert L3.frozen_until == 3 and L3.lag_of(1) == 1, "a moved policy keeps the checkpoint's frozen_until"
    L3.lock.release()


def _wait(cond, s=5.0):
    t_end = time.time() + s
    while not cond():
        if time.time() > t_end:
            return False
        time.sleep(0.01)
    return True


class _Cl:
    def __init__(self, stat):
        self.stats = {"frames": 0, "bytes": 0, "connects": 1, "missing": 0, "dups": 0, "bad_sum": 0, "clock_off": None, "stat": stat}


@_with_lock
def test_l_a_stale_pile_counts_nothing_fresh_and_is_dropped_on_receipt(tmp):
    """(l, 6 Nov) rlnp0's block 2 began with block 1's 2217 unsent segments in front of the fresh ones: the status counted all 3166 waiting
    segments and the actors' cap held 80 of 86 games on every host. The status now counts, per host, only the segments inside the policy
    window (lag <= --max-lag: queued ones by their header's v, unsent ones by the stream server's unsent_v; an older server's unsent all
    count), a segment already over --max-lag when it arrives is dropped there (consumed, counted), and a stale pile of 3000 holds no game."""
    import json
    from bot import rl_actors as RA
    L, a, net, md5 = _small_learner(tmp, max_lag=256)
    try:
        L.frozen_until, L.steps = None, 2400
        L.queue = IM.SegQueue(10000, 1 << 30)
        mk = lambda v, k: S.encode({"v": v, "ep": f"e{k}", "k": 0}, {"n": 0})
        for i in range(1200):                                 # the stale pile: 1200 queued from h1 at v2050 (lag 350) ...
            assert L.queue.put(IM.Raw("h1", i + 1, b"x", 0.0, 2050), 1.0)
        for i in range(3):                                    # ... and 3 fresh ones from h2
            assert L.queue.put(IM.Raw("h2", i + 1, b"x", 0.0, 2390), 1.0)
        now = time.time()
        L.clients = {"h1": _Cl({"unsent": 1800, "unsent_v": [[2000, 1000], [2100, 800]], "t_pc": now}),      # ... and 1800 unsent
                     "h2": _Cl({"unsent": 5, "unsent_v": [[2144, 0], [2390, 4], [-1, 1]], "t_pc": now}),        # unknown v counts
                     "h3": _Cl({"unsent": 7, "t_pc": now})}                                                    # an older server
        row = L.status()
        assert (row["hosts"]["h1"]["fresh"], row["hosts"]["h2"]["fresh"], row["hosts"]["h3"]["fresh"]) == (0, 3 + 5, 7), row["hosts"]
        assert row["backlog_fresh"] == 15 and row["queue_n"] == 1203
        st = json.load(open(os.path.join(a.run, "status.json")))
        assert st["backlog_fresh"] == 15 and st["hosts"]["h1"]["unsent"] == 1800
        job = RA.ActorJob("t", ["h1", "h2", "h3"], "/tree", max_backlog=600, status_path=os.path.join(a.run, "status.json"), log=lambda *x: None)
        ts = [job.task() for _ in range(30)]
        for t in ts:
            new = job.on_final(t, True)
            assert len(new) == 1 and not new[0].avoid, "a stale pile of 3000 held a fresh game"
        assert job.held == 0
        n0 = L.queue.depth()[0]
        L.on_frame("h1", 9001, mk(2000, 1), {"t_rx": 0.0})   # over --max-lag on arrival: dropped, consumed
        assert L.queue.depth()[0] == n0 and L.c["stale_on_receipt"] == 1 and L.c["stale_dropped"] == 1 and L.ledger.consumed("h1", 9001)
        L.on_frame("h2", 9002, mk(2399, 2), {"t_rx": 0.0})   # fresh: queued with its version
        assert L.queue.depth()[0] == n0 + 1 and L.queue.q[-1].v == 2399 and not L.ledger.consumed("h2", 9002)
        L.on_frame("h2", 9003, b"no header", {"t_rx": 0.0})   # unreadable: queued, screen() rejects it (counted) as before
        assert L.queue.depth()[0] == n0 + 2 and L.queue.q[-1].v is None
    finally:
        L.lock.release()


@_with_lock
def test_m_publish_retries_a_host_that_missed_it_and_alarms(tmp):
    """(m, 6 Nov) block 1's last two publishes failed in a Wi-Fi outage (DNS) and every host kept v2150, silently, into block 2. A host
    that misses a publish is sent the last version again every PUBLISH_RETRY_S (that host only) until it holds it; HOST-WEIGHTS-STALE is
    raised in alerts.log while it is more than PUB_ALARM_BEHIND publishes behind and cleared once it holds the last; a clean stop
    publishes the run's last version, retried up to FINAL_PUBLISH_S."""
    L, a, net, md5 = _small_learner(tmp)
    L.hosts = ["h1", "h2"]
    down, calls = {"h2"}, []

    def push(hosts, local, dest, after=None, timeout=900, **kw):
        calls.append(tuple(sorted(hosts)))
        return {h: {"ok": h not in down, "skipped": False, "s": 0.0, "err": "" if h not in down else "Could not resolve hostname"}
                for h in hosts}
    alerts = os.path.join(tmp, "alerts.log")
    old = (IM.BC.push, IM.ALERTS, IM.PUBLISH_RETRY_S, IM.FINAL_PUBLISH_S)
    IM.BC.push, IM.ALERTS, IM.PUBLISH_RETRY_S, IM.FINAL_PUBLISH_S = push, alerts, 0.05, 0.3
    th = None
    try:
        L.steps = 0
        r = L.publish()
        assert r["failed"] and "h2" in r["failed"] and L.hosts_behind() == ["h2"] and L.host_v == {"h1": 0}
        for s in (1, 2):
            L.steps = s
            L.publish()
        assert L.pubs_behind() == {"h1": 0, "h2": 3} and L.status()["weights"] == {"v": 2, "behind": {"h1": 0, "h2": 3}}
        txt = open(alerts).read()
        assert "RAISE HOST-WEIGHTS-STALE" in txt and "h2 holds vNone (3 publishes behind)" in txt and txt.count("RAISE") == 1
        a.publish_s = 60.0                                   # the next publish is far: only the retries run
        n_retry = calls.count(("h2",))
        th = threading.Thread(target=L.publisher, daemon=True)
        th.start()
        assert _wait(lambda: calls.count(("h2",)) >= n_retry + 3), "the missed host is not retried between publishes"
        assert L.host_v["h2"] is None if "h2" in L.host_v else True
        down.clear()                                         # the network is back
        assert _wait(lambda: L.host_v.get("h2") == 2), "the host that came back did not get the last version"
        assert _wait(lambda: "CLEAR HOST-WEIGHTS-STALE" in open(alerts).read()) and not L.hosts_behind()
        k = len(calls)
        time.sleep(0.3)
        assert len(calls) == k, "nothing is pushed again while every host holds the last version"
        L.halt.set()
        th.join(5)
        down.add("h2")
        L.steps = 3
        n_retry = calls.count(("h2",))
        t0 = time.time()
        L.final_publish()                                    # h2 down: retried until FINAL_PUBLISH_S, then left behind (logged)
        assert L.host_v["h1"] == 3 and L.hosts_behind() == ["h2"] and calls.count(("h2",)) >= n_retry + 3 and time.time() - t0 < 5
        down.clear()
        L.final_publish()
        assert not L.hosts_behind() and L.host_v == {"h1": 3, "h2": 3}
    finally:
        IM.BC.push, IM.ALERTS, IM.PUBLISH_RETRY_S, IM.FINAL_PUBLISH_S = old
        L.halt.set()
        if th is not None:
            th.join(5)
        L.lock.release()


if __name__ == "__main__":
    for k, fn in sorted(globals().items()):
        if k.startswith("test_") and callable(fn):
            t0 = time.time()
            fn()
            print("PASS", k, f"{time.time() - t0:.1f}s")
