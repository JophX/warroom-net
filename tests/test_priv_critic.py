"""The privileged critic in system 3 (bot/priv_critic.py, bot/segment.py, bot/impala.py), CPU only.

(a) priv_critic.Tracker: a decision at game time t gets the vector of the latest sample at or before t (zeros, flag 0, before the first);
    the vector's logit column is the adjudication predictor's logit / 10; no sample after t is ever used.
(b) Segmenter: once samples() was called, every segment carries "priv" [n + boot, F], each decision's row the vector of the latest
    sample among those read so far (the play loop reads every 30 game s, so up to ~60 s old, never newer than the decision), the
    bootstrap decision's too; a game without samples carries none.
(c) Learner --priv-critic 1: V_P equals V at init (warm start), so their sums match; V_P's critic loss is there; with --adv-critic f the
    policy's gradient is the one without V_P (a shadow), and stays so after V_P is changed, while --adv-critic p then changes it.
(d) CriticMonitor: AUC (Mann-Whitney, midranks), EV and bias per phase on a hand-made window; cut episodes are dropped.

    python -m pytest tests/test_priv_critic.py
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "tests")):
    if p not in sys.path:
        sys.path.insert(0, p)
import test_impala as TI  # noqa: E402
from bot import adjudicate as ADJ  # noqa: E402
from bot import impala as IM  # noqa: E402
from bot import priv_critic as PCR  # noqa: E402
from bot import segment as S  # noqa: E402


def _side(rng, t, k):
    """One side's sample as the engine writes it (the fields bot/adjudicate.features reads)."""
    return {"t": t, "cash": float(rng.integers(0, 5000)), "spent": float(100 * t * (k + 1)), "buildings": int(3 + t // 120), "units": int(t // 40),
            "unit_types": [[int(rng.integers(0, 50)), int(rng.integers(1, 6))] for _ in range(3)],
            "structures": [[int(rng.integers(0, 50)), int(rng.integers(1, 3))] for _ in range(2)],
            "upgrades": list(range(int(t // 300))), "power_made": 10.0 + t / 60, "power_used": 8.0 + t / 70}


def _trace(rng, n):
    return [(30.0 * (i + 1), _side(rng, 30.0 * (i + 1), 0), _side(rng, 30.0 * (i + 1), 1)) for i in range(n)]


# ---------------------------------------------------------------- (a)
def test_a_tracker_no_future():
    rng = np.random.default_rng(0)
    pred = ADJ.Predictor()
    tr = _trace(rng, 6)
    T = PCR.Tracker(pred, "hard_nocheat+oil")
    F = PCR.width(pred)
    assert F == len(pred.mean) + 2
    z = T.at(10.0)
    assert z.shape == (F,) and not z.any(), "before the first sample: zeros, flag 0"
    T.update(tr[:3])
    v = T.at(75.0)                                   # samples at 30, 60, 90: the one at 60
    assert v[-1] == 1.0 and np.allclose(v, PCR.vector(tr[:2], 1, pred, "hard"))
    assert np.isclose(v[-2], max(-3.0, min(3.0, pred.logit(tr[:2], 1, "hard") / 10.0)), atol=1e-5)
    T.update(tr)                                     # later samples arrive: a decision at 75 s still sees the 60 s one
    assert np.allclose(T.at(75.0), v)
    assert np.allclose(T.at(1e9), PCR.vector(tr, 5, pred, "hard"))
    # features at i use only samples up to i: changing a later sample changes nothing at i
    tr2 = [x for x in tr]
    tr2[4] = (tr2[4][0], _side(rng, 150.0, 5), tr2[4][2])
    assert np.allclose(PCR.vector(tr, 3, pred, "hard"), PCR.vector(tr2, 3, pred, "hard"))


# ---------------------------------------------------------------- (b)
def _game_with_samples(net, ep, n_dec, T, emit, md5, seed, with_samples=True):
    rng = np.random.default_rng(seed)
    trace = _trace(np.random.default_rng(seed + 1), 60)
    decs = [TI.TS._dec(rng, int(rng.integers(3, 9))) for _ in range(n_dec)]
    seg = S.Segmenter(T, emit, "unused.pt", {}, meta={"ep": ep, "g": seed, "host": "h1", "level": "hard_nocheat+oil", "v": 0, "md5": md5,
                                                       "cfg_md5": S.cfg_md5(TI.TS.CFG)})
    seg.rec, seg.books, seg.memory = TI.FakeRec(decs), True, True
    pol = TI.FakePol()
    s_in, f, frames, nxt, reads = None, 0, [], 0.0, []
    for d in decs:
        f += int(rng.integers(300, 2400))
        t = f / 60.0
        if with_samples and t >= nxt:              # online.play: a read every 30 game s, the samples written so far
            nxt = t + 30.0
            got = [x for x in trace if x[0] <= t]
            reads.append((t, len(got)))
            seg.samples(got)
        pol._state0 = s_in
        lp, s_out = TI.actor_step(net, d, s_in)
        pol.state = s_out
        seg.row(None, {"trace": None, "lp": lp, "f": f, "reward": 0.0}, pol, None)
        assert seg.broken is None, seg.broken
        frames.append(f)
        s_in = pol.state
    seg.end(1.0, cut=False, result={"won": True})
    return seg, frames, trace, reads


def test_b_segmenter_priv_rows():
    w, net, value = TI._net(1)
    md5 = IM.content_md5(w["state"], w["value"])
    got = []
    seg, frames, trace, reads = _game_with_samples(net, "e1", 23, 5, lambda h, b: got.append(S.decode(b)), md5, 11)
    pred = ADJ.Predictor()
    F = PCR.width(pred)
    nonzero = 0
    for k, (h, body) in enumerate(got):
        pv = np.asarray(body["priv"], np.float32)
        assert pv.shape == (len(body["decs"]), F)
        fr = np.asarray(body["f"], np.int64)
        for j in range(len(fr)):
            t = fr[j] / 60.0
            m = max(n for tr_, n in reads if tr_ <= t + 1e-9)          # the samples the last read at or before t handed over
            want = PCR.vector(trace[:m], m - 1, pred, "hard") if m else np.zeros(F, np.float32)
            assert m == 0 or trace[m - 1][0] <= t, "never a sample after the decision"
            assert np.allclose(pv[j], want, atol=2e-2 * (1 + np.abs(want))), (k, j)        # float16 in the segment
            nonzero += int(pv[j, -1] == 1.0)
    assert nonzero > 10
    assert seg.stats.get("priv_errors", 0) == 0
    none = []
    _game_with_samples(net, "e2", 12, 5, lambda h, b: none.append(S.decode(b)), md5, 12, with_samples=False)
    assert all("priv" not in body for _, body in none)


# ---------------------------------------------------------------- (c)
def test_c_learner_shadow_and_switch():
    tmp = tempfile.mkdtemp(prefix="rl_priv_")
    old_lock = os.environ.get("WARROOM_LEARNER_LOCK")
    os.environ["WARROOM_LEARNER_LOCK"] = os.path.join(tmp, "gpu_train.lock")
    try:
        w, net, value = TI._net(1)
        model = os.path.join(tmp, "model.pt")
        torch.save(w, model)
        md5 = IM.content_md5(w["state"], w["value"])
        blobs = []
        for i, n in enumerate((23, 17)):
            _game_with_samples(net, f"g{i}", n, 5, lambda h, b: blobs.append(b), md5, 30 + i)
        assert any(S.decode(b)[1]["priv"][:, -1].any() for b in blobs)

        def learner(**kw):
            a = TI._learner_args(tmp, ["h1"], model, **kw)
            return IM.Learner(a, stream_argv_of=lambda h: None, bc_argv_of=lambda h, cmd: None, log=lambda *x: None), a
        seq = iter(range(1, 10 ** 6))

        def step(L, a):
            segs = []
            for b in blobs:
                sg = L.screen(IM.Raw("h1", next(seq), b, 0.0))
                assert sg is not None, L.first_err
                segs.append(sg)
            c0 = dict(L.c)
            mbs = [IM.build_mb(segs[i:i + 2], L.dev, L.net.d, a, a.enc_mb) for i in range(0, len(segs), 2)]
            r = L.train(segs, mbs, None)
            return r, {k: L.c[k] - c0.get(k, 0) for k in L.c if k.startswith("sum_")}
        L0, a0 = learner()
        r0, d0 = step(L0, a0)
        L0.lock.release()
        L1, a1 = learner(priv_critic=1, adv_critic="f")
        assert a1.priv_F == PCR.width(ADJ.Predictor())
        r1, d1 = step(L1, a1)
        assert abs(d1["sum_V_P"] - d1["sum_V"]) <= 1e-5 * max(1.0, abs(d1["sum_V"])), "warm start: V_P = V"
        assert d1["sum_v_loss_p"] > 0 and abs(d1["sum_v_loss_p"] - d1["sum_v_loss"]) <= 1e-5 * max(1.0, d1["sum_v_loss"])
        assert abs(r1["grad_p"] - r0["grad_p"]) <= 1e-6 * r0["grad_p"], "a shadow V_P changes nothing the policy learns"
        with torch.no_grad():                        # V_P learns to read its inputs: now it differs from V
            for p_ in L1.value_p.parameters():
                p_.add_(0.05 * torch.randn_like(p_))
        r1b, d1b = step(L1, a1)
        assert abs(d1b["sum_V_P"] - d1b["sum_V"]) > 1e-3
        assert abs(r1b["grad_p"] - r0["grad_p"]) <= 1e-6 * r0["grad_p"], "--adv-critic f: still V's advantages"
        a1.adv_critic = "p"
        r1p, _ = step(L1, a1)
        assert abs(r1p["grad_p"] - r0["grad_p"]) > 1e-4 * r0["grad_p"], "--adv-critic p: V_P's advantages"
        L1.lock.release()
    finally:
        if old_lock is None:
            os.environ.pop("WARROOM_LEARNER_LOCK", None)
        else:
            os.environ["WARROOM_LEARNER_LOCK"] = old_lock
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------- (d)
def test_d_critic_monitor():
    assert IM.auc([0.1, 0.4, 0.35, 0.8], [False, False, True, True]) == 0.75
    assert IM.auc([1, 1, 1, 1], [True, False, True, False]) == 0.5
    assert IM.auc([0.2, 0.3], [True, True]) is None
    M = IM.CriticMonitor(("V", "V_P"), window=10)
    games = [(+1.0, 0.6, 0.9), (-1.0, -0.2, -0.8), (-1.0, 0.1, -0.5), (+1.0, -0.1, 0.4)]
    for i, (G, v, vp) in enumerate(games):
        M.add(f"e{i}", [10.0, 100.0, 400.0], {"V": [v, v, 0.0], "V_P": [vp, vp, 0.0]})
        M.finish(f"e{i}", G)
    M.add("cut", [10.0], {"V": [5.0], "V_P": [5.0]})
    M.drop("cut")
    out = M.summary()
    assert out["games"] == 4 and out["wins"] == 2
    g = np.array([G for G, _, _ in games])
    v = np.array([x for _, x, _ in games])
    assert out["V"]["0m+"]["n"] == 4 and out["V"]["0m+"]["auc"] == 0.75
    assert np.isclose(out["V"]["0m+"]["ev"], round(1 - ((g - v) ** 2).sum() / ((g - g.mean()) ** 2).sum(), 3))
    assert np.isclose(out["V"]["0m+"]["bias"], round(float((v - g).mean()), 3))
    assert out["V_P"]["0m+"]["auc"] == 1.0 and "5m+" in out["V"] and "10m+" not in out["V"]


# ---------------------------------------------------------------- (e)
def test_e_critic_starts_from_fitted_files_once():
    """--priv-init / --value-init (5 Nov, DESIGN_NOTES ~13:50 rec. 2) and --value-lr-p (rec. 3): a critic starts from a fitted file, once
    per file (the checkpoint records its md5): a restart with the same file keeps the trained critic and its moments, a new file restarts
    that critic from it with fresh AdamW moments; V_P's group has its own lr."""
    tmp = tempfile.mkdtemp(prefix="rl_inits_")
    old_lock = os.environ.get("WARROOM_LEARNER_LOCK")
    os.environ["WARROOM_LEARNER_LOCK"] = os.path.join(tmp, "gpu_train.lock")
    try:
        from bot import priv as PV
        from bot.imitate import mlp
        w, net, value = TI._net(1)
        model = os.path.join(tmp, "model.pt")
        torch.save(w, model)
        md5 = IM.content_md5(w["state"], w["value"])
        blobs = []
        for i, n in enumerate((23, 17)):
            _game_with_samples(net, f"g{i}", n, 5, lambda h, b: blobs.append(b), md5, 40 + i)
        F = PCR.width(ADJ.Predictor())
        files = {}
        for nm, seed in (("pA", 3), ("pB", 4), ("v", 5)):
            torch.manual_seed(seed)
            m = PV.PrivCritic(net.d, F) if nm != "v" else mlp(net.d, net.d, 1)
            files[nm] = os.path.join(tmp, f"{nm}.pt")
            torch.save(m.state_dict(), files[nm])
        same = lambda mod, sd: all(torch.equal(mod.state_dict()[k].cpu(), sd[k].cpu()) for k in sd)
        seq = iter(range(1, 10 ** 6))

        def learner(**kw):
            a = TI._learner_args(tmp, ["h1"], model, lr=0.0, value_lr=1e-3, value_lr_p=1e-4, priv_critic=1, adv_critic="f",
                                 approved="test", **kw)
            return IM.Learner(a, stream_argv_of=lambda h: None, bc_argv_of=lambda h, cmd: None, log=lambda *x: None), a

        def step(L, a):
            segs = [L.screen(IM.Raw("h1", next(seq), b, 0.0)) for b in blobs]
            assert all(sg is not None for sg in segs), L.first_err
            mbs = [IM.build_mb(segs[i:i + 2], L.dev, L.net.d, a, a.enc_mb) for i in range(0, len(segs), 2)]
            L.train(segs, mbs, None)
        # a fresh run: both critics from their files, V_P's lr its own, the md5s recorded
        L, a = learner(priv_init=files["pA"], value_init=files["v"])
        assert same(L.value_p, torch.load(files["pA"])) and same(L.value, torch.load(files["v"]))
        assert [g["lr"] for g in L.opt.param_groups] == [0.0, 1e-3, 1e-3, 1e-4] and not L.zero_lr
        assert L.inits == {"value": IM.file_md5(files["v"]), "value_p": IM.file_md5(files["pA"])}
        step(L, a)
        assert not same(L.value_p, torch.load(files["pA"])) and not same(L.value, torch.load(files["v"])), "both critics learned"
        L.checkpoint()
        vp1 = {k: v.detach().clone() for k, v in L.value_p.state_dict().items()}
        v1 = {k: v.detach().clone() for k, v in L.value.state_dict().items()}
        L.lock.release()
        # a restart with the same files: the trained critics and their moments are kept
        L, a = learner(priv_init=files["pA"], value_init=files["v"])
        assert same(L.value_p, vp1) and same(L.value, v1)
        assert all(len(L.opt.state[p_]) > 0 for p_ in L.vpp) and all(len(L.opt.state[p_]) > 0 for p_ in L.vp)
        assert [g["lr"] for g in L.opt.param_groups] == [0.0, 1e-3, 1e-3, 1e-4]
        L.lock.release()
        # a new V_P file: V_P restarts from it with fresh moments; V (same file) keeps its training
        L, a = learner(priv_init=files["pB"], value_init=files["v"])
        assert same(L.value_p, torch.load(files["pB"])) and same(L.value, v1)
        assert all(len(L.opt.state[p_]) == 0 for p_ in L.vpp) and all(len(L.opt.state[p_]) > 0 for p_ in L.vp)
        assert L.inits["value_p"] == IM.file_md5(files["pB"])
        step(L, a)                                    # the fresh moments start again (no stale state, finite)
        assert all(torch.isfinite(p_).all() for p_ in L.vpp) and not same(L.value_p, torch.load(files["pB"]))
        L.checkpoint()
        vp2 = {k: v.detach().clone() for k, v in L.value_p.state_dict().items()}
        L.lock.release()
        # no files: a resumed run keeps what it has (and the record of where its critics started)
        L, a = learner()
        assert same(L.value_p, vp2) and L.inits == {"value": IM.file_md5(files["v"]), "value_p": IM.file_md5(files["pB"])}
        L.lock.release()
        # --priv-init without the privileged critic is refused
        a = TI._learner_args(tmp + "_x", ["h1"], model, priv_init=files["pA"])
        try:
            IM.Learner(a, stream_argv_of=lambda h: None, bc_argv_of=lambda h, cmd: None, log=lambda *x: None)
            raise AssertionError("--priv-init without --priv-critic 1 was accepted")
        except SystemExit as e:
            assert "--priv-init needs --priv-critic 1" in str(e)
    finally:
        if old_lock is None:
            os.environ.pop("WARROOM_LEARNER_LOCK", None)
        else:
            os.environ["WARROOM_LEARNER_LOCK"] = old_lock
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.rmtree(tmp + "_x", ignore_errors=True)
