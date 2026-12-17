"""AlphaStar's privileged critic (bot/as_critic.py) and the guarantee that no privileged input reaches the policy, CPU only.

(a) featurize_v2: a decision sees only samples at or before its own game time (changing a later sample changes nothing); per side
    log1p statistics, log1p money collected and collected in the last 120 / 300 s, sqrt counts of every unit and structure template,
    1 per completed upgrade, then time, sample age and the has-sample flag; zeros (time only) before the first sample; ids outside the
    policy's n_tmpl / n_upg are counted, never written anywhere.
(b) ASBaseline: the published shape (Linear 256, 16 ResBlocks with LayerNorm, ReLU, Linear 1, (2/pi) atan((pi/2) x)), so values lie in
    (-1, 1); a ResBlock starts as the identity; use_priv False reads c only (noise in priv changes nothing); with priv it reads it; it
    reads c and priv detached (no gradient can flow back into either); both segment formats (v1 F = 109, v2) fit behind V_P(c, priv).
(c) td_lambda_targets (AlphaStar's TD(lambda), no off-policy correction): hand-computed recursion with a terminal and a bootstrap;
    lambda 1 = the Monte-Carlo return inside a segment, lambda 0 = one-step TD; equal to vtrace's v_s when pi = mu.
(d) Gradient isolation, the learner's own loss composition (bot/impala.Learner.train) with V_P = ASBaseline as the advantage baseline
    (--adv-critic p) and UPGO on: the policy terms (V-trace PG, KL, UPGO) give no gradient to any critic parameter and none to the
    privileged input; the critics' losses give no gradient to any policy parameter. In a real Learner step (bot/impala.py) the policy's
    gradient is the same with the critics' loss weight 1 or 0, and V_P = ASBaseline runs behind its V_P(c, priv) call.
(e) Play-time isolation: the play path's code (imitate.Net, imitate.Policy, online.Scored, online.play's policy calls, rl_actor's weight
    swap) never names a privileged module or field, and only learner-side modules import them; a game cut into segments with the
    samples read (bot/segment.Segmenter.samples) leaves exactly the same played log-probabilities, tapes, frames, stick flags and start
    states as the same game without them (only body["priv"] is added); the weights the learner publishes to the actors hold no critic.

    python -m pytest tests/test_as_critic.py
"""
from __future__ import annotations

import ast
import copy
import inspect
import math
import os
import re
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
import test_priv_critic as TP  # noqa: E402
from bot import adjudicate as ADJ  # noqa: E402
from bot import as_critic as AC  # noqa: E402
from bot import impala as IM  # noqa: E402
from bot import online as O  # noqa: E402
from bot import priv_critic as PCR  # noqa: E402
from bot import segment as S  # noqa: E402
from bot import vtrace as VT  # noqa: E402

torch.set_num_threads(2)


def _s(t, cash, spent, b, u, units=(), structs=(), upg=(), pm=10.0, pu=5.0):
    return {"t": t, "cash": cash, "spent": spent, "buildings": b, "units": u, "unit_types": [list(x) for x in units],
            "structures": [list(x) for x in structs], "upgrades": list(upg), "power_made": pm, "power_used": pu}


def _trace():
    return [(0.0, _s(0, 10000, 0, 1, 1, [(258, 1)], [(210, 1)], [24]), _s(0, 10000, 0, 1, 1, [(258, 1)], [(210, 1)], [24])),
            (30.0, _s(30, 8000, 2500, 2, 3, [(258, 2), (269, 1)], [(210, 1), (240, 1)], [24]), _s(30, 9000, 1500, 2, 2, [(258, 2)], [(206, 1), (210, 1)], [])),
            (60.0, _s(60, 1200, 9800, 3, 8, [(217, 4), (258, 2)], [(206, 1), (240, 1), (243, 1)], [80]), _s(60, 7000, 4000, 2, 5, [(221, 3)], [(206, 1)], [24, 80])),
            (90.0, _s(90, 2000, 13500, 3, 11, [(217, 4), (221, 3), (5000, 1)], [(206, 1), (213, 1)], [80, 999]), _s(90, 1400, 12400, 5, 11, [(221, 8)], [(206, 1), (1894, 1)], [24, 80]))]


# ---------------------------------------------------------------- (a)
def test_a_featurize_v2_no_future_and_content():
    spec = AC.spec_v2(2117, 85)
    F = AC.width(spec)
    tr = _trace()
    oov = [0]
    v = AC.featurize_v2(tr, 2, 75.0, spec, oov)
    assert v.shape == (F,) and v.dtype == np.float32 and oov[0] == 0
    o = 0
    own_stats = v[o:o + AC.N_STATS]
    assert np.allclose(own_stats, np.log1p([1200, 9800, 3, 8, 10.0, 5.0, 1]))
    o += AC.N_STATS
    own_score = v[o:o + AC.N_SCORE]
    W = lambda s: s["cash"] + s["spent"]
    assert np.allclose(own_score, np.log1p([W(tr[2][1]), W(tr[2][1]) - W(tr[0][1]), W(tr[2][1]) - W(tr[0][1])]))
    o += AC.N_SCORE
    bow = v[o:o + 2117]
    assert bow[217] == 2.0 and np.isclose(bow[258], math.sqrt(2)) and bow[206] == 1.0 and bow[240] == 1.0 and bow[243] == 1.0
    assert np.count_nonzero(bow) == 5 and np.isclose(bow.sum(), 2 + math.sqrt(2) + 3)
    o += 2117
    upg = v[o:o + 85]
    assert upg[80] == 1.0 and upg.sum() == 1.0
    assert np.allclose(v[-3:], [75.0 / 2400.0, 15.0 / 30.0, 1.0])
    # no future: a decision at 75 s with sample 2 (t = 60) is unchanged whatever sample 3 holds
    tr2 = copy.deepcopy(tr)
    tr2[3] = (90.0, _s(90, 1, 1, 99, 99, [(217, 50)], [], [1, 2, 3]), tr2[3][2])
    assert np.array_equal(AC.featurize_v2(tr2, 2, 75.0, spec), v)
    import pytest
    with pytest.raises(AssertionError, match="after the decision"):
        AC.featurize_v2(tr, 3, 75.0, spec)            # sample 3 (t = 90) for a decision at 75 s: refused
    # before the first sample: zeros but the time
    z = AC.featurize_v2(tr, -1, 12.0, spec)
    assert np.count_nonzero(z) == 1 and np.isclose(z[-3], 12.0 / 2400.0)
    # out-of-range ids (5000 > n_tmpl, 999 > n_upg) are counted, not written
    oov = [0]
    v3 = AC.featurize_v2(tr, 3, 95.0, spec, oov)
    assert oov[0] == 2 and np.isfinite(v3).all()


# ---------------------------------------------------------------- (b)
def test_b_baseline_shape_range_and_inputs():
    torch.manual_seed(0)
    d = 32
    for spec in (AC.spec_v1(109), AC.spec_v2(50, 10)):
        F = AC.width(spec)
        net = AC.ASBaseline(d, spec)
        assert len(net.blocks) == 16 and net.inp.out_features == 256 and net.out.in_features == 256 and net.out.out_features == 1
        assert all(isinstance(b.n1, torch.nn.LayerNorm) for b in net.blocks)
        c, p = torch.randn(64, d) * 3, torch.randn(64, F) * 3
        v = net(c, p)
        assert v.shape == (64,) and bool((v.abs() < 1).all())
        # the squash is AlphaStar's on the last linear's output
        with torch.no_grad():
            x = net.out(torch.relu(net.blocks(net.inp(net.features(c, p))))).squeeze(-1)
        assert torch.allclose(v, (2 / math.pi) * torch.atan((math.pi / 2) * x), atol=1e-6)
        # a ResBlock starts as the identity
        x0 = torch.randn(8, 256)
        assert torch.equal(net.blocks[0](x0), x0)
        # with priv the value reads it
        assert not torch.allclose(net(c, p), net(c, p + torch.randn_like(p)))
        # c and priv are read detached: no gradient reaches either
        c2, p2 = c.clone().requires_grad_(True), p.clone().requires_grad_(True)
        net(c2, p2).sum().backward()
        assert c2.grad is None and p2.grad is None
        # the "without opponent info" arm ignores priv entirely
        net0 = AC.ASBaseline(d, spec, use_priv=False)
        assert torch.equal(net0(c, p), net0(c, torch.randn_like(p) * 100))
        assert net0.inp.in_features == d


# ---------------------------------------------------------------- (c)
def test_c_td_lambda_targets():
    r = torch.tensor([[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
    g = torch.tensor([[0.9, 0.8, 0.0, 0.0], [0.9, 0.9, 0.9, 0.0]])      # row 0: terminal at step 2 (padding after); row 1: 3 steps, bootstrap
    m = torch.tensor([[1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 1.0, 0.0]])
    V = torch.tensor([[0.1, 0.2, 0.3, 0.0], [0.5, -0.5, 0.25, 0.0]])
    nV = torch.tensor([[0.2, 0.3, 0.0, 0.0], [-0.5, 0.25, 0.7, 0.0]])    # V(x_{t+1}); row 1's last is the bootstrap value 0.7
    for lam in (0.0, 0.8, 1.0):
        L = torch.full_like(r, lam) * m
        got = AC.td_lambda_targets(r, g, L, V, nV, m).double()
        for b in range(2):
            n = int(m[b].sum())
            want = [0.0] * n
            nxt = None
            for t in range(n - 1, -1, -1):
                boot = float(nV[b, t]) if nxt is None else (1 - lam) * float(nV[b, t]) + lam * nxt
                want[t] = float(r[b, t]) + float(g[b, t]) * boot
                nxt = want[t]
            assert np.allclose(got[b, :n].numpy(), want, atol=1e-6), (lam, b)
    # lambda 1: the discounted Monte-Carlo return inside a segment (row 0: terminal); lambda 0: one-step TD
    L1 = torch.ones_like(r) * m
    G1 = AC.td_lambda_targets(r, g, L1, V, nV, m)
    assert np.allclose(G1[0, :3].numpy(), [0.9 * 0.8 * 1.0, 0.8 * 1.0, 1.0], atol=1e-6)
    L0 = torch.zeros_like(r)
    assert torch.allclose(AC.td_lambda_targets(r, g, L0, V, nV, m), (r + g * nV) * m, atol=1e-6)
    # pi = mu: vtrace's v_s with the same lambdas
    L = torch.full_like(r, 0.8) * m
    vs = VT.vtrace(torch.zeros_like(r), torch.zeros_like(r), r, g, L, V, nV, m)["vs"]
    assert torch.allclose(AC.td_lambda_targets(r, g, L, V, nV, m), vs)


# ---------------------------------------------------------------- (d)
def _segments(net, md5, n_games=2, with_samples=True):
    blobs = []
    for i, n in enumerate((23, 17)[:n_games]):
        TP._game_with_samples(net, f"g{i}", n, 5, lambda h, b: blobs.append(b), md5, 30 + i, with_samples=with_samples)
    return blobs


def test_d_gradient_isolation_unit():
    """The learner's loss terms (bot/impala.Learner.train), written out on one micro-batch, V_P = ASBaseline the advantage baseline."""
    torch.manual_seed(0)
    w, net, value = TI._net(1)
    md5 = IM.content_md5(w["state"], w["value"])
    blobs = _segments(net, md5)
    F = PCR.width(ADJ.Predictor())
    segs = [IM.Seg(IM.Raw("h", i, b, 0.0), *S.decode(b), 0) for i, b in enumerate(blobs)]
    a = TI._learner_args(tempfile.gettempdir(), ["h"], "unused.pt", priv_F=F)
    mb = IM.build_mb(segs[:3], "cpu", net.d, a, a.enc_mb)
    assert mb.priv is not None and mb.priv.shape[1] == F and bool(mb.priv[:, -1].any())
    vp = AC.ASBaseline(net.d, AC.spec_v1(F))
    priv = mb.priv.clone().requires_grad_(True)
    lp, c, _, _ = IM.seg_forward(net, mb, "cpu", mb.h0, mb.c0)
    V = value(c.detach().float()).squeeze(-1)
    Vp = vp(c.detach().float(), priv)
    with torch.no_grad():
        Vd, Vpd = V.detach(), Vp.detach()
        lpi = lp.detach()[mb.idx]
        vt = VT.vtrace(mb.lmu, lpi, mb.r, mb.g, mb.lam, Vd[mb.idx], Vd[mb.nidx], mb.mask)
        vtp = VT.vtrace(mb.lmu, lpi, mb.r, mb.g, mb.lam, Vpd[mb.idx], Vpd[mb.nidx], mb.mask)
        Gu = VT.upgo_returns(mb.r, mb.g, Vpd[mb.idx], Vpd[mb.nidx], mb.mask)
        au = torch.clamp(torch.exp(vt["log_rho"]), max=1.0) * (Gu - Vpd[mb.idx])
    m, lpl = mb.mask, lp[mb.idx]
    ratio = vt["rho"] * torch.exp(lpl - lpl.detach())
    pol_loss = -(vtp["pg_adv"] * lpl * m).sum() + (O.kl_loss_term(lpl, lpl.detach() - 0.1, ratio, a, 1.0) * m).sum() - (au * lpl * m).sum()
    crit_loss = 0.5 * (((vt["vs"] - V[mb.idx]) ** 2) * m).sum() + 0.5 * (((vtp["vs"] - Vp[mb.idx]) ** 2) * m).sum()
    pp = [x for x in net.parameters() if x.requires_grad]                 # Net.freq is a fixed Fourier table (requires_grad False)
    cp = [x for x in list(vp.parameters()) + list(value.parameters()) if x.requires_grad]
    g_pol = torch.autograd.grad(pol_loss, cp + [priv], retain_graph=True, allow_unused=True)
    assert all(x is None for x in g_pol), "a policy term reached a critic parameter or the privileged input"
    g_crit = torch.autograd.grad(crit_loss, pp + [priv], retain_graph=True, allow_unused=True)
    assert all(x is None for x in g_crit), "a critic loss reached a policy parameter or the privileged input"
    g_pp = torch.autograd.grad(pol_loss, pp, allow_unused=True)
    assert any(x is not None and float(x.abs().sum()) > 0 for x in g_pp), "the policy terms must still train the policy"


def _learner(tmp, model, **kw):
    a = TI._learner_args(tmp, ["h1"], model, **kw)
    return IM.Learner(a, stream_argv_of=lambda h: None, bc_argv_of=lambda h, cmd: None, log=lambda *x: None), a


def _step(L, a, blobs, seq):
    segs = []
    for b in blobs:
        sg = L.screen(IM.Raw("h1", next(seq), b, 0.0))
        assert sg is not None, L.first_err
        segs.append(sg)
    mbs = [IM.build_mb(segs[i:i + 2], L.dev, L.net.d, a, a.enc_mb) for i in range(0, len(segs), 2)]
    c0 = dict(L.c)
    r = L.train(segs, mbs, None)
    return r, {k: L.c[k] - c0.get(k, 0) for k in L.c if k.startswith("sum_")}


def test_d_learner_policy_gradient_ignores_critic_losses_and_runs_as_baseline():
    tmp = tempfile.mkdtemp(prefix="rl_ascrit_")
    old_lock = os.environ.get("WARROOM_LEARNER_LOCK")
    os.environ["WARROOM_LEARNER_LOCK"] = os.path.join(tmp, "gpu_train.lock")
    try:
        w, net, value = TI._net(1)
        model = os.path.join(tmp, "model.pt")
        torch.save(w, model)
        md5 = IM.content_md5(w["state"], w["value"])
        blobs = _segments(net, md5)
        seq = iter(range(1, 10 ** 6))
        grads = {}
        for vc in (1.0, 0.0):
            L, a = _learner(tmp, model, priv_critic=1, adv_critic="p", upgo=1.0, vc=vc, lr=0.0, value_lr=0.0)
            torch.manual_seed(5)
            L.value_p = AC.ASBaseline(L.net.d, AC.spec_v1(a.priv_F))          # the published architecture behind V_P(c, priv)
            L.vpp = list(L.value_p.parameters())
            r, dsum = _step(L, a, blobs, seq)
            assert np.isfinite(r["grad_p"]) and dsum["sum_v_loss_p"] > 0 and "sum_V_P" in dsum and "sum_upgo" in dsum
            grads[vc] = r["grad_p"]
            L.lock.release()
        assert abs(grads[1.0] - grads[0.0]) <= 1e-6 * max(1.0, grads[1.0]), grads
    finally:
        if old_lock is None:
            os.environ.pop("WARROOM_LEARNER_LOCK", None)
        else:
            os.environ["WARROOM_LEARNER_LOCK"] = old_lock
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------- (e)
PRIV_TOKENS = ("as_critic", "priv_critic", "bot.priv", "PrivCritic", "ASBaseline", "value_p", "priv_F", "\"priv\"", "'priv'", "samples(")


def test_e_play_path_names_no_privileged_input():
    from bot import imitate, rl_actor
    for obj in (imitate.Net, imitate.Policy, O.Scored, rl_actor.Swapper):
        src = inspect.getsource(obj)
        for tok in PRIV_TOKENS:
            assert tok not in src, (obj.__name__, tok)
    # online.play: the samples go to the segment hook only; nothing privileged is passed to the Policy or its act()
    play = inspect.getsource(O.play)
    tree = ast.parse(play.lstrip())
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id == "pol":
            names = {n.id for a_ in list(node.args) + [k.value for k in node.keywords] for n in ast.walk(a_) if isinstance(n, ast.Name)}
            assert not names & {"trace", "hook", "adjud", "drill"}, (node.func.attr, names)
    assert re.search(r"hook\.samples\(trace\)", play), "online.play hands the samples to the segment hook (bot/segment.Segmenter)"
    # who imports the privileged modules: the learner side only (never imitate.py, the play path's policy)
    importers = {}
    for fn in os.listdir(os.path.join(ROOT, "bot")):
        if fn.endswith(".py"):
            txt = open(os.path.join(ROOT, "bot", fn), encoding="utf-8", errors="replace").read()
            for mod in ("as_critic", "priv_critic"):
                if re.search(rf"(from bot import [^\n]*\b{mod}\b|import bot\.{mod}|from bot\.{mod} import)", txt):
                    importers.setdefault(mod, set()).add(fn)
    assert importers.get("as_critic", set()) <= {"impala.py"}, importers
    assert importers.get("priv_critic", set()) <= {"segment.py", "impala.py"}, importers
    assert "imitate.py" not in set().union(*importers.values()) and "online.py" not in set().union(*importers.values())


def test_e_segments_with_samples_change_nothing_the_policy_played():
    w, net, value = TI._net(1)
    md5 = IM.content_md5(w["state"], w["value"])
    with_p, without = [], []
    TP._game_with_samples(net, "e", 23, 5, lambda h, b: with_p.append(S.decode(b)), md5, 11, with_samples=True)
    TP._game_with_samples(net, "e", 23, 5, lambda h, b: without.append(S.decode(b)), md5, 11, with_samples=False)
    assert len(with_p) == len(without) > 2
    for (h1, b1), (h2, b2) in zip(with_p, without):
        assert "priv" in b1 and "priv" not in b2
        for k in ("played", "f", "stick", "reward", "pseudo"):
            assert np.array_equal(np.asarray(b1[k]), np.asarray(b2[k])), k
        assert (b1["state0"] is None) == (b2["state0"] is None)
        if b1["state0"] is not None:
            assert all(np.array_equal(x, y) for x, y in zip(b1["state0"], b2["state0"]))
        for d1, d2 in zip(b1["decs"], b2["decs"]):
            assert d1.keys() == d2.keys() and not any("priv" in k for k in d1["enc"])
            for k in d1["enc"]:
                assert np.array_equal(np.asarray(d1["enc"][k]), np.asarray(d2["enc"][k])), k
        h1 = {k: v for k, v in h1.items() if k not in ("t_first", "t_emit", "body_bytes", "body_md5")}
        h2 = {k: v for k, v in h2.items() if k not in ("t_first", "t_emit", "body_bytes", "body_md5")}
        assert h1 == h2


def test_e_published_weights_hold_no_critic():
    tmp = tempfile.mkdtemp(prefix="rl_ascrit_pub_")
    old_lock = os.environ.get("WARROOM_LEARNER_LOCK")
    os.environ["WARROOM_LEARNER_LOCK"] = os.path.join(tmp, "gpu_train.lock")
    try:
        w, net, value = TI._net(1)
        model = os.path.join(tmp, "model.pt")
        torch.save(w, model)
        L, a = _learner(tmp, model, priv_critic=1, adv_critic="p")
        L.value_p = AC.ASBaseline(L.net.d, AC.spec_v1(a.priv_F))
        L.hosts = []                                   # no host to push to: only the local file is written
        row = L.publish()
        ck = torch.load(os.path.join(a.run, "weights", f"{row['md5']}.pt"), map_location="cpu", weights_only=False)
        assert set(ck) == {"cfg", "state", "value"}, set(ck)
        assert not any(k.startswith(("value_p", "pvalue")) for k in ck["state"])
        # the actor loads the policy's state only (rl_actor.Swapper), so a critic could not reach the play path even if it were there
        from bot import rl_actor
        sw = inspect.getsource(rl_actor.Swapper)
        assert "pol.net.load_state_dict(ck[\"state\"])" in sw and "value" not in sw.replace("ck.get(\"value\", {})", "")
        L.lock.release()
    finally:
        if old_lock is None:
            os.environ.pop("WARROOM_LEARNER_LOCK", None)
        else:
            os.environ["WARROOM_LEARNER_LOCK"] = old_lock
        shutil.rmtree(tmp, ignore_errors=True)


def _synth_fit_data(tmp: str, n_games: int, seed: int, d: int) -> str:
    """critic_data.py's layout (npz + json + tables.json) for a tiny critic_fit run."""
    rng = np.random.default_rng(seed)
    cols = {k: [] for k in ("game", "c", "V_f", "tau", "G", "gamma", "r", "p1_ideal", "p1_read", "i_ideal", "i_read")}
    eps = []
    for k in range(n_games):
        won = bool(k % 2)
        n = int(rng.integers(20, 40))
        tau = np.sort(rng.uniform(0.0, 900.0, n))
        sgn = 1.0 if won else -1.0
        p1 = rng.normal(0.0, 1.0, (n, 109)) + sgn * 0.5
        for key, v in (("game", np.full(n, k)), ("c", rng.normal(0.0, 1.0, (n, d)) + sgn * 0.3), ("V_f", np.full(n, 0.1 * sgn)), ("tau", tau),
                       ("G", sgn * 0.999 ** ((900.0 - tau) / 20.0)), ("gamma", np.full(n, 0.99)), ("r", np.zeros(n)), ("p1_ideal", p1),
                       ("p1_read", p1), ("i_ideal", np.full(n, -1)), ("i_read", np.full(n, -1))):
            cols[key].append(v)
        eps.append({"ep": f"s{seed}-{k}", "won": won, "length_s": 900.0})
    dt = {"game": np.int32, "c": np.float16, "p1_ideal": np.float16, "p1_read": np.float16, "i_ideal": np.int32, "i_read": np.int32}
    p = os.path.join(tmp, f"s{seed}.npz")
    np.savez(p, **{k: np.concatenate(v).astype(dt.get(k, np.float32)) for k, v in cols.items()})
    import json
    with open(p[:-4] + ".json", "w") as f:
        json.dump({"episodes": eps, "counts": {"episodes": n_games}}, f)
    with open(p[:-4] + ".tables.json", "w") as f:
        json.dump([[] for _ in eps], f)
    return p


def test_f_fit_merge_refuses_parts_fitted_on_another_file_order():
    """(5 Nov) tools/critic/critic_fit.py's parts index decisions by their position in --data; a merge over the same files in another order
    put every value on the wrong decision (it scrambled all fitted critics but one). The parts now record their --data and a merge checks it."""
    import pytest
    sys.path.insert(0, os.path.join(ROOT, "tools", "critic"))
    import critic_fit as CF
    from bot.imitate import mlp
    tmp = tempfile.mkdtemp(prefix="as_critic_fit_")
    try:
        d = 8
        torch.save({"cfg": {"n_tmpl": 4, "n_upg": 2, "d": d}, "value": mlp(d, d, 1).state_dict()}, os.path.join(tmp, "w.pt"))
        data = [_synth_fit_data(tmp, 15, s, d) for s in (1, 2)]
        common = ["--weights", os.path.join(tmp, "w.pt"), "--models", "f_now,adj_ref,pc_v1f", "--folds", "3", "--epochs", "1", "--threads", "1",
                  "--boot", "30"]
        out = os.path.join(tmp, "fit.json")
        for k in range(3):
            assert CF.main(["--data", *data, "--out", out, "--only-fold", str(k), *common]) == 0
        parts = [f"{out}.fold{k}.oof.npz" for k in range(3)]
        assert CF.main(["--data", *data, "--out", os.path.join(tmp, "merged.json"), "--merge", *parts, *common]) == 0
        with pytest.raises(SystemExit, match="same files, same order"):
            CF.main(["--data", *data[::-1], "--out", os.path.join(tmp, "wrong.json"), "--merge", *parts, *common])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
