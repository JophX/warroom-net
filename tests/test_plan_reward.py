"""The plan pseudo-rewards (bot/plan_reward.py: AlphaStar's z rewards) from the potentials to the learner's loss, CPU only.

(a) levenshtein, decay at its edges, and the weights' bound (all three streams at most sum(w) = 1.0, under the win-loss swing 2).
(b) PlanTrack is MadeCount: random order / refused / cancel streams give MadeCount's counts exactly; its made list holds each thing as
    often as its count, in order, a cancel taking back the newest instance (checked against a plain list kept by hand).
(c) Potentials on a hand-made plan: nothing made is -1 per stream, the plan itself 0, a thing the plan lacks costs 1 / |z|.
(d) Real pro files against their own plan (plan_v7, the hindsight z training shows): the made list rebuilds the plan's build order,
    every potential ends at its maximum 0, the undecayed returns are exactly 1 and the build order's (never decayed) too: a pro on
    its own plan earns the best pseudo-reward there is (skipped without the data).
(e) Segmenter: each decision gets the change its own order made, decay at its time (a refused order nets 0 on the decision that sent
    it, the last decision's at end()), against a reference kept by hand; a stream not drawn is 0 in the segments but counted in
    pseudo_raw; a game without a plan gets none; a MadeCount put in after install breaks the tape, never a silent wrong reward.
(f) Learner: segments from (e) pass screen (a wrong shape or a NaN is rejected); a pseudo stream fed the win-loss rewards with the
    win-loss critic's weights gives exactly the win-loss terms (same V-trace, mask, discounts, sign); a stream off everywhere adds
    nothing; a critic alone never reaches the policy (detached core); the weighted policy term does.

    python tests/test_plan_reward.py      (or: python -m pytest tests/test_plan_reward.py)
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "tests")):
    if p not in sys.path:
        sys.path.insert(0, p)
import test_impala as TI  # noqa: E402  (the stub net, the fake actor's step and the learner's test arguments)
import test_staleness as TS  # noqa: E402
from bot import impala as IM  # noqa: E402
from bot import plan_reward as PR  # noqa: E402
from bot import segment as S  # noqa: E402
from bot.imitate import OT, MadeCount  # noqa: E402

PRO_VAL = r"C:\WarRoomBot\base_audit\pro_val_paths.txt"
MADE = (OT["construct"], OT["queue_unit"], OT["queue_upgrade"])
CANCEL = (OT["cancel_construct"], OT["cancel_unit"], OT["cancel_upgrade"])


# ---------------------------------------------------------------- (a)
def test_a_levenshtein_decay_bound():
    L = PR.levenshtein
    assert L("kitten", "sitting") == 3 and L("", "abc") == 3 and L("abc", "") == 3 and L([], []) == 0
    assert L([1, 2, 3], [1, 2, 3]) == 0 and L([1, 2, 3], [3, 2, 1]) == 2 and L([1, 2], [2, 1, 2]) == 1
    rng = np.random.default_rng(0)
    for _ in range(200):
        a, b = list(rng.integers(0, 4, rng.integers(0, 8))), list(rng.integers(0, 4, rng.integers(0, 8)))
        assert L(a, b) == L(b, a) and abs(len(a) - len(b)) <= L(a, b) <= max(len(a), len(b))
    for t, want in ((0, 1.0), (479.9, 1.0), (480, 0.5), (959.9, 0.5), (960, 0.25), (1439.9, 0.25), (1440, 0.0), (5000, 0.0)):
        assert PR.decay(t) == want, (t, PR.decay(t))
    assert PR.W_PG == (0.25, 0.375, 0.375) and abs(PR.bound_check() - 1.0) < 1e-12 < 2.0 - PR.bound_check()


# ---------------------------------------------------------------- (b)
def _ref_apply(seq, counts, typ, tmpl):
    """A plain list and dict kept by hand: what one order changes (None, or how to undo it)."""
    if tmpl is None or tmpl < 0:
        return None
    if typ in MADE:
        key = (2 if typ == OT["queue_upgrade"] else 1, int(tmpl))
        seq.append(key)
        counts[key] = counts.get(key, 0) + 1
        return ("pop", key)
    if typ in CANCEL:
        key = (2 if typ == OT["cancel_upgrade"] else 1, int(tmpl))
        if counts.get(key, 0) <= 0:
            return None
        j = max(i for i, k in enumerate(seq) if k == key)
        seq.pop(j)
        counts[key] -= 1
        return ("insert", j, key)
    return None


def _ref_undo(seq, counts, u):
    if u is None:
        return
    if u[0] == "pop":
        seq.pop()
        counts[u[1]] -= 1
    else:
        seq.insert(u[1], u[2])
        counts[u[2]] += 1


def test_b_plantrack_is_madecount():
    types = list(MADE) + list(CANCEL) + [OT["move"], OT["sell"]]
    for seed in range(20):
        rng = np.random.default_rng(seed)
        tr, mc = PR.PlanTrack(), MadeCount()
        seq, counts, undo = [], {}, None
        for step in range(400):
            if undo is not None or rng.random() < 0.5:
                if rng.random() < 0.25:           # the game refused the last order
                    tr.refused()
                    mc.refused()
                    _ref_undo(seq, counts, undo)
                    undo = None
            typ = int(types[rng.integers(len(types))])
            tmpl = None if rng.random() < 0.05 else int(rng.integers(-1, 6))
            k1, k2 = tr.order(typ, tmpl), mc.order(typ, tmpl)
            assert k1 == k2
            undo = _ref_apply(seq, counts, typ, tmpl)
            assert tr.n == mc.n and tr.last == mc.last, (seed, step)
            assert tr.seq == seq, (seed, step)
            assert {k: v for k, v in tr.n.items() if v} == {k: v for k, v in counts.items() if v}
        # a stamped event per change left after the refusals: made ones +1, cancels -1, their sum the counts
        tr.stamp(1.0)
        tot = {}
        for k, i, d, t in tr.events:
            tot[(k, i)] = tot.get((k, i), 0) + d
            assert t == 1.0
        assert {k: v for k, v in tot.items() if v} == {k: v for k, v in tr.n.items() if v}
    try:
        base = MadeCount()
        base.order(OT["construct"], 3)
        PR.PlanTrack(base)
        raise AssertionError("a PlanTrack must start from an empty MadeCount")
    except ValueError:
        pass


# ---------------------------------------------------------------- (c)
NT, NU = 10, 5
BO = np.array([[1, 3], [1, 4], [2, 1], [1, 3], [1, 5]] + [[0, 0]] * 15, np.int64)      # z_bo units: 3 4 3 5 (the upgrade is cum's)
CUM = np.zeros(NT + NU, np.uint8)
CUM[[3, 4, 5, 7]] = 1
CUM[NT + 1] = CUM[NT + 2] = 1


def test_c_potentials():
    tg = PR.Target(BO, CUM, NT, NU)
    assert tg.bo == [3, 4, 3, 5] and tg.units == {3, 4, 5, 7} and tg.upgs == {1, 2} and tg.sizes() == (4, 4, 2)
    np.testing.assert_array_equal(PR.potentials([], tg), [-1.0, -1.0, -1.0])
    plan = [(1, 3), (1, 4), (2, 1), (1, 3), (1, 5), (1, 7), (2, 2)]
    np.testing.assert_array_equal(PR.potentials(plan, tg), [0.0, 0.0, 0.0])
    np.testing.assert_allclose(PR.potentials(plan + [(1, 9), (2, 4)], tg), [0.0, -0.25, -0.5])       # off-plan things: 1 / |z| each
    np.testing.assert_allclose(PR.potentials([(1, 4), (1, 3), (1, 3), (1, 5)], tg), [-0.5, -0.25, -1.0])
    # rewards telescope: the sum of step rewards is Phi_end - Phi_0 (no decay before 8 min)
    phi, tot = PR.potentials([], tg), np.zeros(3)
    for i in range(1, len(plan) + 1):
        new = PR.potentials(plan[:i], tg)
        tot += PR.step_reward(phi, new, 60.0 * i)
        phi = new
    np.testing.assert_allclose(tot, [1.0, 1.0, 1.0])
    r = PR.step_reward(np.zeros(3), np.ones(3), 1000.0)
    np.testing.assert_allclose(r, [1.0, 0.25, 0.25])                                              # the build order never decays
    np.testing.assert_array_equal(PR.Target(np.zeros((20, 2), np.int64), np.zeros(NT + NU), NT, NU).has(), [False] * 3)
    assert PR.active_streams(5, 0.25).tolist() == PR.active_streams(5, 0.25).tolist()
    draws = np.array([PR.active_streams(g, 0.25) for g in range(4000)])
    assert np.all(np.abs(draws.mean(0) - 0.25) < 0.03), draws.mean(0)
    assert not PR.active_streams(7, 0.0).any() and PR.active_streams(7, 1.0).all()


# ---------------------------------------------------------------- (d)
def test_d_pro_files_reach_their_own_plan():
    if not os.path.isfile(PRO_VAL):
        import pytest
        pytest.skip("no pro validation files (C:\\WarRoomBot\\base_audit)")
    from bot import imitate as I
    nt, nu = I.vocab_sizes()
    files = [ln.strip() for ln in open(PRO_VAL) if ln.strip() and os.path.isfile(ln.strip())][:5]
    assert files
    for f in files:
        d = np.load(f)
        pv = I.plan_v7(d, nt, nu)
        tg = PR.Target(pv["bo"], pv["cum"], nt, nu)
        out = PR.file_returns(d, tg)
        units = [i for k, i in out["track"].seq if k == 1]
        assert units[:len(tg.bo)] == tg.bo, f
        np.testing.assert_array_equal(out["phi_end"], [0.0, 0.0, 0.0])
        has = tg.has()
        np.testing.assert_allclose(out["ret_raw"], has.astype(float), atol=1e-12, err_msg=f)
        assert abs(out["ret"][0] - 1.0) < 1e-12 and np.all(out["ret"] <= 1.0 + 1e-12) and np.all(np.isfinite(out["r"]))


# ---------------------------------------------------------------- (e)
class PolZ:
    """A books_kept Policy's face to the Segmenter, with what install() reads: the plan in extra, the net's vocabulary, MadeCount."""
    books_kept = True

    def __init__(self, net, plan=True):
        self.net = net
        self.extra = {"z_bo": torch.as_tensor(BO)[None], "z_cum": torch.as_tensor(CUM)[None],
                      "z_on": torch.tensor([1.0 if plan else 0.0])}
        self.made = MadeCount()
        self.state = self._state0 = None


def _stub_net():
    _, net, _ = TI._net(1)
    net.n_tmpl, net.n_upg = NT, NU               # the plan's vocabulary (the stub's own is smaller: the pseudo-rewards never index the net)
    return net


def pseudo_game(net, ep, n_dec, T, emit, md5, seed, want=(1, 1, 1), plan=True, end=("won", 1.0), host="h1", step_f=(600, 2400)):
    """fake_game (test_impala) with orders: each decision may first see its previous order refused, then sends one order. Returns
    (the Segmenter, the hand-kept reference reward of every decision [n, 3], the frames)."""
    rng = np.random.default_rng(seed)
    decs = [TS._dec(rng, int(rng.integers(3, 9))) for _ in range(n_dec)]
    seg = S.Segmenter(T, emit, "unused.pt", {}, meta={"ep": ep, "g": seed, "host": host, "level": "hard", "v": 0, "md5": md5,
                                                       "cfg_md5": S.cfg_md5(TS.CFG), "pseudo_on": np.asarray(want, bool)})
    seg.rec, seg.books, seg.memory = TI.FakeRec(decs), True, True
    pol = PolZ(net, plan)
    seg.install(pol)
    tg = PR.Target(BO, CUM, NT, NU)
    ref_seq, ref_counts, undo = [], {}, None
    phis_before, phis_after = [], []                  # per decision: Phi before its order, after its net change (refusal included)
    types = list(MADE) * 3 + list(CANCEL) + [OT["move"], OT["attack_move"] if "attack_move" in OT else OT["move"]]
    s_in, f, frames = None, 0, []
    for j, d in enumerate(decs):
        f += int(rng.integers(*step_f))
        if undo is not None and rng.random() < 0.3:   # the game refused decision j-1's order: seen at decision j
            pol.made.refused()
            _ref_undo(ref_seq, ref_counts, undo)
        if j > 0:
            phis_after.append(PR.potentials(ref_seq, tg))
        phis_before.append(PR.potentials(ref_seq, tg))
        undo = None
        if rng.random() < 0.85:                       # an order (else a decision that sends nothing the track counts)
            typ = int(types[rng.integers(len(types))])
            upg = typ in (OT["queue_upgrade"], OT["cancel_upgrade"])
            if rng.random() < 0.5:                    # half the things the plan's (a game that follows it in part), half any
                tmpl = int(rng.choice([1, 2] if upg else [3, 4, 5, 7]))
            else:
                tmpl = int(rng.integers(0, NU if upg else NT))
            pol.made.order(typ, tmpl)
            undo = _ref_apply(ref_seq, ref_counts, typ, tmpl)
        pol._state0 = s_in
        lp, s_out = TI.actor_step(net, d, s_in)
        pol.state = s_out
        seg.row(None, {"trace": None, "lp": lp, "f": f, "reward": 0.0}, pol, None)
        assert seg.broken is None, seg.broken
        frames.append(f)
        s_in = pol.state
    phis_after.append(PR.potentials(ref_seq, tg))     # the last order: no later decision to see it refused
    if end[0] == "cut":
        seg.end(0.0, cut=True, result={"won": None})
    else:
        seg.end(end[1], cut=False, result={"won": end[0] == "won"})
    ref = np.array([PR.step_reward(b, a, fr / 60.0) for b, a, fr in zip(phis_before, phis_after, frames)])
    return seg, ref, frames


def test_e_segmenter_pseudo_rewards():
    net = _stub_net()
    changed = np.zeros(3, bool)
    for seed, want, T in ((1, (1, 1, 1), 7), (2, (1, 0, 1), 5), (3, (0, 1, 0), 64), (4, (1, 1, 1), 1)):
        out = []
        seg, ref, frames = pseudo_game(net, f"e{seed}", 60, T, lambda h, b: out.append(S.decode(b)), "m", seed, want=want)
        assert frames[-1] / 60.0 > PR.DECAY_EDGES_S[1], "the game reaches the decayed part"
        got = np.concatenate([b["pseudo"] for _, b in out])
        assert got.shape == (60, 3) and got.dtype == np.float32
        on = np.asarray(want, bool)
        np.testing.assert_allclose(got, (ref * on).astype(np.float32), atol=1e-6)
        np.testing.assert_allclose(seg.pseudo_raw, ref.sum(0), atol=1e-9)
        assert all(h["pseudo_on"] == [int(x) for x in want] for h, _ in out)
        changed |= (np.abs(ref) > 0).any(0)
        # the whole game: Phi_end - Phi_0 when undecayed (the reference's own telescoping, the build order never decayed)
        tg = PR.Target(BO, CUM, NT, NU)
        assert abs(ref[:, 0].sum() - (PR.potentials(seg.track.seq, tg)[0] + 1.0)) < 1e-9
    assert changed.all(), "every stream had rewards in these games"
    # a refused order nets 0 on the decision that sent it; the last decision's reward comes at end()
    out = []
    seg = S.Segmenter(4, lambda h, b: out.append(S.decode(b)), "unused.pt", {}, meta={"ep": "r", "v": 0, "md5": "m", "cfg_md5": "c",
                                                                                     "pseudo_on": np.ones(3, bool)})
    rng = np.random.default_rng(9)
    seg.rec, seg.books, seg.memory = TI.FakeRec([TS._dec(rng, 4) for _ in range(4)]), True, False
    pol = PolZ(net)
    seg.install(pol)
    script = [(False, OT["construct"], 3), (True, OT["move"], 0), (False, OT["construct"], 4), (False, OT["queue_upgrade"], 1)]
    for j, (refuse, typ, tmpl) in enumerate(script):
        if refuse:
            pol.made.refused()
        pol.made.order(typ, tmpl)
        pol._state0, pol.state = pol.state, object()
        seg.row(None, {"trace": None, "lp": 0.0, "f": 60 * (j + 1), "reward": 0.0}, pol, None)
    seg.end(1.0, cut=False, result={"won": True})
    p = np.concatenate([b["pseudo"] for _, b in out])
    np.testing.assert_array_equal(p[0], [0, 0, 0])           # built 3, refused: nothing
    np.testing.assert_array_equal(p[1], [0, 0, 0])           # a move
    np.testing.assert_allclose(p[2], [0.25, 0.25, 0.0])      # 4: one of the build order's (lev 3 of 4 left) and of the units' set
    np.testing.assert_allclose(p[3], [0.0, 0.0, 0.5])        # the last decision's upgrade, given at end()
    assert out[-1][1]["reward"][-1] == 1.0
    # no plan (z_on 0): no target, no reward; the PlanTrack records what was made (5 Nov, the no-plan RL run), the same as the same
    # game with a plan (the same orders and refusals from the same seed), each thing at the time of the decision that made it
    out = []
    seg, _, frames = pseudo_game(net, "np", 12, 5, lambda h, b: out.append(S.decode(b)), "m", 5, plan=False)
    assert seg.tg is None and all(not b["pseudo"].any() for _, b in out) and all(h["pseudo_on"] == [0, 0, 0] for h, _ in out)
    assert not seg.pseudo_raw.any() and not seg.on.any()
    seg_p, _, frames_p = pseudo_game(net, "p", 12, 5, lambda h, b: None, "m", 5, plan=True)
    assert frames == frames_p and seg.track is not None and seg.track.seq == seg_p.track.seq and len(seg.track.seq) > 0
    assert seg.track.first_made() == seg_p.track.first_made()
    assert all(t is not None and any(abs(t - fr / 60.0) < 1e-9 for fr in frames) for t in seg.track.first_made().values())
    assert sum(len(b["reward"]) for _, b in out) == 12
    # no plan, a MadeCount put in after install: the record stops (track None, counted), the tape goes on
    out = []
    seg = S.Segmenter(4, lambda h, b: out.append(S.decode(b)), "unused.pt", {}, meta={"ep": "y", "v": 0, "md5": "m", "cfg_md5": "c",
                                                                                     "pseudo_on": np.ones(3, bool)})
    seg.rec, seg.books, seg.memory = TI.FakeRec([TS._dec(rng, 4) for _ in range(2)]), True, False
    pol = PolZ(net, plan=False)
    seg.install(pol)
    assert seg.track is not None and pol.made is seg.track and seg.tg is None
    pol.made = MadeCount()
    for j in range(2):
        pol._state0, pol.state = pol.state, object()
        seg.row(None, {"trace": None, "lp": 0.0, "f": 60 * (j + 1), "reward": 0.0}, pol, None)
    seg.end(-1.0, cut=False, result={"won": False})
    assert seg.broken is None and seg.track is None and seg.stats["track_lost"] == 1 and len(out) == 1 and out[0][1]["reward"][-1] == -1.0
    # a MadeCount put in after install: the tape breaks loudly
    seg = S.Segmenter(4, lambda h, b: None, "unused.pt", {}, meta={"ep": "x", "v": 0, "md5": "m", "cfg_md5": "c", "pseudo_on": np.ones(3, bool)})
    seg.rec, seg.books, seg.memory = TI.FakeRec([TS._dec(rng, 4)]), True, False
    pol = PolZ(net)
    seg.install(pol)
    pol.made = MadeCount()
    seg.row(None, {"trace": None, "lp": 0.0, "f": 60, "reward": 0.0}, pol, None)
    assert seg.broken and "PlanTrack" in seg.broken


# ---------------------------------------------------------------- (f)
def test_f_learner_pseudo_streams():
    tmp = tempfile.mkdtemp(prefix="rl_pseudo_")
    old_lock = os.environ.get("WARROOM_LEARNER_LOCK")
    os.environ["WARROOM_LEARNER_LOCK"] = os.path.join(tmp, "gpu_train.lock")      # never the PC's real learner lock
    try:
        w, _, _ = TI._net(1)
        model = os.path.join(tmp, "model.pt")
        torch.save(w, model)
        md5 = IM.content_md5(w["state"], w["value"])
        net = _stub_net()
        blobs = []
        for i, (n, end) in enumerate(((23, ("won", 1.0)), (17, ("lost", -1.0)), (12, ("cut", 0.0)))):
            pseudo_game(net, f"g{i}", n, 5, lambda h, b: blobs.append(b), md5, 50 + i, end=end)
        a = TI._learner_args(tmp, ["h1"], model)
        L = IM.Learner(a, stream_argv_of=lambda h: None, bc_argv_of=lambda h, cmd: None, log=lambda *x: None)
        seq = iter(range(1, 10 ** 6))

        def segs_of(edit=None):
            out = []
            for b in blobs:
                h, body = S.decode(b)
                if edit is not None:
                    edit(h, body)
                s = L.screen(IM.Raw("h1", next(seq), S.encode(h, body), 0.0))
                assert s is not None, L.first_err
                out.append(s)
            return out

        def step(segs):
            c0 = dict(L.c)
            mbs = [IM.build_mb(segs[i:i + 4], L.dev, L.net.d, a, a.enc_mb) for i in range(0, len(segs), 4)]
            r = L.train(segs, mbs, None)
            return r, {k: L.c[k] - c0.get(k, 0) for k in L.c if k.startswith("sum_")}

        # screen: the Segmenter's segments pass; a wrong shape or a NaN does not
        segs = segs_of()
        assert len(segs) == len(blobs) and sum(s.n for s in segs) == 23 + 17 + 12
        for bad, why in ((lambda h, b: b.update(pseudo=b["pseudo"][:, :2]), "rejected_shape"),
                         (lambda h, b: b["pseudo"].__setitem__((0, 1), np.nan), "rejected_pseudo_nonfinite")):
            h, body = S.decode(blobs[0])
            bad(h, body)
            assert L.screen(IM.Raw("h1", next(seq), S.encode(h, body), 0.0)) is None and L.c[why] == 1
        # every stream fed the win-loss rewards, every critic the win-loss critic's weights: each stream's terms are the win-loss ones
        for k in range(PR.N_STREAMS):
            L.pvalue[k].load_state_dict(L.value.state_dict())

        def as_win(h, body):
            body["pseudo"] = np.repeat(np.asarray(body["reward"], np.float32)[:, None], PR.N_STREAMS, 1)
            h["pseudo_on"] = [1] * PR.N_STREAMS
        _, d = step(segs_of(as_win))
        for name in PR.STREAMS:
            for mine, win in ((f"sum_pg_{name}", "sum_pg"), (f"sum_v_loss_{name}", "sum_v_loss"), (f"sum_adv2_{name}", "sum_adv2_win"),
                              (f"sum_V_{name}", "sum_V"), (f"sum_r_{name}", "sum_reward")):
                assert abs(d[mine] - d[win]) <= 1e-6 * max(1.0, abs(d[win])), (mine, d[mine], d[win])
            assert d[f"sum_n_{name}"] == 52
        assert all(np.isfinite(v) for v in d.values())
        # off everywhere: no pseudo term at all
        off = lambda h, body: h.update(pseudo_on=[0] * PR.N_STREAMS)
        r_off, d = step(segs_of(off))
        assert all(v == 0 for k, v in d.items() if k.startswith(("sum_pg_", "sum_v_loss_", "sum_n_", "sum_r_", "sum_V_"))), d
        # on, weight 0, the critics' losses only: the policy's gradient is the one without pseudo-rewards (they read a detached core)
        L.pw = np.zeros(PR.N_STREAMS)
        r_crit, d = step(segs_of())
        assert abs(r_crit["grad_p"] - r_off["grad_p"]) <= 1e-6 * r_off["grad_p"], (r_crit["grad_p"], r_off["grad_p"])
        assert abs(r_crit["grad_v"] - r_off["grad_v"]) <= 1e-6 * r_off["grad_v"]
        assert all(d[f"sum_v_loss_{n}"] > 0 for n in PR.STREAMS)
        # on, the published weights: the policy's gradient changes
        L.pw = np.asarray(PR.W_PG)
        r_on, d = step(segs_of())
        assert abs(r_on["grad_p"] - r_off["grad_p"]) > 1e-4 * r_off["grad_p"], (r_on["grad_p"], r_off["grad_p"])
        ps = L.pseudo_summary()
        assert all(np.isfinite(ps[n]["adv_rms"]) and ps[n]["on_share"] > 0 for n in PR.STREAMS), ps
        assert L.c["skipped_nonfinite"] == 0
        L.lock.release()
    finally:
        if old_lock is None:
            os.environ.pop("WARROOM_LEARNER_LOCK", None)
        else:
            os.environ["WARROOM_LEARNER_LOCK"] = old_lock
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    for k, fn in sorted(globals().items()):
        if k.startswith("test_") and callable(fn):
            t0 = time.time()
            fn()
            print("PASS", k, f"{time.time() - t0:.1f}s")
