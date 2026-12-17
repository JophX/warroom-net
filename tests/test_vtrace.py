"""bot/vtrace.py against the paper's equations (Espeholt et al. 2018, IMPALA, Sec. 4.1 eq. 1 and Sec. 4.2) on known small cases, CPU only.

(a) A hand-computed 3-step case (numbers worked out in the comments) for v_s, the clipped rho, c and the PG advantage.
(b) eq. 1 summed directly (the sum over t of discounted products of c_i times delta_t, no recursion) on random off-policy segments, with
    per-step discounts, lambda < 1, rho_bar / c_bar / pg_rho_bar != 1, against the batched recursive implementation (padding included).
(c) On-policy (pi = mu) the V-trace targets are online.gae's lambda-returns (cut and uncut, per-decision and game-time discount).
(d) A terminal step inside a segment (gamma_t = 0) splits it into two independent episodes.
(e) UPGO returns = online.upgo on whole games (cut / uncut, dt), and the segment form with a bootstrap.
(f) step_discounts over a game cut into segments = online.step_seconds + gae's gamma^(dt/ref), lambda^(dt/ref) over the whole game.

    python tests/test_vtrace.py      (or: python -m pytest tests/test_vtrace.py)
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import vtrace as VT  # noqa: E402


def _one(lmu, lpi, r, g, lam, V, nV, **kw):
    t = lambda x: torch.tensor([x], dtype=torch.float64)
    out = VT.vtrace(t(lmu), t(lpi), t(r), t(g), t(lam), t(V), t(nV), torch.ones(1, len(r)), **kw)
    return {k: v[0].double().numpy() for k, v in out.items()}


def test_a_hand_case():
    # 3 steps, gamma 0.9 everywhere, lambda 1, rho_bar = c_bar = 1.
    # ratios pi/mu: e^{ln 2} = 2 (clipped to 1), e^{ln 0.5} = 0.5, 1.
    # V = [1, 2, 3], bootstrap V(x_3) = 4, r = [0, 1, -1]
    # delta_2 = 1   * (-1 + 0.9*4 - 3) = -0.4
    # delta_1 = 0.5 * ( 1 + 0.9*3 - 2) =  0.85
    # delta_0 = 1   * ( 0 + 0.9*2 - 1) =  0.8
    # v_2 - V_2 = -0.4
    # v_1 - V_1 = 0.85 + 0.9 * c_1 * (-0.4) = 0.85 + 0.9*0.5*(-0.4) = 0.67
    # v_0 - V_0 = 0.8 + 0.9 * c_0 * 0.67 = 0.8 + 0.9*1*0.67 = 1.403
    # v = [2.403, 2.67, 2.6]
    # pg_adv_t = rho_t (r_t + gamma v_{t+1} - V_t), v_3 = 4:
    #   t0: 1 * (0 + 0.9*2.67 - 1) = 1.403;  t1: 0.5 * (1 + 0.9*2.6 - 2) = 0.67;  t2: 1 * (-1 + 0.9*4 - 3) = -0.4
    lmu = [0.0, 0.0, -1.0]
    lpi = [math.log(2), math.log(0.5), -1.0]
    o = _one(lmu, lpi, [0, 1, -1], [0.9] * 3, [1.0] * 3, [1, 2, 3], [2, 3, 4])
    assert np.allclose(o["vs"], [2.403, 2.67, 2.6], atol=1e-6), o["vs"]
    assert np.allclose(o["rho"], [1.0, 0.5, 1.0], atol=1e-7), o["rho"]
    assert np.allclose(o["c"], [1.0, 0.5, 1.0], atol=1e-7), o["c"]
    assert np.allclose(o["pg_adv"], [1.403, 0.67, -0.4], atol=1e-6), o["pg_adv"]
    # the same with lambda 0.5: c = [0.5, 0.25, 0.5]: v_1 - V_1 = 0.85 + 0.9*0.25*(-0.4) = 0.76; v_0 - V_0 = 0.8 + 0.9*0.5*0.76 = 1.142
    o = _one(lmu, lpi, [0, 1, -1], [0.9] * 3, [0.5] * 3, [1, 2, 3], [2, 3, 4])
    assert np.allclose(o["vs"], [2.142, 2.76, 2.6], atol=1e-6), o["vs"]


def _eq1(lmu, lpi, r, g, lam, V, nV, rho_bar, c_bar, pg_rho_bar):
    """eq. 1 of the paper as written (a sum, no recursion), per-step discounts: v_s = V_s + sum_{t>=s} (prod_{i=s}^{t-1} g_i c_i) delta_t."""
    n = len(r)
    ratio = np.exp(np.asarray(lpi) - np.asarray(lmu))
    rho = np.minimum(rho_bar, ratio)
    c = np.asarray(lam) * np.minimum(c_bar, ratio)
    delta = rho * (np.asarray(r) + np.asarray(g) * np.asarray(nV) - np.asarray(V))
    vs = np.zeros(n)
    for s in range(n):
        tot, w = 0.0, 1.0
        for t in range(s, n):
            tot += w * delta[t]
            w *= g[t] * c[t]
        vs[s] = V[s] + tot
    v_next = np.append(vs[1:], np.nan)
    # v_{s+1} at the last step is the bootstrap V(x_n) = nV[-1]; inside, v_{t+1}
    v_next[-1] = nV[-1]
    pg = np.minimum(pg_rho_bar, ratio) * (np.asarray(r) + np.asarray(g) * v_next - np.asarray(V))
    return vs, pg


def test_b_eq1_direct_vs_recursive_batched():
    rng = np.random.default_rng(0)
    for case in range(40):
        B = int(rng.integers(1, 5))
        lens = [int(rng.integers(1, 9)) for _ in range(B)]
        T = max(lens)
        arr = {k: np.zeros((B, T)) for k in ("lmu", "lpi", "r", "g", "lam", "V", "nV", "m")}
        want_vs, want_pg = np.zeros((B, T)), np.zeros((B, T))
        rho_bar, c_bar, pg_rho_bar = [(1.0, 1.0, 1.0), (2.0, 1.0, 1.0), (1.0, 0.5, 3.0), (10.0, 10.0, 10.0)][case % 4]
        for b, n in enumerate(lens):
            lmu = rng.normal(-2, 1, n)
            lpi = lmu + rng.normal(0, 0.7, n)
            r = rng.normal(0, 0.3, n) * (rng.random(n) < 0.3)
            g = rng.uniform(0.8, 1.0, n)
            if rng.random() < 0.3:
                g[-1] = 0.0                      # a terminal last step
            lam = rng.uniform(0.5, 1.0, n)
            V = rng.normal(0, 1, n)
            boot = rng.normal(0, 1)
            nV = np.append(V[1:], boot)
            vs, pg = _eq1(lmu, lpi, r, g, lam, V, nV, rho_bar, c_bar, pg_rho_bar)
            for k, x in (("lmu", lmu), ("lpi", lpi), ("r", r), ("g", g), ("lam", lam), ("V", V), ("nV", nV)):
                arr[k][b, :n] = x
            arr["m"][b, :n] = 1
            # garbage in the padding must not leak into the real steps
            for k in ("lmu", "lpi", "r", "g", "lam", "V", "nV"):
                arr[k][b, n:] = rng.normal(0, 5, T - n)
            want_vs[b, :n], want_pg[b, :n] = vs, pg
        t = {k: torch.tensor(v) for k, v in arr.items()}
        o = VT.vtrace(t["lmu"], t["lpi"], t["r"], t["g"], t["lam"], t["V"], t["nV"], t["m"], rho_bar, c_bar, pg_rho_bar)
        assert np.allclose(o["vs"].double().numpy(), want_vs, atol=2e-5), (case, o["vs"], want_vs)
        assert np.allclose(o["pg_adv"].double().numpy(), want_pg, atol=2e-5), (case, o["pg_adv"], want_pg)
        assert float((o["vs"] * (1 - t["m"].float())).abs().max()) == 0.0


def test_c_on_policy_is_gae_lambda_return():
    from bot import online as O
    rng = np.random.default_rng(1)
    for case in range(16):
        n = int(rng.integers(1, 40))
        rew = np.zeros(n, np.float32)
        rew[-1] = rng.choice([-1.0, 1.0])
        val = rng.normal(0, 0.5, n).astype(np.float32)
        cut = bool(case % 2)
        if cut:
            rew[-1] = 0.0
        f = np.cumsum(rng.integers(5, 400, n))
        gamma, lam, ref = 0.999, 0.95, 20.0
        for td in (False, True):
            dt = O.step_seconds(f) if td else None
            adv = O.gae(rew, val, gamma, lam, cut, dt, ref if td else 1.0)
            g, lm = VT.step_discounts(f, gamma, lam, ref, terminal_last=not cut, f_next=None, time_discount=td)
            nV = np.append(val[1:], val[-1] if cut else 0.0)
            lp = rng.normal(-3, 1, n)
            o = _one(lp, lp, rew, g, lm, val, nV)
            assert np.allclose(o["vs"], adv + val, atol=1e-5), (case, td, o["vs"] - (adv + val))
            assert np.allclose(o["rho"], 1.0) and np.allclose(o["c"], lm)


def test_d_terminal_inside_segment_splits_episodes():
    rng = np.random.default_rng(2)
    n1, n2 = 5, 4
    lmu = rng.normal(-1, 1, n1 + n2)
    lpi = lmu + rng.normal(0, 0.5, n1 + n2)
    r = rng.normal(0, 1, n1 + n2)
    g = np.full(n1 + n2, 0.97)
    g[n1 - 1] = 0.0                                   # episode 1 ends at step n1-1
    lam = np.full(n1 + n2, 0.9)
    V = rng.normal(0, 1, n1 + n2)
    boot = 0.7
    nV = np.append(V[1:], boot)
    whole = _one(lmu, lpi, r, g, lam, V, nV)
    nV1 = np.append(V[1:n1], 123.0)                   # anything: gamma 0 there
    a = _one(lmu[:n1], lpi[:n1], r[:n1], g[:n1], lam[:n1], V[:n1], nV1)
    b = _one(lmu[n1:], lpi[n1:], r[n1:], g[n1:], lam[n1:], V[n1:], np.append(V[n1 + 1:], boot))
    assert np.allclose(whole["vs"], np.concatenate([a["vs"], b["vs"]]), atol=1e-6)
    assert np.allclose(whole["pg_adv"], np.concatenate([a["pg_adv"], b["pg_adv"]]), atol=1e-6)


def test_e_upgo():
    from bot import online as O
    rng = np.random.default_rng(3)
    for case in range(20):
        n = int(rng.integers(1, 30))
        rew = (rng.normal(0, 0.2, n) * (rng.random(n) < 0.2)).astype(np.float32)
        val = rng.normal(0, 0.5, n).astype(np.float32)
        cut = bool(case % 2)
        f = np.cumsum(rng.integers(5, 400, n))
        td = case % 3 == 0
        dt = O.step_seconds(f) if td else None
        want = O.upgo(rew, val, 0.99, cut, dt, 20.0 if td else 1.0)
        g, _ = VT.step_discounts(f, 0.99, 1.0, 20.0, terminal_last=False, f_next=None, time_discount=td)
        nV = np.append(val[1:], val[-1] if cut else 0.0)
        t = lambda x: torch.tensor([x], dtype=torch.float64)
        got = VT.upgo_returns(t(rew), t(g), t(val), t(nV), torch.ones(1, n))[0].double().numpy()
        assert np.allclose(got, want, atol=1e-5), (case, got, want)
        # B_{i+1} >= V_{i+1}: G^U is at least the one-step return everywhere (the property online.upgo's test checks)
        assert np.all(got >= rew + g * nV - 1e-5)
    # padding: two segments in one batch give each its own answer
    a = (np.array([0.0, 0.5, -1.0]), np.array([0.9, 0.9, 0.9]), np.array([0.1, 0.2, 0.3]), np.array([0.2, 0.3, 0.8]))
    b = (np.array([1.0]), np.array([0.0]), np.array([0.4]), np.array([9.0]))
    one = lambda x: VT.upgo_returns(*(torch.tensor([v]) for v in x), torch.ones(1, len(x[0])))[0].numpy()
    pad = lambda v, T: np.append(v, np.full(T - len(v), 7.0))
    both = VT.upgo_returns(*(torch.tensor(np.stack([pad(a[i], 3), pad(b[i], 3)])) for i in range(4)),
                           torch.tensor([[1, 1, 1], [1, 0, 0]], dtype=torch.float64))
    assert np.allclose(both[0].numpy(), one(a), atol=1e-6) and np.allclose(both[1, :1].numpy(), one(b), atol=1e-6)
    assert float(both[1, 1:].abs().max()) == 0.0


def test_f_step_discounts_split_equals_whole():
    from bot import online as O
    rng = np.random.default_rng(4)
    for case in range(20):
        n = int(rng.integers(2, 200))
        f = np.cumsum(rng.integers(1, 600, n))
        T = int(rng.integers(1, 70))
        terminal = bool(case % 2)
        gamma, lam, ref = 0.999, 0.95, 20.0
        dt = O.step_seconds(f)
        want_g, want_l = np.power(gamma, dt / ref), np.power(lam, dt / ref)
        if terminal:
            want_g[-1] = 0.0
        gs, ls = [], []
        for s in range(0, n, T):
            seg = f[s:s + T]
            last = s + T >= n
            g, lm = VT.step_discounts(seg, gamma, lam, ref, terminal_last=terminal and last,
                                      f_next=None if last else f[s + T], f_prev=f[s - 1] if s > 0 else None)
            gs.append(g)
            ls.append(lm)
        assert np.allclose(np.concatenate(gs), want_g, atol=1e-12), case
        assert np.allclose(np.concatenate(ls), want_l, atol=1e-12), case


if __name__ == "__main__":
    for k, fn in sorted(globals().items()):
        if k.startswith("test_") and callable(fn):
            fn()
            print("PASS", k)
