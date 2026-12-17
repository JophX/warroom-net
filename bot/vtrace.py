"""V-trace targets and policy-gradient advantages (Espeholt et al. 2018, "IMPALA: Scalable Distributed Deep-RL with Importance Weighted
Actor-Learner Architectures", ICML, arXiv:1802.01561, Sec. 4), and UPGO returns (Vinyals et al. 2019, Nature 575, Methods), batched over
segments, for system 3 (docs/RL_PIPELINE.md).

Notation per segment, steps t = 0..n-1 (padded to a common length T with mask 0):
    behaviour log-prob   lmu_t = log mu(a_t | x_t)         (what the actor played with, on the tape as "played")
    target log-prob      lpi_t = log pi(a_t | x_t)         (the learner's current weights)
    reward               r_t
    discount             gamma_t                            (0 after a terminal step; gamma^(dt/decision_s) otherwise: the existing
                                                             semi-Markov discount of online.gae)
    trace decay          lam_t                              (lambda^(dt/decision_s); 1 = the paper's main case)
    values               V_t = V(x_t), and next_V_t = V(x_{t+1}): V_{t+1} inside the segment, the bootstrap V(x_n) at the last step
                         (0 is fine after a terminal step: gamma_t = 0 multiplies it), V(x_{n-1}) at a cut end (online.gae's rule)

    rho_t = min(rho_bar, pi/mu),  c_t = lam_t * min(c_bar, pi/mu)
    delta_t = rho_t (r_t + gamma_t next_V_t - V_t)
    v_t - V_t = delta_t + gamma_t c_t (v_{t+1} - V_{t+1}),   v_n = V(x_n)              (the paper's recursive form, Remark 1)
              = sum_{k>=t} (prod_{i=t}^{k-1} gamma_i c_i) delta_k                       (eq. 1, with per-step discounts)
    pg_adv_t = min(pg_rho_bar, pi/mu) (r_t + gamma_t v_{t+1} - V_t),  v_{t+1} = next_V_t + (v_{t+1} - V_{t+1})   (Sec. 4.2)

On-policy (pi = mu) the targets are the TD(lambda) / GAE lambda-returns of online.gae (tests/test_vtrace.py checks it on its own numbers).
Everything here is a constant for the loss: inputs are detached, outputs carry no graph.
"""
from __future__ import annotations

import torch


def _f64(x) -> torch.Tensor:
    return torch.as_tensor(x).detach().double()


@torch.no_grad()
def vtrace(lmu, lpi, rewards, discounts, lambdas, values, next_values, mask, rho_bar: float = 1.0, c_bar: float = 1.0,
           pg_rho_bar: float = 1.0) -> dict:
    """All inputs [B, T] (mask 1 on real steps, 0 on padding after a segment's last step). float64 inside, returned as float32:
    {"vs": v_t, "pg_adv": the PG advantage, "rho": clipped rho_t, "c": c_t, "log_rho": log pi/mu} (0 on padded steps)."""
    m = _f64(mask)
    lmu, lpi, r, g, lam, V, nV = (_f64(x) * m for x in (lmu, lpi, rewards, discounts, lambdas, values, next_values))
    log_rho = (lpi - lmu) * m
    ratio = torch.exp(log_rho)
    rho = torch.clamp(ratio, max=rho_bar) * m
    c = lam * torch.clamp(ratio, max=c_bar) * m
    delta = rho * (r + g * nV - V)
    B, T = delta.shape
    acc = torch.zeros(B, dtype=torch.float64, device=delta.device)
    vs_minus_v = torch.zeros_like(delta)
    for t in range(T - 1, -1, -1):                 # a padded step has delta 0, g 0, c 0: the last real step sees acc 0 = v_n - V(x_n)
        acc = delta[:, t] + g[:, t] * c[:, t] * acc
        vs_minus_v[:, t] = acc
    vs = (V + vs_minus_v) * m
    nxt = torch.cat([vs_minus_v[:, 1:], torch.zeros(B, 1, dtype=torch.float64, device=delta.device)], 1)   # v_{t+1} - V(x_{t+1})
    pg_rho = torch.clamp(ratio, max=pg_rho_bar) * m
    pg_adv = pg_rho * (r + g * (nV + nxt) - V)
    f = lambda x: x.float()
    return {"vs": f(vs), "pg_adv": f(pg_adv), "rho": f(rho), "c": f(c), "log_rho": f(log_rho)}


@torch.no_grad()
def upgo_returns(rewards, discounts, values, next_values, mask) -> torch.Tensor:
    """UPGO's G^U (AlphaStar, Methods; the recursion of online.upgo, per segment):
        G_t = r_t + gamma_t * (G_{t+1} if q_{t+1} >= V_{t+1} else V_{t+1}),  q_t = r_t + gamma_t next_V_t,
        and at a segment's last real step G = q (the bootstrap next_V there).
    [B, T] in, [B, T] float32 out (0 on padding). The advantage is rho_t (G_t - V_t) (AlphaStar clips the ratio at 1, as V-trace)."""
    m = _f64(mask)
    r, g, V, nV = (_f64(x) * m for x in (rewards, discounts, values, next_values))
    q = r + g * nV
    B, T = r.shape
    G = torch.zeros_like(r)
    nxt_G = torch.zeros(B, dtype=torch.float64, device=r.device)
    for t in range(T - 1, -1, -1):
        last = (m[:, t] > 0) & ((m[:, t + 1] == 0) if t + 1 < T else torch.ones(B, dtype=torch.bool, device=r.device))
        if t + 1 < T:
            boot = torch.where(q[:, t + 1] >= V[:, t + 1], nxt_G, V[:, t + 1])
        else:
            boot = torch.zeros(B, dtype=torch.float64, device=r.device)
        Gt = torch.where(last, q[:, t], r[:, t] + g[:, t] * boot) * m[:, t]
        G[:, t] = Gt
        nxt_G = Gt
    return G.float()


def step_discounts(frames, gamma: float, lam: float, decision_s: float, terminal_last: bool, f_next=None, f_prev=None, time_discount=True):
    """(gamma_t, lam_t) of one segment's n steps from the decisions' frames (60 per game second), exactly as online.step_seconds +
    online.gae make them over a whole game: dt_t = (f_{t+1} - f_t)/60, the next decision being the bootstrap decision (f_next) after
    the segment's last step; at the game's last decision (f_next None) dt is the gap before it (f_prev: the decision before the
    segment's first, for a one-decision last segment). terminal_last: gamma 0 after the last step (a won, lost or timed-out game).
    time_discount False: gamma and lam per decision (online --time-discount 0)."""
    import numpy as np
    f = np.asarray(frames, np.float64)
    n = len(f)
    if n == 0:
        return np.zeros(0), np.zeros(0)
    if not time_discount:
        g = np.full(n, gamma)
        lm = np.full(n, lam)
    else:
        nxt = np.append(f[1:], np.nan if f_next is None else float(f_next))
        dt = (nxt - f) / 60.0
        if f_next is None:                               # the game's last decision: the gap before it (online.step_seconds)
            if n >= 2:
                dt[-1] = dt[-2]
            elif f_prev is not None:
                dt[-1] = (f[-1] - float(f_prev)) / 60.0
            else:
                dt[-1] = 0.0
        g = np.power(gamma, dt / decision_s)
        lm = np.power(lam, dt / decision_s)
    if terminal_last:
        g[-1] = 0.0
    return g, lm
