"""Privileged critics (DESIGN_NOTES, 1 Nov 19:22, section 2): value heads that read the detached core plus inputs the policy never sees.

Imported by bot/gpu_learner.py, bot/critic_gate.py and bot/test_priv.py ONLY (test_priv I2 checks that). Nothing here reaches the
policy: the heads sit on c.detach() in the learner, and obs_spec.py / imitate.py know nothing of them.

features(meta, f) -> (priv_l [n, 8], priv_p [n, 22], ok); tau_i = f_i / 60 is the engine's sample clock (frame / LOGICFRAMES_PER_SECOND).
A sample is [t, buildings, units, cash, spent] per side, pushed >= 30 s after the previous one.
"""
from __future__ import annotations

import re

import numpy as np
import torch
import torch.nn as nn

from bot.imitate import mlp

SPEC = {"v": 1, "p_l": 8, "p_p": 22}
LEVELS = ("easy", "medium", "hard")


class PrivCritic(nn.Module):
    def __init__(self, d, p, h=64):
        super().__init__()
        self.p_in = nn.Sequential(nn.Linear(p, h), nn.GELU())
        self.body = mlp(d + h, d, 1)                        # imitate.mlp (:800): Linear, GELU, Linear

    def forward(self, c, priv):
        return self.body(torch.cat([c, self.p_in(priv)], -1)).squeeze(-1)

    @torch.no_grad()
    def warm_start(self, value):            # equals V_f at init: the new input columns start at 0
        d = value[0].in_features
        self.body[0].weight.zero_(); self.body[0].weight[:, :d].copy_(value[0].weight)
        self.body[0].bias.copy_(value[0].bias); self.body[2].load_state_dict(value[2].state_dict())


def symlog(x):
    x = np.asarray(x, np.float64)
    return np.sign(x) * np.log1p(np.abs(x))


def _tau(f) -> np.ndarray:
    return np.asarray(f, np.float64) / 60.0


def _level_cols(meta: dict, tau: np.ndarray) -> np.ndarray:
    """priv_l (8): one-hot [easy, medium, hard, other] of the base level, no_cheat, oil, tau/2400, clip((max_s - tau)/2400, 0, 1)."""
    base = re.split(r"[+_]", str(meta.get("level") or ""))[0]
    out = np.zeros((len(tau), 8), np.float32)
    out[:, LEVELS.index(base) if base in LEVELS else 3] = 1.0
    ai = meta.get("ai") or {}
    out[:, 4] = 1.0 if ai.get("no_cheat") else 0.0
    out[:, 5] = 1.0 if ai.get("oil") else 0.0
    out[:, 6] = tau / 2400.0
    out[:, 7] = np.clip((float(meta.get("max_s") or 0.0) - tau) / 2400.0, 0.0, 1.0)
    return out


def _side(samples, tau: np.ndarray):
    """Each side's last sample with S.t <= tau: (valid [n], t [n], b, u, cash, spent, W, inc) arrays. Asserts S.t <= tau (I5)."""
    n = len(tau)
    z = lambda: np.zeros(n, np.float64)
    out = dict(valid=np.zeros(n, bool), t=z(), b=z(), u=z(), cash=z(), spent=z(), W=z(), inc=z())
    if not samples:
        return out
    s = np.asarray([x[:5] for x in samples], np.float64)
    ts = s[:, 0]
    W = s[:, 3] + s[:, 4]
    inc = W - W[np.maximum(np.arange(len(s)) - 2, 0)]
    j = np.searchsorted(ts, tau, side="right") - 1
    v = j >= 0
    jj = np.where(v, j, 0)
    assert bool((ts[jj][v] <= tau[v]).all()), "a privileged sample from after the decision (features must never read the future)"
    out["valid"] = v
    for key, col in (("t", ts), ("b", s[:, 1]), ("u", s[:, 2]), ("cash", s[:, 3]), ("spent", s[:, 4]), ("W", W), ("inc", inc)):
        out[key] = np.where(v, col[jj], 0.0)
    return out


def features(meta: dict, f):
    """(priv_l [n, 8] float32, priv_p [n, 22] float32, ok) for the decisions at frames f (the decisions that ran the net)."""
    tau = _tau(f)
    n = len(tau)
    pl = _level_cols(meta, tau)
    sm = meta.get("samples") or {}
    bot, foe = sm.get("bot") or [], sm.get("foe") or []
    B, F = _side(bot, tau), _side(foe, tau)
    both = B["valid"] & F["valid"]
    cols = []
    for S in (B, F):
        cols += [symlog(S["b"]), symlog(S["u"]), symlog(S["cash"] / 1000.0), symlog(S["spent"] / 1000.0), symlog(S["inc"] / 1000.0)]
    cols += [symlog(B["b"] - F["b"]), symlog(B["u"] - F["u"]), symlog((B["W"] - F["W"]) / 1000.0), np.minimum(tau - B["t"], 60.0) / 30.0]
    state = np.stack(cols, 1) if n else np.zeros((0, 14))
    state = np.where(both[:, None], state, 0.0)        # zeros before the first sample
    pp = np.concatenate([pl, state.astype(np.float32)], 1).astype(np.float32)
    ok = False
    if bot and foe and n:
        E = meta.get("length_s")
        E = float(tau[-1]) if E is None else float(E)
        ok = abs(float(bot[-1][0]) - E) <= 31.0 and abs(float(foe[-1][0]) - E) <= 31.0
    return pl, pp, bool(ok)


def bad(meta: dict, f) -> bool:
    """I5: a finished game (length_s set) with a decision after its end + 2 s: tau is then not on the sample clock."""
    ls = meta.get("length_s")
    return ls is not None and len(f) > 0 and float(_tau(f)[-1]) > float(ls) + 2.0
