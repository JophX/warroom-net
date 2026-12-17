"""The privileged critic's inputs (training only): both sides' ground truth from the engine's samples file, never the policy's.

An asymmetric actor-critic (Pinto et al. 2018, "Asymmetric Actor Critic for Image-Based Robot Learning"; AlphaStar's value network
also reads the opponent's observations, Vinyals et al. 2019, Methods): the policy plays from its own fogged view, the value function
that makes its advantages also sees the true state of both sides. The state is what the engine appends every 30 game seconds to
<session>.samples.jsonl (bot/adjudicate.py: cash, spent, buildings, units, unit and structure types, upgrades, power, both sides, no
fog), read by the play loop when it reads it for the adjudicator. Features are the adjudication predictor's (bot/adjudicate.py
features(): scalars of both sides, differences, 2- and 5-minute rates, the 24 most common unit and structure types per side, time,
level), standardised with that predictor's mean and std, plus its logit (P(our bot wins), a time-out counting as a loss) and a flag.

    priv = [x_1 .. x_K standardised, logit / 10 clipped to [-3, 3], 1.0]      K = len(predictor mean) (107); F = K + 2
    no sample yet (the first 30 s): zeros(F)  (the flag 0 tells the critic)

A decision's vector is the one of the latest sample at or before its own game time: no future state (tests/test_priv_critic.py).
"""
from __future__ import annotations

import math

import numpy as np

from bot import adjudicate as ADJ


def width(pred: "ADJ.Predictor") -> int:
    return len(pred.mean) + 2


def vector(trace: list, i: int, pred: "ADJ.Predictor", level: str) -> np.ndarray:
    """The critic's vector at trace[i] (samples up to i only)."""
    lv = ADJ.level_name(level)
    x = ADJ.features(trace, i, pred.vocab, lv)
    z = np.array([(v - mu) / sd if sd else 0.0 for v, mu, sd in zip(x, pred.mean, pred.std)], np.float64)
    lg = pred.b + float(np.dot(np.asarray(pred.w, np.float64), z))           # = Predictor.logit (unclipped features)
    return np.concatenate([np.clip(z, -10.0, 10.0), [max(-3.0, min(3.0, lg / 10.0)), 1.0]]).astype(np.float32)


class Tracker:
    """The play loop's side: give it each trace it reads (every 30 game s) and ask for the vector a decision at game time t may see."""

    def __init__(self, pred: "ADJ.Predictor", level: str):
        self.pred, self.level = pred, level
        self.F = width(pred)
        self.cache: list = []            # [(t of the sample, vector)] in time order
        self.n_seen = 0

    def update(self, trace: list) -> None:
        for i in range(self.n_seen, len(trace)):
            self.cache.append((float(trace[i][0]), vector(trace, i, self.pred, self.level)))
        self.n_seen = max(self.n_seen, len(trace))

    def at(self, t: float) -> np.ndarray:
        """The latest sample's vector with sample time <= t (zeros, flag 0, before the first)."""
        for ts, v in reversed(self.cache):
            if ts <= t + 1e-6:
                return v
        return np.zeros(self.F, np.float32)
