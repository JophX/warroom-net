"""Wald's sequential probability ratio test on a win rate, for the early-stopping gate (`v7_gate --sprt`), in the Fishtest form:
a time-out counts as a loss.

H0: win rate p = p0 = baseline (no better)   H1: p = p1 = baseline + delta (default 0.15).  No clamping.
LLR = W ln(p1/p0) + (N - W) ln((1-p1)/(1-p0)); stop at LLR >= ln((1-beta)/alpha) (accept H1 = PASS) or LLR <= ln(beta/(1-alpha)) (accept H0 = FAIL)."""
from __future__ import annotations

import math

DELTA = 0.15


def hypotheses(baseline: float, delta: float = DELTA) -> tuple[float, float]:
    if not 0 < baseline < baseline + delta < 1:
        raise ValueError(f"baseline {baseline} and delta {delta} need 0 < baseline < baseline + delta < 1")
    return baseline, baseline + delta


def bounds(alpha: float = 0.1, beta: float = 0.1) -> tuple[float, float]:
    return math.log(beta / (1 - alpha)), math.log((1 - beta) / alpha)


def llr(wins: int, n: int, p0: float, p1: float) -> float:
    return wins * math.log(p1 / p0) + (n - wins) * math.log((1 - p1) / (1 - p0))


def decide(wins: int, n: int, p0: float, p1: float, alpha: float = 0.1, beta: float = 0.1) -> str | None:
    """'H1' (accept: pass), 'H0' (reject: fail) or None (go on)."""
    lo, hi = bounds(alpha, beta)
    x = llr(wins, n, p0, p1)
    return "H1" if x >= hi else "H0" if x <= lo else None


class Sprt:
    def __init__(self, baseline: float, delta: float = DELTA, alpha: float = 0.1, beta: float = 0.1, cap: int = 60, min_games: int = 12):
        self.baseline, self.alpha, self.beta, self.cap, self.min_games = baseline, alpha, beta, cap, min_games
        self.p0, self.p1 = hypotheses(baseline, delta)
        self.w = self.l = self.t = 0          # wins, losses (decided), time-outs (= losses)
        self.decision = None

    @property
    def n(self) -> int:
        return self.w + self.l + self.t

    @property
    def llr(self) -> float:
        return llr(self.w, self.n, self.p0, self.p1)

    def add(self, won) -> str | None:
        """won: True, False, or None (no winner = time-out = loss).  Returns the decision once there is one (the games after it are ignored)."""
        if self.decision:
            return self.decision
        if won is True:
            self.w += 1
        elif won is False:
            self.l += 1
        else:
            self.t += 1
        # no PASS/FAIL before min_games valid games: outcomes on fixed seeds are correlated, so a few early games must not decide
        self.decision = decide(self.w, self.n, self.p0, self.p1, self.alpha, self.beta) if self.n >= self.min_games else None
        return self.decision

    def verdict(self) -> str:
        if self.decision == "H1":
            return "PASS (H1 accepted)"
        if self.decision == "H0":
            return "FAIL (H0 accepted)"
        return f"INCONCLUSIVE at the {self.n}-game cap (LLR {self.llr:+.2f}, leaning {'pass' if self.llr > sum(bounds(self.alpha, self.beta)) / 2 else 'fail'})"

    def line(self) -> str:
        lo, hi = bounds(self.alpha, self.beta)
        return (f"SPRT {self.verdict()}: W/L/T {self.w}/{self.l}/{self.t} of {self.n}, LLR {self.llr:+.2f} in [{lo:+.2f}, {hi:+.2f}], "
                f"H0 p={self.p0:.2f} vs H1 p={self.p1:.2f}")
