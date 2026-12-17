import math
import pytest
from bot import sprt as S


def test_bounds_and_llr_known_values():
    lo, hi = S.bounds(0.1, 0.1)
    assert math.isclose(hi, math.log(9)) and math.isclose(lo, -math.log(9))
    p0, p1 = 0.42, 0.52
    # 26 wins of 50: W ln(p1/p0) + L ln((1-p1)/(1-p0))
    assert math.isclose(S.llr(26, 50, p0, p1), 26 * math.log(52 / 42) + 24 * math.log(48 / 58))
    assert S.llr(0, 0, p0, p1) == 0


def test_hypotheses_fishtest_form():
    assert S.hypotheses(0.10) == (0.10, pytest.approx(0.25))      # H0 = baseline, H1 = baseline + 0.15, no clamping
    assert S.hypotheses(0.52, 0.10) == (0.52, pytest.approx(0.62))
    with pytest.raises(ValueError):
        S.hypotheses(0.0)
    with pytest.raises(ValueError):
        S.hypotheses(0.9)


def test_known_sequences_baseline_010():
    # LLR per win = ln(0.25/0.10) = 0.9163, per non-win = ln(0.75/0.90) = -0.1823; bounds +-ln 9 = +-2.1972
    s = S.Sprt(0.10, min_games=1)
    for _ in range(60):
        if s.add(False):
            break
    assert s.decision == "H0" and s.n == 13            # 13 non-wins: -2.37 (12: -2.19 > -2.1972? no: -2.188, so 13)
    s2 = S.Sprt(0.10, min_games=1)
    n = 0
    for _ in range(60):
        n += 1
        if s2.add(True):
            break
    assert s2.decision == "H1" and n == 3              # 3 straight wins: +2.75 (2: +1.83)
    s3 = S.Sprt(0.10)
    for i in range(60):
        s3.add(i % 6 == 0)                             # 1/6 wins, between 0.10 and 0.25
    assert s3.decision is None and "INCONCLUSIVE" in s3.verdict()
    assert math.isclose(S.llr(1, 4, 0.10, 0.25), math.log(2.5) + 3 * math.log(0.75 / 0.9))


def test_timeout_is_a_loss():
    a, b = S.Sprt(0.10), S.Sprt(0.10)
    for _ in range(10):
        a.add(None); b.add(False)
    assert a.llr == b.llr and a.t == 10 and a.l == 0


def test_inconclusive_at_cap_and_ignore_after_decision():
    s = S.Sprt(0.10)
    for i in range(60):
        s.add(i % 6 == 0)                              # 1/6 wins: between p0 and p1
    assert s.decision is None and "INCONCLUSIVE" in s.verdict()
    d = S.Sprt(0.10)
    while not d.add(False):
        pass
    w, n = d.w, d.n
    d.add(True)
    assert (d.w, d.n) == (w, n) and "FAIL" in d.line()


def test_alpha_beta_change_bounds():
    assert S.bounds(0.05, 0.05)[1] > S.bounds(0.1, 0.1)[1]


def test_min_games_blocks_early_decision():
    s = S.Sprt(0.10)                       # default min_games 12: 3 straight wins (LLR +2.75) would decide, but not yet
    for _ in range(3):
        assert s.add(True) is None
    assert s.decision is None and s.llr > S.bounds()[1]
    for _ in range(8):
        s.add(True)
    assert s.n == 11 and s.decision is None
    assert s.add(True) == "H1" and s.n == 12
    f = S.Sprt(0.30)                       # unguarded, 10 straight non-wins reject (LLR -2.41); guarded, the first decision is at game 12
    for _ in range(11):
        f.add(False)
    assert f.decision is None
    assert f.add(False) == "H0" and f.n == 12
    assert S.Sprt(0.30, min_games=1).add(False) is None and S.Sprt(0.10, min_games=1).n == 0
