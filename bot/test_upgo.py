"""Unit tests of online.upgo (DESIGN_NOTES section 3):  python -m bot.test_upgo  (from the directory above bot/).
A hand-computed 4-step case, cut and uncut, with and without dt, and G^U >= r + g V_next everywhere (random cases)."""
import numpy as np

from bot import online as O

REW = np.array([0.0, 1.0, 0.0, 2.0])
VAL = np.array([1.0, 0.5, 3.0, 1.0])


def close(x, y):
    assert np.allclose(x, y, atol=1e-6), (x, y)


def test_hand():
    # gamma 0.5 per step.  Uncut: V after the last decision is 0.
    #   q = r + g V_next = [0.25, 2.5, 0.5, 2]
    #   G3 = q3 = 2;  q3 >= V3 (2 >= 1) -> G2 = 0 + 0.5*G3 = 1;  q2 < V2 (0.5 < 3) -> G1 = 1 + 0.5*V2 = 2.5;  q1 >= V1 -> G0 = 0.5*G1 = 1.25
    close(O.upgo(REW, VAL, 0.5), [1.25, 2.5, 1.0, 2.0])
    # cut: V after the last decision is V3 = 1.  q3 = 2.5 -> G3 = 2.5;  G2 = 0.5*2.5 = 1.25;  G1 = 2.5 (q2 = 0.5 < 3);  G0 = 1.25
    close(O.upgo(REW, VAL, 0.5, cut=True), [1.25, 2.5, 1.25, 2.5])


def test_dt():
    dt = np.array([2.0, 1.0, 0.5, 1.0])      # g = 0.25**dt = [0.0625, 0.25, 0.5, 0.25]
    # uncut: q = [0.03125, 1.75, 0.5, 2];  G3 = 2;  G2 = 0.5*2 = 1;  G1 = 1 + 0.25*3 = 1.75;  G0 = 0.0625*1.75 = 0.109375
    close(O.upgo(REW, VAL, 0.25, dt=dt, ref_s=1.0), [0.109375, 1.75, 1.0, 2.0])
    # cut: q3 = 2 + 0.25*1 = 2.25 -> G3 = 2.25;  G2 = 0.5*2.25 = 1.125;  G1 = 1.75;  G0 = 0.109375
    close(O.upgo(REW, VAL, 0.25, dt=dt, ref_s=1.0, cut=True), [0.109375, 1.75, 1.125, 2.25])
    # ref_s: dt/ref_s is what counts
    close(O.upgo(REW, VAL, 0.25, dt=dt * 20, ref_s=20.0), O.upgo(REW, VAL, 0.25, dt=dt, ref_s=1.0))


def test_edges():
    assert len(O.upgo(np.zeros(0), np.zeros(0), 0.9)) == 0
    close(O.upgo(np.array([1.0]), np.array([0.3]), 0.9), [1.0])                       # one decision: r + g*0
    close(O.upgo(np.array([1.0]), np.array([0.3]), 0.9, cut=True), [1.0 + 0.9 * 0.3])


def test_lower_bound():
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = int(rng.integers(1, 40))
        rew, val = rng.normal(size=n), rng.normal(size=n) * 2
        for cut in (False, True):
            for dt in (None, rng.uniform(0.05, 5, size=n)):
                gam = 0.9
                G = O.upgo(rew, val, gam, cut=cut, dt=dt, ref_s=0.65)
                g = np.full(n, gam) if dt is None else np.power(gam, dt / 0.65)
                vn = np.append(val[1:], val[-1] if cut else 0.0)
                lo = rew + g * vn                         # the one-step return (the TD target): G^U >= it, so A^U >= the TD error
                assert (G >= lo - 1e-5).all(), (n, cut, float((lo - G).max()))
                assert abs(G[-1] - lo[-1]) < 1e-5         # the last decision has no successor to take the max over


if __name__ == "__main__":
    test_hand()
    test_dt()
    test_edges()
    test_lower_bound()
    print("all tests passed")
