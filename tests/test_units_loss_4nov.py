"""(v7, 4 Nov) The units pointer's loss (imitate.pointer_loss, UNITS_LOSSES), on an exact toy: every order of 1 to 4 units,
weighted by its probability (the players stop after 1, 2, 3, 4 units with 0.4, 0.3, 0.2, 0.1; at each step they pick one
of two units, 0.7 / 0.3). The gradient is checked at each mode's analytic optimum, one free logit vector per step:
  - "stop" (v7): each step's CE plus a stop/continue Bernoulli NLL, divided by the batch's steps. Proper: its optimum stops
    at the players' rate h_i = P(m = i | m >= i) and keeps their 0.7 / 0.3 among the units.
  - "end_x2" (v6 --recipe) and "mean" (no --recipe): each order's steps averaged (an order of m units weighs each step
    1 / (m + 1), so a stop at step i weighs 1 / (i + 1) and the continues past it less), END doubled in "end_x2". Both
    optimums stop early (p(END) = 2S / (2S + C) and S / (S + C), S and C the stop and continue weights): the bias behind
    the bot's short unit lists (guard 1.17 units v the pros' 4.2, DESIGN_NOTES 4 Nov).
"end_x2" and "mean" are v6's code, unchanged. Run: python tests/test_units_loss_4nov.py (or pytest)."""
import itertools
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import imitate as I  # noqa: E402

D = torch.float64                          # the toy's dtype (explicit: no global default, other tests share the process)
P_M = {1: 0.4, 2: 0.3, 3: 0.2, 4: 0.1}     # the players' units per order
P_PICK = (0.7, 0.3)                        # at step i: unit 2i or 2i + 1
K = max(P_M)
L = 2 * (K + 1)                            # units; index L = END
BIG = 40.0                                 # a logit for "never" / "always" (steps 0 and K)


def toy():
    """(tgt (rows, K+1), m (rows,), kw (rows,), mask (K+1, L+1)): every order, weighted by its probability."""
    tgt, m, kw = [], [], []
    for n, pm in P_M.items():
        for picks in itertools.product((0, 1), repeat=n):
            t = [2 * i + c for i, c in enumerate(picks)] + [L] + [-100] * (K - n)
            tgt.append(t)
            m.append(n)
            w = pm
            for c in picks:
                w *= P_PICK[c]
            kw.append(w)
    mask = torch.zeros(K + 1, L + 1, dtype=torch.bool)
    for i in range(K + 1):
        mask[i, [2 * i, 2 * i + 1, L]] = True
    return torch.tensor(tgt), torch.tensor(m), torch.tensor(kw, dtype=D), mask


def weights(mode):
    """Per step i: (the stop weight S_i, the continue weight C_i) each mode gives it."""
    out = []
    for i in range(K + 1):
        if mode == "stop":                              # every step counts once (the batch's steps divide)
            s, c = P_M.get(i, 0.0), sum(p for n, p in P_M.items() if n > i)
        else:                                           # an order of n units: each step 1 / (n + 1)
            s, c = P_M.get(i, 0.0) / (i + 1), sum(p / (n + 1) for n, p in P_M.items() if n > i)
        out.append((s, c))
    return out


def optimum(mode):
    """Each step's p(END) at the mode's optimum (the toy's two-unit choice keeps 0.7 / 0.3 in every mode)."""
    ps = []
    for s, c in weights(mode):
        if mode == "end_x2":
            s = 2 * s
        ps.append(s / (s + c) if s + c > 0 else 0.0)
    return ps


def logits_at(p_end):
    th = torch.full((K + 1, L + 1), -1e4, dtype=D)
    pick = torch.tensor(P_PICK, dtype=D)
    for i, pe in enumerate(p_end):
        if pe <= 0:
            th[i, L] = -BIG
            th[i, [2 * i, 2 * i + 1]] = torch.log(pick)
        elif pe >= 1:
            th[i, L] = BIG
            th[i, [2 * i, 2 * i + 1]] = torch.log(pick)
        else:
            th[i, L] = torch.log(torch.tensor(pe, dtype=D))
            th[i, [2 * i, 2 * i + 1]] = torch.log((1 - pe) * pick)
    return th


def grad_at(mode, p_end):
    tgt, m, kw, mask = toy()
    th = logits_at(p_end).requires_grad_(True)
    lg = th.masked_fill(~mask, -1e4)[None].expand(len(tgt), -1, -1)
    loss = I.pointer_loss(lg, tgt, m, torch.ones(len(tgt), dtype=torch.bool), kw, mode)
    loss.backward()
    return th.grad.masked_fill(~mask, 0.0)


def hazard():
    return [P_M.get(i, 0.0) / sum(p for n, p in P_M.items() if n >= i) for i in range(K + 1)]


def mean_units(p_end):
    left, e = 1.0, 0.0
    for i, pe in enumerate(p_end):
        e += left * pe * i
        left *= 1 - pe
    return e


def test_stop_optimum_is_the_players_stop_rate():
    h = hazard()
    assert all(abs(a - b) < 1e-12 for a, b in zip(optimum("stop"), h)), (optimum("stop"), h)
    g = grad_at("stop", h)
    assert float(g.abs().max()) < 1e-9, g


def test_v6_losses_stop_early():
    h = hazard()
    for mode in ("end_x2", "mean"):
        po = optimum(mode)
        g = grad_at(mode, po)
        assert float(g.abs().max()) < 1e-7, (mode, g)        # the analytic optimum is the loss's (v6's code: float32)
        gh = grad_at(mode, h)
        assert all(po[i] > h[i] + 0.04 for i in range(1, K)), (mode, po, h)
        assert all(float(gh[i, L]) < -1e-3 for i in range(1, K)), (mode, gh[:, L])    # at h: more END lowers the loss
        print(f"  {mode}: p(END) {[round(x, 3) for x in po[1:K]]} v the players' {[round(x, 3) for x in h[1:K]]}; "
              f"units per order {mean_units(po):.2f} v {mean_units(h):.2f}")


def test_stop_is_divided_by_the_batch_steps():
    tgt, m, kw, mask = toy()
    th = torch.randn(K + 1, L + 1, generator=torch.Generator().manual_seed(1), dtype=D)
    lg = th.masked_fill(~mask, -1e4)[None].expand(len(tgt), -1, -1)
    sel = torch.ones(len(tgt), dtype=torch.bool)
    lp = torch.log_softmax(lg, -1)
    ok = tgt != -100
    pick = -lp.gather(2, tgt.clamp(min=0)[..., None]).squeeze(2)
    pe = lp[..., L].exp()
    stop = torch.where(tgt == L, -torch.log(pe), -torch.log1p(-pe))
    want = (((pick + stop) * ok).sum(1) * kw).sum() / ((m + 1) * kw).sum()
    got = I.pointer_loss(lg, tgt, m, sel, kw, "stop")
    assert torch.allclose(got, want, rtol=1e-10, atol=1e-12), (got, want)


def _v6(lg, tgt, m, has_units, kw, recipe):
    """v6's units loss (imitate.losses before 4 Nov), verbatim."""
    B, K1, L1 = lg.shape
    ce = F.cross_entropy(lg.reshape(-1, L1), tgt.reshape(-1), ignore_index=-100, reduction="none").view(B, K1)
    if recipe:
        ce = ce * (1.0 + (tgt == L1 - 1).float())
    per = ce.sum(1) / (m + 1).float()
    w = kw[has_units]
    return (per[has_units].float() * w).sum() / w.sum().clamp(min=1e-6)


def test_v6_modes_unchanged():
    g = torch.Generator().manual_seed(3)
    B, K1, L1 = 64, 6, 21
    lg = torch.randn(B, K1, L1, generator=g, dtype=torch.float32)
    m = torch.randint(0, K1, (B,), generator=g)
    tgt = torch.randint(0, L1 - 1, (B, K1), generator=g)
    steps = torch.arange(K1)[None]
    tgt = torch.where(steps < m[:, None], tgt, torch.where(steps == m[:, None], L1 - 1, -100))
    has = m > 0
    kw = torch.rand(B, generator=g, dtype=torch.float32) + 0.5
    for mode, recipe in (("mean", False), ("end_x2", True)):
        assert torch.equal(I.pointer_loss(lg, tgt, m, has, kw, mode), _v6(lg, tgt, m, has, kw, recipe)), mode
    try:
        I.pointer_loss(lg, tgt, m, has, kw, "x2")
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown units loss was accepted")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
