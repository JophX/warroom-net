"""(v7, 4 Nov, DESIGN_NOTES 4 Nov (C)) Play's tail cut (imitate.tail_cut: min_p, Nguyen et al. 2024; top_p, Holtzman et al.
2020) and its held-out measure (tail_removed, _evaluate "tail_*"):
  - off by default (Policy min_p 0, top_p 1), and off leaves the logits and the draws exactly as before;
  - the same rule in tail_cut and tail_removed; the favourite is never cut; min_p 1 is greedy (overfit_replay's use);
  - a draw with a cut is the softmax over the kept entries (the old min_p code's distribution);
  - a Policy subclass that scores the uncut softmax (online.Scored, gpu_learner.Recorder) refuses a cut;
  - _evaluate reports each head's NLL, the order-type and END rates and the tail counts (real e1x game; skipped without).
Run: python tests/test_tail_cut_4nov.py (or pytest)."""
import inspect
import os
import sys
import tempfile

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import imitate as I  # noqa: E402

torch.set_num_threads(1)
NT, NU = I.vocab_sizes()
X_E1X = os.environ.get("WARROOM_X_E1X", r"C:\WarRoomBot\data\x_stage23_e1x\out")
GAME = "3939234_1"
T = I.TAIL_TEMP
NEG = -1e4


def _logits(rows=500, n=41, seed=0, masked=0.3):
    """Random logits with a play-style mask (-1e4) on ~30% of the entries, the favourite never masked; and a label per row
    among the unmasked entries."""
    g = torch.Generator().manual_seed(seed)
    lg = torch.randn(rows, n, generator=g, dtype=torch.float32) * 2.5         # (play's logits are float32)
    m = torch.rand(rows, n, generator=g, dtype=torch.float32) < masked
    m[torch.arange(rows), lg.argmax(1)] = False
    lab = torch.multinomial((~m).float(), 1, generator=g).squeeze(1)
    return lg.masked_fill(m, NEG), m, lab


def _cut(kind, v):
    return dict(min_p=v, top_p=1.0) if kind == "minp" else dict(min_p=0.0, top_p=v)


def _bare_policy(min_p=0.0, top_p=1.0, seed=7):
    """Policy._sample's state only (temp, cut, generator): the draw rule without a model."""
    p = object.__new__(I.Policy)
    p.temp, p.min_p, p.top_p = T, min_p, top_p
    p.gen = torch.Generator().manual_seed(seed)
    return p


def test_off_is_identity():
    lg, _, _ = _logits()
    assert I.tail_cut(lg, T) is lg
    assert I.tail_cut(lg, T, 0.0, 1.0) is lg
    sig = inspect.signature(I.Policy.__init__).parameters
    assert sig["min_p"].default == 0.0 and sig["top_p"].default == 1.0          # the decided default: off


def test_cut_matches_tail_removed_and_keeps_the_favourite():
    lg, m, lab = _logits()
    rem = I.tail_removed(lg, lab, T)
    assert set(rem) == {f"{k}{v:g}" for k, v in I.TAIL_GRID}
    rows = torch.arange(len(lab))
    p = torch.softmax(lg / T, -1)
    for kind, v in I.TAIL_GRID:
        c = I.tail_cut(lg, T, **_cut(kind, v))
        cut = (c == NEG) & ~m
        assert int(cut[rows, lab].sum()) == rem[f"{kind}{v:g}"], (kind, v)
        assert not cut[rows, lg.argmax(1)].any(), (kind, v)
        assert bool(((c != NEG).sum(1) >= 1).all())
        assert bool((c[~cut & ~m] == lg[~cut & ~m]).all())                          # kept entries unchanged
        kept = (~cut & ~m).float()
        if kind == "minp":
            assert bool((cut == ((p < v * p.amax(1, keepdim=True)) & ~m)).all())
        else:       # the nucleus: the kept mass reaches top_p, and without its least likely entry it would not
            km = (p * kept).sum(1)
            least = (p.masked_fill(kept == 0, 2.0)).amin(1)
            assert bool((km >= v - 1e-6).all()) and bool((km - least < v + 1e-6).all()), (kind, v)


def test_draw_with_a_cut_is_the_kept_softmax():
    lg, _, _ = _logits(rows=200)
    for kind, v in I.TAIL_GRID:
        q = torch.softmax(I.tail_cut(lg, T, **_cut(kind, v)) / T, -1)
        p = torch.softmax(lg / T, -1)
        keep = I.tail_cut(lg, T, **_cut(kind, v)) != NEG
        want = p * keep / (p * keep).sum(1, keepdim=True)
        assert torch.allclose(q, want, atol=1e-6), (kind, v)
    # the old min_p code (p zeroed under min_p x max, multinomial on the rest): the same distribution
    old = torch.softmax(lg / T, -1)
    old = old.masked_fill(old < 0.05 * old.amax(1, keepdim=True), 0)
    assert torch.allclose(torch.softmax(I.tail_cut(lg, T, 0.05) / T, -1), old / old.sum(1, keepdim=True), atol=1e-6)


def test_default_draws_are_the_old_code():
    lg, _, _ = _logits(rows=300)
    pol = _bare_policy()
    g = torch.Generator().manual_seed(7)
    new = [pol._sample(lg[i]) for i in range(len(lg))]
    old = [int(torch.multinomial(torch.softmax(lg[i].float() / T, -1), 1, generator=g)) for i in range(len(lg))]
    assert new == old
    pol2, g2 = _bare_policy(), torch.Generator().manual_seed(7)          # an explicit temperature as the delay head's
    assert [pol2._sample(lg[i], 1.3) for i in range(50)] == \
        [int(torch.multinomial(torch.softmax(lg[i].float() / 1.3, -1), 1, generator=g2)) for i in range(50)]


def test_min_p_one_is_greedy():
    lg, _, _ = _logits(rows=300)
    pol = _bare_policy(min_p=1.0)
    assert [pol._sample(lg[i]) for i in range(len(lg))] == lg.argmax(1).tolist()


def _tiny_model(tmp):
    torch.manual_seed(0)
    cfg = {"n_tmpl": NT, "n_upg": NU, "d": 32, "layers": 1, "heads": 4, "pointer": True, "v2": True}
    p = os.path.join(tmp, "tiny.pt")
    torch.save({"cfg": cfg, "state": I.Net(**cfg).state_dict()}, p)
    return p


def test_scoring_subclasses_refuse_a_cut():
    from bot import gpu_learner as G
    from bot import online as O
    assert O.Scored._sample is not I.Policy._sample and G.Recorder._sample is not I.Policy._sample
    flags = dict(device="cpu", upgrade_mask=False, power_lock=False, button_rules=False, legal_menu=False)
    with tempfile.TemporaryDirectory() as tmp:
        p = _tiny_model(tmp)
        for kw in (dict(min_p=0.05), dict(top_p=0.95)):
            assert I.Policy(p, **kw, **flags).min_p == kw.get("min_p", 0.0)   # play itself may cut
            for cls in (O.Scored, G.Recorder):
                try:
                    cls(p, **kw, **flags)
                except ValueError as e:
                    assert "DESIGN_NOTES" in str(e)
                else:
                    raise AssertionError(f"{cls.__name__} accepted {kw}")
        s = O.Scored(p, **flags)                                               # off: as before
        assert (s.min_p, s.top_p) == (0.0, 1.0)
        for bad in (dict(min_p=1.5), dict(min_p=-0.1), dict(top_p=0.0), dict(top_p=1.2)):
            try:
                I.Policy(p, **bad, **flags)
            except ValueError:
                continue
            raise AssertionError(f"accepted {bad}")


def test_evaluate_reports_nll_rates_and_tails():
    f = os.path.join(X_E1X, GAME + ".npz")
    if not os.path.isfile(f):
        print("  (skipped: no e1x data)")
        return
    saved = (I.HIST_KEPT, I.PLAN_RULE, I.REFUSED_UPGRADES, I.VIEW_MASK, I.BTN, I._INDEX)
    try:
        I.set_data_flags({})
        if I._INDEX is None:
            I._INDEX = {}
        data = I.Data(X_E1X, "cpu", files=[f], split="val", maps=[], players=[])
    finally:
        I.HIST_KEPT, I.PLAN_RULE, I.REFUSED_UPGRADES, I.VIEW_MASK, I.BTN, I._INDEX = saved
    torch.manual_seed(0)
    net = I.Net(n_tmpl=NT, n_upg=NU, d=32, layers=1, heads=4, pointer=True, v2=True)
    ev = I.evaluate(net, data)
    for k in ("nll_type", "nll_delay", "nll_tmpl", "nll_units", "nll_stop", "nll_target", "nll_loc", "nll_sub", "nll_arg",
              "rate_pred_END", "rate_label_END", "rate_pred_move", "rate_label_move"):
        assert k in ev, (k, sorted(ev))
    for head in ("type", "tmpl", "loc"):
        for kind, v in I.TAIL_GRID:
            assert 0.0 <= ev[f"tail_{head}_{kind}{v:g}"] <= 1.0
    assert all(ev[k] > 0 and ev[k] < 50 for k in ev if k.startswith("nll_"))
    pred = sum(v for k, v in ev.items() if k.startswith("rate_pred_") and k != "rate_pred_END")
    lab = sum(v for k, v in ev.items() if k.startswith("rate_label_") and k != "rate_label_END")
    assert abs(pred - 1) < 1e-4 and abs(lab - 1) < 1e-9, (pred, lab)
    assert 0 < ev["rate_label_END"] < 1
    print(f"  {GAME}: {len(data.val_idx)} decisions; nll type {ev['nll_type']:.2f} units {ev['nll_units']:.2f} stop "
          f"{ev['nll_stop']:.2f}; END rate model {ev['rate_pred_END']:.3f} players {ev['rate_label_END']:.3f}")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
