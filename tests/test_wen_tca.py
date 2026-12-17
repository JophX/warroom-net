"""(5 Nov) Wen et al. 2020's target-conditioned adversary (bot/wen_tca.py): the loss math, the copycat leak removed on a
synthetic case, and the hook into v7's trainer on the real model and data (skipped when they are absent)."""
import json
import os
import sys

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import wen_tca as W  # noqa: E402


BINS = [0, 2, 4, 6, 8, 10, 12, 15, 18, 21, 25, 30, 36, 45, 60, 75, 90, 120, 150, 180, 240, 300, 420, 600]


def _toy_batch(n, n_types, n_items, g):
    return {"type": torch.randint(0, n_types, (n,), generator=g), "tmpl": torch.full((n,), -1, dtype=torch.long),
            "arg": torch.full((n,), -1, dtype=torch.long), "prev_type_true": torch.randint(0, n_types + 1, (n,), generator=g),
            "prev_item": torch.randint(0, n_items, (n,), generator=g), "delay": torch.randint(0, 700, (n,), generator=g),
            "gap": torch.randint(0, 601, (n,), generator=g).float(), "gap_true": torch.randint(0, 601, (n,), generator=g).float()}


def test_action_item_ranges():
    tt, ut = torch.tensor([3, 4]), torch.tensor([7])
    typ = torch.tensor([3, 4, 7, 1, 1, 5, 3])
    tmpl = torch.tensor([10, 0, 2, -1, -1, -1, -1])
    arg = torch.tensor([-1, -1, -1, 4, -1, 0, -1])
    it = W.action_item(typ, tmpl, arg, n_tmpl=20, n_upg=5, template_types=tt, upgrade_types=ut)
    # template rows 1 + tmpl; upgrade rows 1 + n_tmpl + upg; arg rows 1 + n_tmpl + n_upg + arg; none 0 (a template type without one too)
    assert it.tolist() == [11, 1, 23, 30, 0, 26, 0]


def test_prev_rows_follow_each_files_kept_rows():
    # two files: rows 0-4 (kept 0, 2, 3) and rows 5-8 (kept 6, 8); rows not kept and a file's first kept row have none
    fr = [torch.tensor([0, 2, 3]), torch.tensor([6, 8])]
    assert W.prev_rows(fr, 9).tolist() == [-1, -1, 0, 2, -1, -1, -1, -1, 6]
    assert W.prev_rows([torch.tensor([], dtype=torch.long), torch.tensor([1])], 2).tolist() == [-1, -1]


@pytest.mark.parametrize("prev", ["type", "type+item", "type+item+delay"])
def test_gradient_reversal_identity_and_separate_D_update(prev):
    """Algorithm 1: E,F's term is -alpha w CE_D with D fixed (no gradient reaches D's parameters, and h gets exactly
    -alpha w dCE/dh); D's update is its own CE on h detached (no gradient reaches h)."""
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(1)
    d, nt, ni, alpha, w = 12, 6, 9, 0.7, 30 / 64
    tca = W.WenTCA(d, nt, ni, alpha, prev=prev, w_type=w, lr_d=1e-3, delay_bins=BINS if "delay" in prev else None)
    b = _toy_batch(40, nt, ni, g)
    h = torch.randn(40, d, requires_grad=True)
    loss_ef, logs = tca.terms(h, b)
    loss_ef.backward()
    assert all(p.grad is None for p in tca.D.parameters())               # D fixed in E,F's step
    h2 = h.detach().clone().requires_grad_(True)
    dl = "delay" in prev

    def d_ce(hh):
        o = tca.D(hh, b["type"], tca.items_of(b), tca.delay_bin(b["delay"]) if dl else None)
        c = F.cross_entropy(o[0], b["prev_type_true"]) + (F.cross_entropy(o[1], b["prev_item"]) if prev != "type" else 0.0)
        # a_{t-1}'s delay bin is the TRUE gap's (gap_true), never the (possibly blanked) gap input
        return c + (F.cross_entropy(o[2], tca.delay_bin(b["gap_true"].long())) if dl else 0.0)
    ce = d_ce(h2)
    g_h2, = torch.autograd.grad(ce, h2)                                   # (D's own .grad stays untouched)
    assert torch.allclose(h.grad, -alpha * w * g_h2, atol=1e-7, rtol=1e-5)    # the reversed gradient, scaled
    assert torch.allclose(loss_ef, -alpha * w * ce.detach())
    assert torch.allclose(logs["tca_ce_t"] + logs["tca_ce_i"] + logs["tca_ce_g"], ce.detach())
    # D's step: its own CE on h detached, the same value without noise; nothing flows back to h
    h.grad = None
    D_before = [p.detach().clone() for p in tca.D.parameters()]
    tca.backward_d(2.0)
    assert h.grad is None
    ce3 = d_ce(h.detach())
    gr = torch.autograd.grad(ce3 / 2.0, list(tca.D.parameters()))
    for p, g_ in zip(tca.D.parameters(), gr):
        assert torch.allclose(p.grad, g_, atol=1e-7, rtol=1e-5)
    tca.step()
    assert any(not torch.equal(p, q) for p, q in zip(tca.D.parameters(), D_before))   # D moved
    assert all(p.grad is None for p in tca.D.parameters())               # and its gradient was cleared


def test_noise_only_on_D_input_and_pending_accumulates():
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(2)
    d, nt, ni = 8, 5, 4
    clean = W.WenTCA(d, nt, ni, 1.0, noise=0.0)
    noisy = W.WenTCA(d, nt, ni, 1.0, noise=2.0)
    noisy.D.load_state_dict(clean.D.state_dict())
    b = _toy_batch(64, nt, ni, g)
    h = torch.randn(64, d)
    e1, l1 = clean.terms(h, b)
    e2, l2 = noisy.terms(h, b)
    assert torch.allclose(e1, e2)                                         # E,F's term reads the clean embedding
    assert not torch.allclose(l1["tca_d"], l2["tca_d"])                   # D trains on the noisy one
    # two micro-batches add up before D's backward
    clean.terms(h, b)
    assert clean.pending is not None and torch.allclose(clean.pending.detach(), 2 * l1["tca_d"])


def test_delay_bins_match_the_trainers_and_the_delay_mode_resumes():
    from bot import imitate as I
    assert I.DELAY_BINS.tolist() == BINS
    tca = W.WenTCA(8, 5, 4, 0.5, prev="type+item+delay", delay_bins=BINS)
    fr = torch.tensor([0, 1, 2, 11, 12, 59, 60, 61, 599, 600, 601, 5000, -3])
    assert torch.equal(tca.delay_bin(fr), I.delay_bin(fr))
    g = torch.Generator().manual_seed(5)
    for _ in range(3):
        tca.terms(torch.randn(32, 8), _toy_batch(32, 5, 4, g))
    two = W.WenTCA(8, 5, 4, 0.5, prev="type+item+delay", delay_bins=BINS)
    two.load_state_dict(tca.state_dict())
    assert torch.equal(two.pair_g, tca.pair_g) and tca.pair_g.sum() > 24 * 24
    with pytest.raises(ValueError):
        W.WenTCA(8, 5, 4, 0.5, prev="type+item+delay")


def test_noise_scaled_to_each_dimensions_std_and_kept_on_resume():
    torch.manual_seed(0)
    d = 6
    scale = torch.tensor([0.01, 0.1, 1.0, 3.0, 10.0, 100.0])
    h = torch.randn(4000, d) * scale + 5.0
    ab = W.WenTCA(d, 5, 4, 1.0, noise=1.5)
    sd = W.WenTCA(d, 5, 4, 1.0, noise=1.5, noise_scale="std")
    e_ab, e_sd = ab.noisy(h) - h, sd.noisy(h) - h
    assert torch.allclose(e_ab.std(0), torch.full((d,), 1.5), rtol=0.05)          # abs: the same std on every dimension
    assert torch.allclose(e_sd.std(0), 1.5 * scale, rtol=0.05)                    # std: 1.5 x each dimension's own spread
    assert torch.allclose(sd.h_var.sqrt(), scale, rtol=0.05) and sd.settings()["noise_scale"] == "std"
    two = W.WenTCA(d, 5, 4, 1.0, noise=1.5, noise_scale="std")
    two.load_state_dict(sd.state_dict())
    assert torch.equal(two.h_var, sd.h_var)
    assert torch.equal(W.WenTCA(d, 5, 4, 1.0).noisy(h), h)                        # noise 0: D reads h itself
    with pytest.raises(ValueError):
        W.WenTCA(d, 5, 4, 1.0, noise_scale="rel")


def test_state_dict_round_trip_resumes_D_its_optimiser_and_the_base_counts():
    """A resume (bot/imitate.py train_stream, ck["wen_tca"]) carries on with the same D, the same Adam moments and the same
    online base-rate counts."""
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(3)
    d, nt, ni = 8, 5, 4
    a = W.WenTCA(d, nt, ni, 0.5, prev="type+item")
    for _ in range(3):
        a.terms(torch.randn(32, d), _toy_batch(32, nt, ni, g))
        a.backward_d()
        a.step()
    b = W.WenTCA(d, nt, ni, 0.5, prev="type+item")
    b.load_state_dict(a.state_dict())
    for (k, va), (_, vb) in zip(a.D.state_dict().items(), b.D.state_dict().items()):
        assert torch.equal(va, vb), k
    assert torch.equal(a.pair, b.pair)
    sa, sb = a.opt.state_dict(), b.opt.state_dict()
    assert sa["param_groups"][0]["lr"] == sb["param_groups"][0]["lr"]
    for i in sa["state"]:
        for k in ("exp_avg", "exp_avg_sq"):
            assert torch.equal(sa["state"][i][k], sb["state"][i][k])
    hb, bb = torch.randn(16, d), _toy_batch(16, nt, ni, g)
    ea, la = a.terms(hb, bb)
    eb, lb = b.terms(hb, bb)
    assert torch.equal(ea, eb) and torch.equal(la["tca_d"], lb["tca_d"]) and torch.equal(la["tca_base_t"], lb["tca_base_t"])


K_TOY, RHO, SIG = 4, 0.5, 1.0
_W1 = torch.randn(8, 16, generator=torch.Generator().manual_seed(99))
_W2 = torch.randn(16, K_TOY, generator=torch.Generator().manual_seed(98))


def _sample(n, g):
    """The copycat case, as fresh samples (no fixed training set, so nothing is memorised): the target a is a function of the
    state x, which is observed with noise (x_obs = x + SIG noise: partial observability, so the shortcut pays on the data).
    The previous action leaks a: prev = a with probability RHO, else uniform. So prev is independent of x given a: all it
    adds is the copy."""
    x = torch.randn(n, 8, generator=g)
    a = (torch.tanh(x @ _W1) @ _W2).argmax(1)
    xo = x + SIG * torch.randn(n, 8, generator=g)
    prev = torch.where(torch.rand(n, generator=g) < RHO, a, torch.randint(0, K_TOY, (n,), generator=g))
    return xo, prev, a


def _inp(xo, prev, use_prev):
    return torch.cat([xo, F.one_hot(prev, K_TOY).float()], 1) if use_prev else xo


def _train(alpha, steps, use_prev=True, seed=0, ratio=2.0, bs=512, lr=2e-3):
    """BC-OH (use_prev) or BC-SO, with Wen et al.'s TCA when alpha > 0 (Algorithm 1: E,F step, then D step, every batch)."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(1000 + seed)
    E = nn.Sequential(nn.Linear(8 + (K_TOY if use_prev else 0), 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 16))
    Fh = nn.Linear(16, K_TOY)
    opt = torch.optim.Adam(list(E.parameters()) + list(Fh.parameters()), lr=lr)
    tca = W.WenTCA(16, K_TOY, 1, alpha, lr_d=lr * ratio, prev="type") if alpha > 0 else None
    accs = []
    for i in range(steps):
        xo, prev, a = _sample(bs, g)
        e = E(_inp(xo, prev, use_prev))
        loss = F.cross_entropy(Fh(e), a)
        if tca is not None:
            b = {"type": a, "tmpl": torch.full_like(a, -1), "arg": torch.full_like(a, -1), "prev_type_true": prev,
                 "prev_item": torch.zeros_like(a)}
            l_ef, logs = tca.terms(e, b)
            loss = loss + l_ef
            if i >= 0.9 * steps:
                accs.append(float(logs["tca_acc_t"]))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if tca is not None:
            tca.backward_d()
            tca.step()
    return E, Fh, (sum(accs) / len(accs) if accs else None)


def _probe(E, use_prev, steps=3000, bs=512):
    """Wen et al. Sec. 6.3 Q3 (Table 3): a fresh MLP trained to predict a_{t-1} from [e_t, a_t] on the frozen encoder; its
    test accuracy. (Wen et al. report test MSE; our actions are discrete.)"""
    torch.manual_seed(50)
    g = torch.Generator().manual_seed(2000)
    m = nn.Sequential(nn.Linear(16 + K_TOY, 64), nn.GELU(), nn.Linear(64, K_TOY))
    opt = torch.optim.Adam(m.parameters(), lr=2e-3)
    for i in range(steps):
        xo, prev, a = _sample(bs, g)
        with torch.no_grad():
            e = E(_inp(xo, prev, use_prev))
        loss = F.cross_entropy(m(torch.cat([e, F.one_hot(a, K_TOY).float()], 1)), prev)
        opt.zero_grad()
        loss.backward()
        opt.step()
    xo, prev, a = _sample(20000, torch.Generator().manual_seed(7))
    with torch.no_grad():
        e = E(_inp(xo, prev, use_prev))
        return float((m(torch.cat([e, F.one_hot(a, K_TOY).float()], 1)).argmax(1) == prev).float().mean())


def _bc_acc(E, Fh, use_prev):
    xo, prev, a = _sample(20000, torch.Generator().manual_seed(7))
    with torch.no_grad():
        return float((Fh(E(_inp(xo, prev, use_prev))).argmax(1) == a).float().mean())


def test_synthetic_copycat_leak_falls_to_the_base_rate():
    """The copycat case end to end. Behaviour cloning on (x_obs, prev) leaves the previous action readable from e (a fresh
    probe beats the base rate, predicting a_{t-1} from a_t alone, by about 0.3). With TCA the adversary's own accuracy falls
    to the base rate, a fresh probe's excess falls by at least 40%, and the state's information about a_t is kept (BC
    accuracy at least BC-SO's). One thread, so the run is the sweep's seed 0 on any core count.

    Measured (toy_tca2 sweep, 5 Nov, 3 seeds, alpha 1, lr_D 2 x lr_EF, no D noise, 8000 steps): D's accuracy - base
    -0.002/-0.003/-0.002; probe - base +0.094/+0.077/+0.074 (BC-OH +0.298/+0.318/+0.303); BC accuracy 0.640/0.637/0.638
    (BC-SO 0.566/0.564/0.565, BC-OH 0.694/0.693/0.693). With 4 threads seed 0 gave probe +0.138 (BC-OH +0.298). So D's
    accuracy at the base rate does NOT mean the information is gone: a fresh probe still finds a quarter to a half of it
    after 8000 steps (adversarial removal is incomplete against a post-hoc probe; the leak falls with more steps: 4000
    steps left +0.14 to +0.26). The real model's gate therefore uses a fresh probe (docs/WEN_TCA.md), never D's training
    accuracy. D noise 1.0 on this 16-d embedding drowned D (its accuracy at the base rate from the start) and removed
    nothing (probe +0.33 to +0.36); the paper uses none in Hopper."""
    base = RHO + (1 - RHO) / K_TOY                                          # argmax P(prev | a) = rho + (1 - rho) / K
    xo, prev, a = _sample(20000, torch.Generator().manual_seed(7))
    assert abs(W.base_rate_accuracy(a, prev, K_TOY, K_TOY) - base) < 0.01
    n_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        E, Fh, _ = _train(0.0, 4000, use_prev=False)
        so = _bc_acc(E, Fh, False)
        E, Fh, _ = _train(0.0, 4000)
        oh_probe, oh = _probe(E, True), _bc_acc(E, Fh, True)
        E, Fh, d_acc = _train(1.0, 8000)
        tca_probe, tca = _probe(E, True), _bc_acc(E, Fh, True)
    finally:
        torch.set_num_threads(n_threads)
    res = dict(base=base, bc_so=so, bc_oh=oh, oh_probe=oh_probe, tca_bc=tca, tca_probe=tca_probe, tca_d_acc=d_acc)
    print(res)
    assert oh_probe >= base + 0.2, res                                      # BC-OH: the previous action is in e
    assert oh >= so + 0.08, res                                             # ... and the copy pays on the data
    assert d_acc <= base + 0.02, res                                        # TCA: D's accuracy falls to the base rate
    assert tca_probe - base <= 0.6 * (oh_probe - base), res                 # a fresh probe's excess falls by >= 40%
    assert tca >= so - 0.02, res                                            # the state's information about a_t is kept


# ---------------------------------------------------------------- the real model and data (CPU), skipped when absent
CK = os.environ.get("WARROOM_TCA_PARENT", r"C:\WarRoomBot\checkpoints\v7\v7_s3w_last.pt")
E1X = os.environ.get("WARROOM_E1X", r"C:\WarRoomBot\data\x_stage1_e1x\out")


def _real():
    if not (os.path.isfile(CK) and os.path.isdir(E1X)):
        pytest.skip("parent checkpoint or data absent")
    from bot import imitate as I
    torch.manual_seed(0)
    ck = torch.load(CK, map_location="cpu", weights_only=False)
    cfg = dict(ck["cfg"])
    I.set_data_flags(cfg)
    net = I.Net(**cfg)
    net.load_state_dict(ck["state"])
    man = json.load(open(os.path.join(E1X, "DATA_MANIFEST.json")))["files"]
    nm = sorted(k for k, v in man.items() if v["split"] in ("val_game", "val_player") and (2 in v["stages"] or 3 in v["stages"]))
    nm = [n for n in nm if os.path.isfile(os.path.join(E1X, n)) and str(np.load(os.path.join(E1X, n))["side"]) == "USA"][:2]
    if len(nm) < 2:
        pytest.skip("two USA validation files absent")
    data = I.Data(E1X, "cpu", files=[os.path.join(E1X, n) for n in nm], split="val", maps=cfg.get("maps"), players=cfg.get("players"))
    return I, ck, cfg, net, data


def _batch(I, data, seed):
    st = I.Streams(data.file_rows, 4, 4, np.random.default_rng(seed), z_drop=0.0)
    idx, w, reset, zon, done = st.next()
    b = data.batch(idx.flatten())
    b["z_on"] = zon.repeat_interleave(4)
    return b, w


def test_real_data_previous_order_is_the_prev_input():
    """Data's adversary target is the order the model's own "prev" input holds (PACE_KEPT), on every kept row; items match."""
    I, ck, cfg, net, data = _real()
    rows = torch.cat([r for r in data.file_rows])
    assert torch.equal(data.t["prev_type_true"][rows], data.t["prev"][rows])
    pr = W.prev_rows(data.file_rows, data.n)
    k = rows[pr[rows] >= 0]
    p = pr[k]
    it = W.action_item(data.t["type"][p], data.t["tmpl"][p], data.t["arg"][p], net.n_tmpl, net.n_upg,
                       torch.tensor(sorted(I.TEMPLATE | {I.OT["cancel_unit"]})), torch.tensor([I.OT["queue_upgrade"], I.OT["cancel_upgrade"]]))
    assert torch.equal(data.t["prev_item"][k], it)
    assert (data.t["prev_item"][rows] > 0).float().mean() > 0.1                       # production / power rows carry items
    qu = data.t["prev_type_true"][rows] == I.OT["queue_unit"]
    assert (data.t["prev_item"][rows][qu] > 0).all()                                 # a queue_unit's item is its template


@pytest.mark.parametrize("prev", ["type+item", "type+item+delay"])
def test_real_net_hook_adds_exactly_the_reversed_term_and_keeps_the_state_dict(prev):
    I, ck, cfg, net, data = _real()
    I.TYPE_W = None
    net.train()
    tca = W.WenTCA.from_net(net, 0.5, w_type=I.RECIPE_W["type"] / I.RECIPE_SUM, prev=prev)
    b, w = _batch(I, data, 0)
    torch.manual_seed(3)
    l0, logs0, _ = I.seq_losses(net, dict(b), 4, 4, None, w)
    torch.manual_seed(3)
    l1, logs1, _ = I.seq_losses(net, dict(b), 4, 4, None, w, tca=tca)
    adv = logs1["tca_ce_t"] + logs1["tca_ce_i"] + logs1["tca_ce_g"]
    assert torch.isfinite(l1) and float(adv) > 0
    assert (float(logs1["tca_ce_g"]) > 0) == (prev == "type+item+delay")
    assert torch.allclose(l1 - l0, -0.5 * tca.w_type * adv, atol=1e-5)               # only the adversary's term is added
    for k_ in logs0:
        assert torch.allclose(logs0[k_], logs1[k_]), k_                               # v7's own losses unchanged
    net.zero_grad()
    l1.backward()
    tca.backward_d(1.0)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in tca.D.parameters())
    # the reversed gradient reaches the encoder (trunk, memory) but not the heads: it enters through h only
    assert net.lstm.weight_ih_l0.grad is not None and net.core[0].weight.grad.abs().sum() > 0
    g_type_head = net.type_head[0].weight.grad.clone()
    net.zero_grad()
    l0b, _, _ = I.seq_losses(net, dict(b), 4, 4, None, w)
    l0b.backward()
    assert torch.allclose(g_type_head, net.type_head[0].weight.grad, atol=1e-6)    # the heads' gradient is BC's alone
    assert set(net.state_dict()) == set(ck["state"])                                # no new tensor in the Net: play loads it
    tca.step()
    sd = tca.state_dict()
    assert set(sd) == {"settings", "D", "opt", "pair", "h_var", "pair_g"} and sd["settings"]["alpha"] == 0.5


def test_saved_cfg_has_no_hist_split_keys_when_off():
    """A trainer cfg without hist_split keys loads in the gate and RL trees (whose Net has no hist_split argument)."""
    src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bot", "imitate.py"), encoding="utf-8").read()
    i = src.index('cfg = {"n_tmpl": nt, "n_upg": nu,')
    j = src.index("if args.init:     # (3 Nov) a stage warm-started", i)
    assert '"hist_split"' not in src[i:src.index("if net.hist_split:", i)]
    assert 'cfg["hist_split"], cfg["hist_split_enc"] = True, net.hist_split_enc' in src[i:j]
