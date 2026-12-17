"""(it10 split) hist_split guard: outside the production choice a split net is bit-identical to its parent, at init AND after N
training steps. Uses the real v7_s3w_last and two pro validation games on CPU; skipped when they are absent."""
import json
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import imitate as I

CK = os.environ.get("WARROOM_SPLIT_PARENT", r"C:\WarRoomBot\checkpoints\v7\v7_s3w_last.pt")
E1X = os.environ.get("WARROOM_E1X", r"C:\WarRoomBot\data\x_stage1_e1x\out")
PROD = [I.OT[t] for t in I.PRODUCTION_TYPES]
NONPROD = [i for i in range(I.T) if i not in PROD]


def _setup(enc=False):
    if not (os.path.isfile(CK) and os.path.isdir(E1X)):
        pytest.skip("parent checkpoint or data absent")
    torch.manual_seed(0)
    ck = torch.load(CK, map_location="cpu", weights_only=False)
    cfg = dict(ck["cfg"])
    I.set_data_flags(cfg)
    parent = I.Net(**cfg).eval()
    parent.load_state_dict(ck["state"])
    cfg2 = dict(cfg, hist_split=True, hist_split_enc=enc)
    net = I.Net(**cfg2)
    new, _ = I.warm_start(net, ck["state"], cfg)
    assert all(k.split(".")[0] in I.SPLIT_TRAIN for k in new), new
    if enc:
        assert any(k.startswith("blank_trunk.") for k in net.state_dict())          # only the split's own modules are new
    man = json.load(open(os.path.join(E1X, "DATA_MANIFEST.json")))["files"]
    nm = sorted(k for k, v in man.items() if v["split"] in ("val_game", "val_player") and (2 in v["stages"] or 3 in v["stages"]))
    nm = [n for n in nm if str(np.load(os.path.join(E1X, n))["side"]) == "USA"][:2]
    data = I.Data(E1X, "cpu", files=[os.path.join(E1X, n) for n in nm], split="val", maps=cfg.get("maps"), players=cfg.get("players"))
    return parent, net, data, cfg


def _batch(data, seed):
    st = I.Streams(data.file_rows, 4, 4, np.random.default_rng(seed), z_drop=0.0)
    idx, w, reset, zon, done = st.next()
    b = data.batch(idx.flatten())
    b["z_on"] = zon.repeat_interleave(4)
    return b, w, reset


def _outputs(net, b, w, reset):
    with torch.no_grad():
        c, ents, m, xy = net.encode(b)
        c, _ = net.remember(c, 4, 4, I.reset_state(None, reset))
        k = torch.nonzero(w.flatten()).squeeze(1)
        typ = b["type"][k]
        B, L = b["valid"][k].shape
        hot = torch.zeros(B, L)
        out = net.heads(c[k], ents[k], m[k], xy[k], b["valid"][k], typ, b["tmpl"][k], hot, b.get("arg", None) if b.get("arg") is None else b["arg"][k], need_loc=False)
        return net.type_logits(c[k], b["omask"][k]).float(), out


def _check_identical(parent, net, b, w, reset):
    lp, op = _outputs(parent, b, w, reset)
    ls, os_ = _outputs(net, b, w, reset)
    om = b["omask"][torch.nonzero(w.flatten()).squeeze(1)]
    pp, ps = torch.softmax(lp.masked_fill(~om, -1e4), 1), torch.softmax(ls.masked_fill(~om, -1e4), 1)
    assert torch.allclose(pp[:, NONPROD], ps[:, NONPROD], atol=1e-6, rtol=1e-5)      # masked probabilities too (partial availability)
    assert torch.allclose(pp[:, PROD].sum(1), ps[:, PROD].sum(1), atol=1e-6, rtol=1e-5)
    # non-production: the logit differences between non-production types are the parent's exactly
    assert torch.equal(ls[:, NONPROD], lp[:, NONPROD])
    # total production mass is the parent's
    mp = torch.logsumexp(lp[:, PROD], 1)
    ms = torch.logsumexp(ls[:, PROD], 1)
    assert torch.allclose(mp[torch.isfinite(mp)], ms[torch.isfinite(mp)], atol=1e-5)
    for key in ("delay", "target", "arg", "units", "ctx_units", "ctx_angle"):
        if key in op:
            assert torch.equal(op[key], os_[key]), key
    return ls, os_, op


@pytest.mark.parametrize("enc", [False, True])
def test_identical_at_init_and_after_training_steps(enc):
    parent, net, data, cfg = _setup(enc)
    net.eval()
    b, w, reset = _batch(data, 0)
    I.TYPE_W = None
    ls0, o0, op = _check_identical(parent, net, b, w, reset)
    # trainable set: only the split's modules
    tr = sorted({n.split(".")[0] for n, p in net.named_parameters() if p.requires_grad})
    assert tr == sorted(I.SPLIT_TRAIN + (("blank_trunk",) if enc else ())), tr
    before = {n: p.detach().clone() for n, p in net.named_parameters() if not p.requires_grad}
    bt0 = {n: p.detach().clone() for n, p in net.named_parameters() if n.startswith("blank_trunk.")}
    if enc:       # the copy starts as the parent's trunk, tensor for tensor
        assert len(bt0) > 50
        sd = parent.state_dict()
        for n, v in bt0.items():
            assert torch.equal(v, sd[n[len("blank_trunk."):].replace("__", ".")]), n
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=1e-3, weight_decay=0.01)
    opt2 = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.01)          # train_local's: ALL parameters, frozen ones have no grad
    del opt
    for step in range(4):
        b2, w2, reset2 = _batch(data, step + 1)
        net.train()
        loss, logs, _ = I.seq_losses(net, b2, 4, 4, None, w2)
        assert torch.isfinite(loss), loss
        opt2.zero_grad()
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt2.step()
    net.eval()
    for n, p in net.named_parameters():
        if not p.requires_grad:
            assert torch.equal(p, before[n]), n                  # the frozen part did not move (weight decay included)
    ls, os_, _ = _check_identical(parent, net, b, w, reset)
    assert not torch.equal(ls[:, PROD], ls0[:, PROD])           # and the production side did learn
    # production heads moved, template head too
    assert not torch.equal(os_["tmpl"], op["tmpl"])
    if enc:       # the copy trained (gradient reached it) and the originals did not move (checked above)
        moved = [n for n, p in net.named_parameters() if n.startswith("blank_trunk.") and not torch.equal(p, bt0[n])]
        assert len(moved) > 0.8 * len(bt0), (len(moved), len(bt0))


def test_blank_pass_blanks_only_the_four_timing_inputs():
    parent, net, data, cfg = _setup()
    b, _, _ = _batch(data, 0)
    bb = I.blank_hist_fields(dict(b), "all")
    assert torch.equal(bb["counts"], b["counts"]) and torch.equal(bb["q_kind"], b["q_kind"])
    assert (bb["prev"] == I.T).all() and (bb["gap"] == 600).all() and (bb["since"] == 600).all() and (bb["ltype"] == I.T).all()
    assert (b["prev"] != I.T).any()                              # the real batch was not touched
