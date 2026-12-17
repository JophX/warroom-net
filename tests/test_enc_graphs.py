"""(5 Nov, perf) bot/graph_enc.py against the eager encoder, on a fixed batch of real decisions (tests/fixtures/enc_graphs/*.seg) and the v7
checkpoint (WR_ENC_MODEL, default C:/WarRoomBot/checkpoints/v7/v7_s3w_last.pt; the tests skip without it).
  test_padding_changes_nothing (CPU): the entity-row and decision padding of gpu_learner._collate (what the graphs' fixed shapes need)
    leaves the outputs of the real rows and the parameter gradients unchanged;
  test_graphs_match_eager (GPU, toy: peak about 455 MB with the 36 MB model, pool 64 MB): policy graph forward + recompute-backward and the reference graph, two shapes,
    replayed out of order and twice, against Net.encode on the same padded batch: outputs and gradients (gradients ADDED into a non-empty .grad).
The replay check |lp - played| on tapes is tools/learner_bench.py --tapes (needs a tapes file). Run: python tests/test_enc_graphs.py"""
import glob
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("WARROOM_ENC_POOL_MB", "64")
from bot import graph_enc as GE  # noqa: E402
from bot import gpu_learner as G  # noqa: E402
from bot import segment as SG  # noqa: E402

MODEL = os.environ.get("WR_ENC_MODEL", r"C:\WarRoomBot\checkpoints\v7\v7_s3w_last.pt")
FIX = os.path.join(ROOT, "tests", "fixtures", "enc_graphs")


def _encs():
    out = []
    for f in sorted(glob.glob(os.path.join(FIX, "*.seg"))):
        _h, body = SG.decode(open(f, "rb").read())
        out.append([d["enc"] for d in body["decs"]])
    return out


def _net(dev):
    ck = torch.load(MODEL, map_location="cpu", weights_only=False)
    net, _ = G._net(ck, dev)
    return net


def _loss(outs, N, n):
    """A scalar of every differentiable output's real rows (N decisions, n entity rows)."""
    c, ents, m, _xy = outs
    return c[:N].float().pow(2).sum() + ents[:N, :n].float().pow(2).sum() + m[:N].float().pow(2).sum()


def _grads(net):
    return [None if p.grad is None else p.grad.detach().clone().cpu() for p in net.parameters()]


def _maxrel(a, b):
    w = 0.0
    for x, y in zip(a, b):
        if x is None or y is None:
            assert x is None and y is None, "one side has no gradient"
            continue
        w = max(w, float((x - y).abs().max() / (y.abs().max() + 1e-8)))
    return w


def test_padding_changes_nothing():
    if not os.path.isfile(MODEL):
        print("skip: no model")
        return
    net = _net("cpu")
    encs = _encs()[0][:6]
    N, n = len(encs), max(int(e["valid"].shape[0]) for e in encs)
    res = []
    for kw in ({}, {"n_min": GE.bucket(n, GE.E_BUCKET), "N_min": GE.bucket(N, GE.N_BUCKET)}):
        b = G._collate(encs, "cpu", **kw)
        net.zero_grad(set_to_none=True)
        outs = net.encode(b)
        _loss(outs, N, n).backward()
        res.append(([o[:N].detach() for o in outs], _grads(net)))
    for a, c in zip(res[0][0], res[1][0]):
        a, c = a.float(), c.float()
        if a.dim() > 2 and a.shape[1] != c.shape[1]:
            c = c[:, :a.shape[1]]
        assert float((a - c).abs().max()) < 1e-4 * (float(a.abs().max()) + 1e-6), "outputs differ under padding"
    r = _maxrel(res[1][1], res[0][1])
    assert r < 1e-3, f"gradients differ under padding: {r:.3g}"
    print(f"padding: outputs and gradients equal (grad rel diff {r:.2g})")


def test_graphs_match_eager():
    if not (os.path.isfile(MODEL) and torch.cuda.is_available()):
        print("skip: no model or no CUDA")
        return
    dev = torch.device("cuda")
    net, ref = _net(dev), _net(dev)
    for p in ref.parameters():
        p.requires_grad_(False)
    pol = GE.EncGraphs(net, dev, True)
    rg = GE.EncGraphs(ref, dev, False, share=pol)
    e0, e1 = _encs()[0], _encs()[1]
    cases = [(e0[:5], 0), (e1[:9], 1), (e0[5:8], 2)]
    batches = []
    for encs, _ in cases:
        n = max(int(e["valid"].shape[0]) for e in encs)
        batches.append((G._collate(encs, dev, GE.bucket(n, GE.E_BUCKET), GE.bucket(len(encs), GE.N_BUCKET)), len(encs), n))
    worst = 0.0
    for rep in range(2):
        for i in ([0, 1, 2, 0] if rep == 0 else [1, 0, 2]):          # out of order, and a shape replayed again
            b, N, n = batches[i]
            assert pol.usable(b) and rg.usable(b)
            # graph, onto a non-empty .grad (it adds as autograd accumulates)
            for p in net.parameters():
                p.grad = torch.ones_like(p) * 0.5
            g_out = pol(b)
            _loss(g_out, N, n).backward()
            gg = _grads(net)
            net.zero_grad(set_to_none=True)
            for p in net.parameters():
                p.grad = torch.ones_like(p) * 0.5
            e_out = net.encode(b)
            _loss(e_out, N, n).backward()
            ge = _grads(net)
            net.zero_grad(set_to_none=True)
            for a, c in zip(g_out, e_out):
                a, c = a[:N].float(), c[:N].float()
                assert float((a - c).abs().max()) <= 1e-4 * (float(c.abs().max()) + 1e-6), f"policy outputs differ: {float((a - c).abs().max()):.3g} vs scale {float(c.abs().max()):.3g}, shape {tuple(a.shape)}"
            r = _maxrel(gg, ge)
            worst = max(worst, r)
            assert r < 1e-3, f"graph gradients differ from eager: {r:.3g}"
            with torch.no_grad():
                r_out, r_eager = rg(b), ref.encode(b)
            for a, c in zip(r_out, r_eager):
                assert float((a[:N].float() - c[:N].float()).abs().max()) <= 1e-4 * (float(c.abs().max()) + 1e-6), "reference outputs differ"
    nsig = len({tuple(b["valid"].shape) for b, _, _ in batches})
    assert pol.n_cap == nsig and rg.n_cap == nsig and not pol.failed and not rg.failed, (pol.n_cap, rg.n_cap, pol.failed)
    print(f"graphs: {pol.n_cap} policy + {rg.n_cap} reference shapes (3 batches), outputs equal, worst gradient rel diff {worst:.2g}, "
          f"peak {torch.cuda.max_memory_allocated() / 2 ** 20:.0f} MB")


if __name__ == "__main__":
    test_padding_changes_nothing()
    test_graphs_match_eager()
    print("ok")
