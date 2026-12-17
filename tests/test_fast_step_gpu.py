"""(5 Nov, perf) FastStep on the GPU: CUDA-graph replays against the same masked step run eagerly, and against the trainer before it
(imitate at REF, test_fast_step.ref_module), with the S1b set-up (10 streams x 8, the real v7 checkpoint and stage-2 files).
  fp32 (TF32 off, no autocast): old step vs masked step vs graph replay: loss, terms, memory state, gradients max |d| < 1e-5;
  bf16 autocast (the trainer's): graph replay vs masked eager max |d| < 1e-5 (the same kernels), and old vs masked as bf16 allows
  (relative loss difference and gradient cosine reported and bounded);
  the shared graph pool: buckets captured one after another, then replayed out of order, each replay equal to eager.
(5 Nov, memory) The graph net runs as the trainer does: its encoder recomputed in the backward (Net.ckpt_encoder, set by FastStep),
the largest bucket (512 rows) captured first from a padded batch, one warm-up before the first capture only; the eager net keeps
its activations, so graph v eager also checks the recompute.
Needs CUDA and the GPU lock (C:\\WarRoomBot\\gpu_train.lock; never beside another learner). Run: python tests/test_fast_step_gpu.py"""
import os
import sys
import time
import types

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
from bot import imitate as I  # noqa: E402
import test_fast_step as C  # noqa: E402

N_STREAMS, SEQ = 10, 8


def setup(dev):
    os.environ.setdefault("WARROOM_LOAD_CACHE", C.CACHE)
    I.LOAD_PROCS = 0
    R = C.ref_module()
    ck = torch.load(C.CK, map_location="cpu", weights_only=False)
    cfg = dict(ck["cfg"])
    for mod in (I, R):
        C.set_flags(mod, cfg)
    import json
    man = json.load(open(os.path.join(C.E1X, "DATA_MANIFEST.json")))["files"]
    names = sorted(k for k, v in man.items() if v["split"] == "train" and 2 in v["stages"])
    rng = np.random.default_rng(7)
    names = [names[i] for i in rng.permutation(len(names))[:12]]
    data = I.Data(C.E1X, dev, files=[os.path.join(C.E1X, n) for n in names], split="train", maps=cfg["maps"], players=cfg["players"])
    nets = []
    for mod in (R, I, I):
        net = mod.Net(**cfg).to(dev)
        net.load_state_dict(ck["state"])
        nets.append(net.train())
    return R, data, cfg, nets, ck


def micro_batches(data, n, seed, dev, every: int = 1):
    """n micro-batches (Streams + the S1b feeder), one in every `every` (later ones reach games' bigger entity counts; the skipped
    ones are not fed, so a slot's plan can be stale there: the same input for every step compared): (unpadded batch, padded batch
    at FastStep's bucket, w, reset, L_real)."""
    st = I.Streams(data.file_rows, N_STREAMS, SEQ, np.random.default_rng(seed), z_keep=(0.0, 0.0))
    fd = I.PlanFeeder(data, N_STREAMS, SEQ, np.random.default_rng(seed + 1), field_drop=0.2, done_jitter=0.1)
    out = []
    for j in range(n):
        for _ in range(every - 1):
            st.next()
        idx, w, reset, zon, done = st.next()
        fi = idx.flatten()
        b0 = data.batch(fi)
        b0["z_on"] = I.to_dev(zon.repeat_interleave(SEQ), dev)
        b0["z_on_cum"] = I.to_dev(st.zon_cum.repeat_interleave(SEQ), dev)
        fd.step(b0, st.cur, reset)
        b0["pid"] = torch.where((b0["fidx"] * 7919) % 5 != 0, b0["pid"], 0)
        L_real = int(data.ent_n_cpu[fi].max())
        Lb = max(32, -(-L_real // 32) * 32)
        bp = data.batch(fi, L_pad=Lb)
        for k, v in b0.items():
            if torch.is_tensor(v) and (k not in bp or bp[k].shape == v.shape):
                bp[k] = v
        w = w.clone()
        if j % 3 == 2:
            w[j % N_STREAMS, SEQ - 2:] = False         # padding steps of a game that ended mid-step
        out.append((b0, bp, w, reset, L_real))
    return out


def grads_of(net):
    return {n: (None if p.grad is None else p.grad.detach().clone()) for n, p in net.named_parameters()}


def eager_masked(net, bp, w, reset, L_real, state, amp, dev):
    keep = I.to_dev(~reset, dev).float()[None, :, None]
    h0 = (state[0] * keep, state[1] * keep)
    with torch.autocast("cuda", torch.bfloat16, enabled=amp, cache_enabled=False):
        loss, logs, rows, st = I.seq_losses_masked(net, bp, N_STREAMS, SEQ, h0, I.to_dev(w.reshape(-1).float(), dev), L_real)
    loss.backward()
    return loss.detach(), {k: v.detach() for k, v in logs.items()}, st


def compare(tag, g_a, g_b, tol):
    worst, wn = 0.0, ""
    for n, a in g_a.items():
        b = g_b[n]
        if a is None:
            assert b is None or float(b.abs().max()) == 0.0, (tag, n)
            continue
        if b is None:
            assert float(a.abs().max()) == 0.0, (tag, n)
            continue
        d = float((a.double() - b.double()).abs().max())
        if d > worst:
            worst, wn = d, n
    assert worst < tol, (tag, wn, worst)
    return worst, wn


def cosine(g_a, g_b):
    num = den_a = den_b = 0.0
    for n, a in g_a.items():
        b = g_b[n]
        if a is None or b is None:
            continue
        num += float((a.double() * b.double()).sum())
        den_a += float((a.double() ** 2).sum())
        den_b += float((b.double() ** 2).sum())
    return num / max(1e-30, (den_a * den_b) ** 0.5)


def run(amp: bool, streams: int):
    global N_STREAMS
    N_STREAMS = streams
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    R, data, cfg, (rnet, enet, gnet), ck = setup(dev)
    mbs = micro_batches(data, 3, seed=5, dev=dev) + micro_batches(data, 6, seed=5, dev=dev, every=9)
    print(f"[{'bf16' if amp else 'fp32'}] buckets {[bp['valid'].shape[1] for _, bp, _, _, _ in mbs]}, "
          f"L {[L for *_, L in mbs]}", flush=True)
    fs = I.FastStep(gnet, N_STREAMS, SEQ, accum=1, amp=amp, device=dev, graphs=True)
    fs.new_chunk()
    zero = (torch.zeros(1, N_STREAMS, enet.d, device=dev),) * 2
    se, sr = zero, None
    res = []
    for j, (b0, bp, w, reset, L_real) in enumerate(mbs):
        for net in (rnet, enet):
            net.zero_grad(set_to_none=True)
        # old step (imitate at REF)
        sr = R.reset_state(sr, reset)
        with torch.autocast("cuda", torch.bfloat16, enabled=amp):
            lr_, logs_r, sr = R.seq_losses(rnet, b0, N_STREAMS, SEQ, sr, I.to_dev(w, dev))
        lr_.backward()
        # masked step, eager
        le, logs_e, se = eager_masked(enet, bp, w, reset, L_real, se, amp, dev)
        # masked step, graph replay (FastStep, accum 1: its buffers hold this micro-batch's gradient)
        fs.micro(bp, w, reset, L_real)
        vec = fs.acc.clone()
        fs.acc = None
        lg = float(vec[0])
        g_r, g_e, g_g = grads_of(rnet), grads_of(enet), grads_of(gnet)
        torch._foreach_zero_(fs.grads)
        fs.step_rows.zero_()
        fs.step_loss.zero_()
        # graph v eager: the same function (fp32: to 1e-5; bf16: cuBLAS may take other bf16 kernels under capture, so relative)
        if amp:
            assert abs(float(le) - lg) <= 1e-3 * abs(float(le)), (j, float(le), lg)
            for i, k in enumerate(fs.terms):
                assert abs(float(logs_e[k]) - float(vec[i + 1])) <= 1e-3 * abs(float(logs_e[k])) + 1e-5, (j, k)
            assert float((fs.h - se[0]).abs().max()) < 1e-2, j
            cge = cosine(g_g, g_e)
            assert cge > 0.9999, (j, cge)
            wge = (1 - cge, "1 - cosine")
        else:
            tol = C.TOL
            assert abs(float(le) - lg) < tol, (j, float(le), lg)
            for i, k in enumerate(fs.terms):
                assert abs(float(logs_e[k]) - float(vec[i + 1])) < tol, (j, k)
            assert float((fs.h - se[0]).abs().max()) < tol and float((fs.c - se[1]).abs().max()) < tol, j
            wge = compare(f"graph v eager {j}", g_g, g_e, tol)
        # old v masked
        dl = abs(float(lr_) - float(le))
        if amp:
            rel = dl / max(1e-9, abs(float(lr_)))
            cs = cosine(g_r, g_e)
            assert rel < 1e-2 and cs > 0.999, (j, rel, cs)
            res.append((j, L_real, rel, cs, wge[0]))
            print(f"  micro {j}: L {L_real} bucket {bp['valid'].shape[1]}: old v masked loss rel {rel:.2e}, grad cosine {cs:.6f}; "
                  f"graph v eager worst grad |d| {wge[0]:.2e}", flush=True)
        else:
            assert dl < tol, (j, float(lr_), float(le))
            for k, v in logs_r.items():
                assert abs(float(v) - float(logs_e[k])) < tol, (j, k)
            wre = compare(f"old v masked {j}", g_r, g_e, tol)
            res.append((j, L_real, dl, wre[0], wge[0]))
            print(f"  micro {j}: L {L_real} bucket {bp['valid'].shape[1]}: old v masked loss |d| {dl:.2e}, worst grad |d| {wre[0]:.2e} "
                  f"({wre[1]}); graph v eager worst grad |d| {wge[0]:.2e}", flush=True)
    # the shared pool: replay the captured buckets out of order, each against eager on fresh data
    sigs = list(fs.graphs)
    cap_L = sorted({dict(s)["valid"][1] for s in sigs})
    print(f"  {len(sigs)} graphs captured, buckets {cap_L} ({fs.t_capture:.1f} s); {fs.summary()}", flush=True)
    more = [m for m in micro_batches(data, 30, seed=99, dev=dev, every=3) if m[1]["valid"].shape[1] in cap_L]
    by_l = {}
    for m_ in more:
        by_l.setdefault(m_[1]["valid"].shape[1], []).append(m_)
    seq_ = [x for grp in zip(*[v[:3] for v in by_l.values()]) for x in grp] if len(by_l) > 1 else more[:6]   # buckets interleaved
    print(f"  out-of-order replays over buckets {[m_[1]['valid'].shape[1] for m_ in seq_]}", flush=True)
    fs.new_chunk()
    se = zero
    for j, (b0, bp, w, reset, L_real) in enumerate(seq_):
        enet.zero_grad(set_to_none=True)
        reset = torch.ones_like(reset)              # each from an empty memory (out of order: no state to carry)
        le, logs_e, se = eager_masked(enet, bp, w, reset, L_real, zero, amp, dev)
        fs.micro(bp, w, reset, L_real)
        vec = fs.acc.clone()
        fs.acc = None
        g_e, g_g = grads_of(enet), grads_of(gnet)
        torch._foreach_zero_(fs.grads)
        if amp:
            assert abs(float(le) - float(vec[0])) <= 1e-3 * abs(float(le)), ("pool", j)
            assert cosine(g_g, g_e) > 0.9999, ("pool", j)
        else:
            assert abs(float(le) - float(vec[0])) < C.TOL, ("pool", j)
            compare(f"pool {j}", g_g, g_e, C.TOL)
    print(f"  out-of-order replays OK; {fs.summary()}; peak VRAM reserved {torch.cuda.max_memory_reserved() / 2 ** 20:.0f} MB", flush=True)
    return res


def main():
    if not torch.cuda.is_available():
        print("no CUDA: skipped")
        return 0
    if not (os.path.isfile(C.CK) and os.path.isdir(C.E1X)):
        print("checkpoint or data absent: skipped")
        return 0
    os.environ.setdefault("WARROOM_LOCK_WAIT_S", "0")
    I.take_train_lock(types.SimpleNamespace(no_lock=False, out="tests/test_fast_step_gpu"))
    t0 = time.time()
    # one precision per process (argv: fp32, bf16 or both): three models resident and the CUDA kernels each precision loads add up on a
    # PC whose other programs hold ~62% of the commit limit
    part = sys.argv[1] if len(sys.argv) > 1 else "both"
    if part in ("fp32", "both"):
        run(amp=False, streams=int(os.environ.get("WARROOM_TEST_FP32_STREAMS", "4")))      # fp32: exact parity (fp32 is 2x the memory)
    if part in ("bf16", "both"):
        run(amp=True, streams=int(os.environ.get("WARROOM_TEST_BF16_STREAMS", "10")))     # bf16: the trainer's autocast and streams
    print(f"test_fast_step_gpu: all passed in {time.time() - t0:.0f} s; peak VRAM reserved "
          f"{torch.cuda.max_memory_reserved() / 2 ** 20:.0f} MB", flush=True)
    return 0


def test_fast_step_gpu():
    import pytest
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    assert main() == 0


if __name__ == "__main__":
    sys.exit(main())
