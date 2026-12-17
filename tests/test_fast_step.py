"""(5 Nov, perf) FastStep's sync-free micro-batch against the trainer as it was before it (bot/imitate.py at REF, loaded from git
beside this tree's module): the same batch and parameters give the same loss, terms, memory state and gradients (fp32: max
|d| < 1e-5); padding the entity rows to a bucket changes nothing; over a whole step AdamW sees the same None gradients (a term
without rows leaves its parameters without a gradient). The real v7 checkpoint and stage-2 files, on the CPU (2 streams);
skipped when they are absent. The CUDA-graph replay is checked against the same masked step in test_fast_step_gpu.py."""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import torch

try:
    import pytest
except ImportError:          # the GPU venv has no pytest: test_fast_step_gpu.py imports only the helpers below
    pytest = None

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bot import imitate as I  # noqa: E402

REF = os.environ.get("WARROOM_FAST_REF", "11494f6")          # the trainer before FastStep
CK = os.environ.get("WARROOM_FAST_CK", r"C:\WarRoomBot\checkpoints\v7\v7_s3w_last.pt")
E1X = os.environ.get("WARROOM_E1X", r"C:\WarRoomBot\data\x_stage1_e1x\out")
CACHE = os.environ.get("WARROOM_LOAD_CACHE", r"C:\WarRoomBot\loadcache")
N_STREAMS, SEQ = 2, 8
TOL = 1e-5


def ref_module():
    """bot/imitate.py at REF as the module imitate_ref (its own globals), upgrade_rules.json beside it (guard_rows reads it)."""
    tmp = tempfile.mkdtemp(prefix="wr_ref_")
    os.makedirs(os.path.join(tmp, "x"))
    path = os.path.join(tmp, "x", "imitate_ref.py")
    with open(path, "wb") as f:
        f.write(subprocess.check_output(["git", "-C", ROOT, "show", f"{REF}:bot/imitate.py"]))
    shutil.copy(os.path.join(ROOT, "bot", "upgrade_rules.json"), os.path.join(tmp, "x", "upgrade_rules.json"))
    spec = importlib.util.spec_from_file_location("imitate_ref", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def det_shuffle(seq):
    """shuffled_rows with keys from the row numbers (both modules): a permutation that does not depend on how many padding
    steps follow (the masked step has min(L, 32) steps, losses() the batch's longest order)."""
    key = torch.frac(seq.double() * 0.6180339887498949 + 0.1234)
    key = torch.where(seq >= 0, key, torch.full_like(key, 2.0))
    return seq.gather(1, key.argsort(1))


def set_flags(mod, cfg):
    mod.set_data_flags(cfg)
    mod.RECIPE, mod.TYPE_W, mod.UNITS_LOSS, mod.HIST_DROP, mod.TYPE_ADJ = True, None, "set", 0.0, None
    mod.shuffled_rows = det_shuffle


@(pytest.fixture(scope="module") if pytest else (lambda f: f))
def setup():
    if not (os.path.isfile(CK) and os.path.isdir(E1X)):
        pytest.skip("checkpoint or data absent")
    try:                    # a CPU test beside a training run: below normal, two threads
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
    except Exception:
        pass
    torch.set_num_threads(int(os.environ.get("WARROOM_TEST_THREADS", "2")))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if os.path.isdir(CACHE):
        os.environ["WARROOM_LOAD_CACHE"] = CACHE
    I.LOAD_PROCS = 0
    R = ref_module()
    ck = torch.load(CK, map_location="cpu", weights_only=False)
    cfg = dict(ck["cfg"])
    for mod in (I, R):
        set_flags(mod, cfg)
    man = json.load(open(os.path.join(E1X, "DATA_MANIFEST.json")))["files"]
    names = sorted(k for k, v in man.items() if v["split"] == "train" and 2 in v["stages"])
    rng = np.random.default_rng(5)
    names = [names[i] for i in rng.permutation(len(names))[:3]]
    data = I.Data(E1X, "cpu", files=[os.path.join(E1X, n) for n in names], split="train", maps=cfg["maps"], players=cfg["players"])
    nets = []
    for mod in (R, I):
        torch.manual_seed(0)
        net = mod.Net(**cfg)
        net.load_state_dict(ck["state"])
        nets.append(net.train())
    return R, data, cfg, nets[0], nets[1]


def batches(data, n_micro, seed, drop_types=()):
    """n_micro consecutive micro-batches of N_STREAMS games x SEQ (Streams, the S1b feeder: field drop 0.2, done jitter 0.1, no
    plan: z_keep 0 0): (unpadded batch for losses(), padded batch for the masked step, w, reset, L_real). drop_types: rows of
    these order types get weight 0 (to make a term absent)."""
    st = I.Streams(data.file_rows, N_STREAMS, SEQ, np.random.default_rng(seed), z_keep=(0.0, 0.0))
    fd = I.PlanFeeder(data, N_STREAMS, SEQ, np.random.default_rng(seed + 1), field_drop=0.2, done_jitter=0.1)
    out = []
    for _ in range(n_micro):
        idx, w, reset, zon, done = st.next()
        assert not done
        fi = idx.flatten()
        b0 = data.batch(fi)
        b0["z_on"] = zon.repeat_interleave(SEQ)
        b0["z_on_cum"] = st.zon_cum.repeat_interleave(SEQ)
        fd.step(b0, st.cur, reset)
        b0["pid"] = torch.where((b0["fidx"] * 7919) % 5 != 0, b0["pid"], 0)
        L_real = int(data.ent_n_cpu[fi].max())
        assert b0["valid"].shape[1] == L_real
        bp = data.batch(fi, L_pad=L_real + 40)        # padded past any bucket edge
        for k, v in b0.items():
            if torch.is_tensor(v) and (k not in bp or bp[k].shape == v.shape):
                bp[k] = v                             # the feeder's draws (plans, drops, jitter), z_on and pid as the unpadded batch
            elif torch.is_tensor(v):                  # the entity tensors: padded, the real part identical
                assert bp[k].shape[1] == L_real + 40 and torch.equal(bp[k][:, :L_real], v), k
        w = w.clone()
        if drop_types:
            w &= ~torch.isin(b0["type"], torch.tensor(sorted(drop_types))).view(w.shape)
        out.append((b0, bp, w, reset, L_real))
    return out


def grads(net):
    return {n: (None if p.grad is None else p.grad.detach().clone()) for n, p in net.named_parameters()}


def maxdiff(a, b):
    return float((a.double() - b.double()).abs().max())


def test_masked_micro_batches_match_the_old_step(setup):
    R, data, cfg, rnet, nnet = setup
    hr = hn = None
    for j, (b0, bp, w, reset, L_real) in enumerate(batches(data, 6, seed=11)):
        if j % 2:           # a game that ends mid-step: its slot's last decisions are padding (weight 0), as Streams pads
            w[1, SEQ - 3 - j // 2:] = False
        rnet.zero_grad(set_to_none=True)
        nnet.zero_grad(set_to_none=True)
        hr = R.reset_state(hr, reset)
        lr_, logs_r, hr = R.seq_losses(rnet, b0, N_STREAMS, SEQ, hr, w)
        lr_.backward()
        hn = I.reset_state(hn, reset)
        ln_, logs_n, rows, hn = I.seq_losses_masked(nnet, bp, N_STREAMS, SEQ, hn, w, L_real)
        ln_.backward()
        assert abs(float(lr_) - float(ln_)) < TOL, (j, float(lr_), float(ln_))
        for k, v in logs_r.items():
            assert abs(float(v) - float(logs_n[k])) < TOL, (j, k, float(v), float(logs_n[k]))
        for k, v in logs_n.items():
            if k not in logs_r:
                assert float(v) == 0.0, (j, k, float(v))       # absent from losses(): no rows, 0 here
        for a, b_ in zip(hr, hn):
            assert maxdiff(a, b_) < TOL, j
        gr, gn = grads(rnet), grads(nnet)
        worst = 0.0
        for n in gr:
            if gr[n] is None:
                assert gn[n] is None or float(gn[n].abs().max()) == 0.0, (j, n)
                continue
            d = maxdiff(gr[n], gn[n])
            worst = max(worst, d)
            assert d < TOL, (j, n, d, float(gr[n].abs().max()))
        print(f"micro-batch {j}: L {L_real}, rows {int(w.sum())}/{w.numel()}, loss {float(lr_):.6f} vs {float(ln_):.6f}, "
              f"worst grad |d| {worst:.2e}, terms {sorted(logs_r)}")


def test_padding_changes_nothing(setup):
    R, data, cfg, rnet, nnet = setup
    (b0, bp, w, reset, L_real), = batches(data, 1, seed=3)
    with torch.no_grad():
        l1, logs1, _, _ = I.seq_losses_masked(nnet, b0, N_STREAMS, SEQ, None, w, L_real)
        l2, logs2, _, _ = I.seq_losses_masked(nnet, bp, N_STREAMS, SEQ, None, w, L_real)
    assert abs(float(l1) - float(l2)) < TOL
    for k in logs1:
        assert abs(float(logs1[k]) - float(logs2[k])) < TOL, k


def test_a_whole_step_gives_adamw_the_same_none_gradients(setup):
    """Two micro-batches, upgrade rows weighted out of both: losses() leaves the upgrade term out, so the upgrade head has grad
    None for the step; FastStep (CPU, eager) must hand AdamW None for exactly the same parameters and equal gradients elsewhere."""
    R, data, cfg, rnet, nnet = setup
    mb = batches(data, 2, seed=21, drop_types={I.OT["queue_upgrade"], I.OT["cancel_upgrade"]})
    rnet.zero_grad(set_to_none=True)
    nnet.zero_grad(set_to_none=True)
    hr = None
    for b0, bp, w, reset, L_real in mb:
        hr = R.reset_state(hr, reset)
        loss, logs, hr = R.seq_losses(rnet, b0, N_STREAMS, SEQ, hr, w)
        (loss / 2).backward()
        assert "upg" not in logs
    fs = I.FastStep(nnet, N_STREAMS, SEQ, accum=2, amp=False, device="cpu", graphs=False, log=lambda s: None)
    for b0, bp, w, reset, L_real in mb:
        fs.micro(bp, w, reset, L_real)
    fs.pre_step()
    gr, gn = grads(rnet), grads(nnet)
    none_r = sorted(n for n, g in gr.items() if g is None)
    none_n = sorted(n for n, g in gn.items() if g is None)
    assert any(n.startswith("upg_head") for n in none_r), none_r
    assert none_r == none_n, (none_r, none_n)
    for n, g in gr.items():
        if g is not None:
            assert maxdiff(g, gn[n]) < TOL, n
    fs.post_step()
    assert all(p.grad is not None and float(p.grad.abs().max()) == 0.0 for p in nnet.parameters() if id(p) in fs.gbuf)


def test_two_adamw_steps_end_at_the_same_parameters(setup):
    """The trainer's whole step, twice (accum 2): the old loop (seq_losses, backward, clip, AdamW, zero_grad set_to_none) and the
    FastStep loop (micro, pre_step, clip, AdamW, post_step) from the same parameters reach the same parameters."""
    R, data, cfg, rnet, nnet = setup
    ck = torch.load(CK, map_location="cpu", weights_only=False)
    rnet.load_state_dict(ck["state"])
    nnet.load_state_dict(ck["state"])
    rnet.zero_grad(set_to_none=True)
    nnet.zero_grad(set_to_none=True)
    mb = batches(data, 4, seed=31, drop_types={I.OT["queue_upgrade"], I.OT["cancel_upgrade"]})
    opt_r = torch.optim.AdamW(rnet.parameters(), lr=6.7e-5, weight_decay=0.01, betas=(0.9, 0.95))
    opt_n = torch.optim.AdamW(nnet.parameters(), lr=6.7e-5, weight_decay=0.01, betas=(0.9, 0.95))
    fs = I.FastStep(nnet, N_STREAMS, SEQ, accum=2, amp=False, device="cpu", graphs=False, log=lambda s: None)
    hr = None
    small = {}          # per parameter: elements whose gradient was at fp32 noise level (< 1e-7) at some step
    for j, (b0, bp, w, reset, L_real) in enumerate(mb):
        hr = R.reset_state(hr, reset)
        loss, logs, hr = R.seq_losses(rnet, b0, N_STREAMS, SEQ, hr, w)
        (loss / 2).backward()
        fs.micro(bp, w, reset, L_real)
        if j % 2:
            for n, p in rnet.named_parameters():
                if p.grad is not None:
                    small[n] = small.get(n, torch.zeros_like(p, dtype=torch.bool)) | (p.grad.abs() < 1e-7)
            torch.nn.utils.clip_grad_norm_(rnet.parameters(), 1.0)
            opt_r.step()
            opt_r.zero_grad(set_to_none=True)
            fs.pre_step()
            fs.note_clip(torch.nn.utils.clip_grad_norm_(nnet.parameters(), 1.0))
            opt_n.step()
            fs.post_step()
    pr, pn = dict(rnet.named_parameters()), dict(nnet.named_parameters())
    moved, noise = 0, 0
    for n, p in pr.items():
        d = (p.detach().double() - pn[n].detach().double()).abs()
        far = d >= TOL
        # Adam divides by sqrt(v) + 1e-8: a gradient that is 0 in exact arithmetic (an attention key's bias: softmax ignores a
        # constant) is fp32 noise of about 1e-9, which Adam turns into an update of up to lr; the two steps' noise differs, so
        # those elements may differ by up to 2 lr. Every other element must agree to TOL.
        if far.any():
            assert n in small and bool((~small[n] & far).sum() == 0), (n, float(d.max()), int(far.sum()))
            assert float(d.max()) <= 2 * 2 * 6.7e-5, (n, float(d.max()))
            noise += int(far.sum())
        moved += not torch.equal(p.detach(), ck["state"][n])
    print(f"parameters: {moved}/{len(pr)} tensors moved; {noise} elements apart by >= {TOL} (all with a noise-level gradient)")
    assert moved > 0.5 * len(pr)
    for n, p in pr.items():
        if n.startswith("upg_head"):           # no upgrade rows in either step: AdamW never touched it (no weight decay either)
            assert torch.equal(p.detach(), ck["state"][n]) and torch.equal(pn[n].detach(), ck["state"][n]), n
