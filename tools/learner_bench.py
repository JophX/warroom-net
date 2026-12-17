"""tools/learner_bench.py: bot/impala.py's learner step (Learner.train: seg_forward of the net and of the reference, V-trace, the backward,
clipping, AdamW) on real decisions, timed, with the replay check.

    python tools/learner_bench.py --tapes tapes.pkl [--model M] [--mb 1] [--segs 16] [--reps 5] [--profile out.txt]

tapes.pkl: a list of gpu_learner tapes of games played with --model (tools/score_bench.py --build, or tests/test_gpu_angle_loc.py's games).
Each game is cut into 64-decision segments that start from the memory the actor had there (gpu_learner._pass1's chunk states, the LSTM
carried from the game's start), so a segment's log-probabilities are the played ones: the step's own replay check, |lp - played| per
learned decision, must stay < 1e-3. lr and value-lr are 0 (no approval needed; AdamW still runs). One step = --segs segments in
micro-batches of --mb (the run's --mb; rlz2 ran 1). Reports the step's decisions/s and segments/s, and the host syncs of one step."""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import tempfile
import time
import warnings
from collections import Counter
from types import SimpleNamespace

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bot import gpu_learner as G  # noqa: E402
from bot import impala as IM  # noqa: E402

C = 64


class Seg:
    """A segment as bot/impala.screen gives it: body (decs, stick, state0, reward, played, f), n learned decisions, done (no bootstrap)."""

    def __init__(self, decs, played, f, state0, ep: str, k: int):
        n = len(decs)
        self.body = {"decs": decs, "stick": np.ones(n, np.uint8), "state0": state0, "reward": np.zeros(n, np.float32),
                     "played": np.asarray(played, np.float32), "f": np.asarray(f, np.int64), "f_prev": None}
        self.n, self.boot, self.done, self.cut = n, False, True, False
        self.h = {"ep": ep, "k": k, "md5": "bench"}
        Seg.seq += 1
        self.raw = SimpleNamespace(host="bench", seq=Seg.seq, t_rx=0.0, blob=b"")      # what the ledger marks as learned

    seq = 0


NL = chr(10)
PHASES = [(IM, "seg_forward"), (IM, "stick_lstm"), (IM, "build_mb"), (G, "_score"), (G, "_collate")]


def torch_prof(step, sync, out):
    """One step under torch.profiler: wall, GPU busy time (merged kernel intervals), kernel count, and the GPU idle time split by the
    innermost phase range (seg_forward, stick_lstm, _score, ... and 'backward/other') the idle moment falls in."""
    import json
    from torch.profiler import ProfilerActivity, profile, record_function
    saved = []
    for mod, name in PHASES:
        f = getattr(mod, name)
        saved.append((mod, name, f))

        def wrap(f=f, name=name):
            def w(*a, **k):
                with record_function("PH:" + name):
                    return f(*a, **k)
            return w
        setattr(mod, name, wrap())
    try:
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as pr:
            step()
            sync()
    finally:
        for mod, name, f in saved:
            setattr(mod, name, f)
    path = out + ".trace.json"
    pr.export_chrome_trace(path)
    ev = json.load(open(path))["traceEvents"]
    ks = sorted((e["ts"], e["ts"] + e["dur"]) for e in ev if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset") and "dur" in e)
    ph = sorted((e["ts"], e["ts"] + e["dur"], e["name"]) for e in ev if e.get("name", "").startswith("PH:") and "dur" in e)
    t0, t1 = ks[0][0], ks[-1][1]
    busy, gaps, end = 0.0, [], ks[0][0]
    for a, b in ks:
        if a > end:
            gaps.append((end, a))
        busy += max(0.0, b - max(a, end))
        end = max(end, b)
    wall = t1 - t0

    def where(t):
        best = None
        for a, b, n in ph:
            if a <= t <= b and (best is None or b - a < best[1] - best[0]):
                best = (a, b, n)
        return best[2][3:] if best else "backward/opt/other"
    idle: dict = {}
    for a, b in gaps:
        idle[where((a + b) / 2)] = idle.get(where((a + b) / 2), 0.0) + (b - a)
    cnt = {}
    for a, b in ks:
        cnt[where((a + b) / 2)] = cnt.get(where((a + b) / 2), 0) + 1
    lines = [f"first-to-last kernel {wall / 1e3:.0f} ms; GPU busy {busy / 1e3:.0f} ms ({100 * busy / wall:.0f}%); {len(ks)} GPU ops; {len(gaps)} idle gaps",
             "idle ms by phase: " + ", ".join(f"{k} {v / 1e3:.0f}" for k, v in sorted(idle.items(), key=lambda x: -x[1])),
             "GPU ops by phase: " + ", ".join(f"{k} {v}" for k, v in sorted(cnt.items(), key=lambda x: -x[1])),
             "phase CPU ms: " + ", ".join(f"{n[3:]} {sum(b - a for a, b, m in ph if m == n) / 1e3:.0f}" for n in sorted({p[2] for p in ph}))]
    lines.append(pr.key_averages().table(sort_by="cuda_time_total", row_limit=25, max_name_column_width=60))
    open(out, "w").write(NL.join(lines))
    print(NL.join(lines[:4]), flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tapes", default="")
    ap.add_argument("--segs-dir", default="", help="real segments (*.seg, bot/segment.py) the learner received, in place of --tapes: timing only "
                    "(their weights are not the model's, so no replay check); the entity rows are the live run's")
    ap.add_argument("--model", default=os.environ.get("WR_ANG_MODEL", r"C:\WarRoomBot\models\v6_s3w_ang\last.pt"))
    ap.add_argument("--mb", type=int, default=1)
    ap.add_argument("--segs", type=int, default=16)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--dev", default="cuda")
    ap.add_argument("--gpu-cap-gb", type=float, default=3.5)
    ap.add_argument("--recompute", type=int, default=0, help="bot/impala.py --recompute (absent in a tree before it: ignored there)")
    ap.add_argument("--profile", default="")
    ap.add_argument("--enc-graphs", type=int, default=1)
    ap.add_argument("--enc-mb", type=int, default=256)
    ap.add_argument("--e-bucket", type=int, default=0, help="test: pad every micro-batch's entity rows to a multiple of this (graph memory at big shapes)")
    ap.add_argument("--build-in-step", action="store_true", help="time build_mb (collate, H2D) inside the step, as the bench did before 5 Nov")
    ap.add_argument("--torch-prof", default="", help="write a torch.profiler summary (GPU busy, idle gaps by phase) of one step to this file")
    o = ap.parse_args(argv)
    tapes = pickle.load(open(o.tapes, "rb")) if o.tapes else []
    run = tempfile.mkdtemp(prefix="learner_bench_")
    a = IM.build_parser().parse_args(["--run", run, "--model", o.model, "--hosts", "", "--remote-run", "x", "--tree", "x", "--device", o.dev])
    a.lr = a.value_lr = 0.0
    a.mb, a.gpu_cap_gb, a.diag_batches, a.register_every = o.mb, o.gpu_cap_gb, 0, 0
    a.recompute = o.recompute
    a.enc_graphs = o.enc_graphs
    a.enc_mb = o.enc_mb
    if o.e_bucket:
        from bot import graph_enc as _GE
        _GE.E_BUCKET = o.e_bucket
    L = IM.Learner(a)
    dev = L.dev
    sync = (lambda: torch.cuda.synchronize()) if dev.type == "cuda" else (lambda: None)
    gl = object.__new__(G.GpuLearner)
    gl.a, gl.dev = SimpleNamespace(chunk=C), dev
    segs = []
    if o.segs_dir:
        import glob
        from bot import segment as SG
        for f in sorted(glob.glob(os.path.join(o.segs_dir, "*.seg"))):
            h, body = SG.decode(open(f, "rb").read())
            sg = IM.Seg(IM.Raw("bench", len(segs), b"", 0.0), h, body, 0)
            segs.append(sg)
        tapes = []
    _lp, _v, sts = gl._pass1(L.net, L.value, tapes, True) if tapes else (None, None, [])
    for g, t in enumerate(tapes):
        for s in range((len(t["decs"]) + C - 1) // C):
            st = sts[g][s]
            st0 = None if st is None else tuple(x.detach().reshape(-1).float().cpu().numpy() for x in st)
            sl = slice(s * C, (s + 1) * C)
            segs.append(Seg(t["decs"][sl], t["played"][sl], t["f"][sl], st0, f"g{g}", s))
    batch = [segs[i % len(segs)] for i in range(o.segs)]
    n_dec = sum(s.n for s in batch)
    L.cur_md5 = "bench"                                   # the replay check: these weights are the ones the games were played with

    def build():
        return [IM.build_mb(batch[i:i + o.mb], dev, L.net.d, a, a.enc_mb) for i in range(0, len(batch), o.mb)]

    def step(mbs=None):
        # the live learner builds the next batch's micro-batches in its prefetch thread: timed from the built ones (--build-in-step: with them)
        return L.train(batch, mbs if mbs is not None else build(), None)
    step()
    sync()
    L.check_abs.clear()
    times, cpus = [], []
    for _ in range(o.reps):
        pre = None if o.build_in_step else build()
        sync()
        t0, c0 = time.perf_counter(), time.thread_time()
        step(pre)
        t_cpu = time.thread_time() - c0          # the train thread's own CPU time: launch overhead, what a busy host stretches
        sync()
        times.append(time.perf_counter() - t0)
        cpus.append(t_cpu)
    med, best = sorted(times)[len(times) // 2], min(times)
    print(f"train thread CPU per step: median {sorted(cpus)[len(cpus) // 2]:.3f} s", flush=True)
    chk = np.concatenate(L.check_abs) if L.check_abs else np.zeros(0)
    print(f"learner step, {len(batch)} segments ({n_dec} decisions), --mb {o.mb}: median {med:.3f} s ({n_dec / med:.0f} dec/s, "
          f"{len(batch) / med:.2f} segments/s), best {best:.3f} s; replay check over {chk.size} decisions: max |lp - played| "
          f"{float(chk.max()) if chk.size else float('nan'):.3g}; peak VRAM {torch.cuda.max_memory_allocated() / 2 ** 20 if dev.type == 'cuda' else 0:.0f} MB",
          flush=True)
    if dev.type == "cuda":
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always")
            torch.cuda.set_sync_debug_mode("warn")
            try:
                step()
                sync()
            finally:
                torch.cuda.set_sync_debug_mode("default")
        where = Counter(f"{os.path.basename(w.filename)}:{w.lineno}" for w in wl if "synchroniz" in str(w.message))
        print(f"host syncs in one step: {sum(where.values())}: " + ", ".join(f"{k} x{v}" for k, v in where.most_common(14)), flush=True)
    if o.torch_prof and dev.type == "cuda":
        torch_prof(step, sync, o.torch_prof)
    if o.profile:
        import cProfile
        import io
        import pstats
        pr = cProfile.Profile()
        pr.enable()
        step()
        sync()
        pr.disable()
        s = io.StringIO()
        ps = pstats.Stats(pr, stream=s)
        ps.sort_stats("cumulative").print_stats(45)
        ps.sort_stats("tottime").print_stats(45)
        open(o.profile, "w").write(s.getvalue())
        print(f"profile -> {o.profile}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
