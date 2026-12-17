"""tools/score_bench.py: the RL learner's scoring (gpu_learner._pass1 -> forward -> _score) on real tapes, timed and profiled.

    python tools/score_bench.py --tapes C:/.../tapes.pkl [--build] [--reps 5] [--dev cuda] [--profile out.txt]

--build records the tapes of tests/test_gpu_angle_loc.py's two games (the actor's Policy on the CPU, gpu_learner.record_rows: what the
learner scores) and pickles them; without it the pickle is read. Each rep runs pass 1 over every tape (no grad, as score() does) and
reports decisions/s; --profile writes cProfile's cumulative and own-time tables of one rep; --grad also times a forward with gradients
(seg_forward's training call: lp.sum().backward()). Prints max |lp - played| per tape (the tape-replay check, < 1e-3)."""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))


def build(path: str) -> list:
    import pytest
    import test_gpu_angle_loc as T
    from bot import bridge, pack
    from bot import imitate as I
    from bot import place_rules as PR
    rows_in = pack.unpack_game(open(T.GAME, "rb").read(), bridge.Observation)
    tapes = []
    for name, temp, seed in T.GAMES:
        with pytest.MonkeyPatch.context() as mp:
            if name == "rim":
                mp.setattr(PR, "Legal", T.RimRules)
                mp.setattr(I, "playable_cells", T.ring)
            tape, _terms = T.play(rows_in, temp, seed)
        tapes.append(tape)
    with open(path, "wb") as f:
        pickle.dump(tapes, f, pickle.HIGHEST_PROTOCOL)
    return tapes


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tapes", required=True)
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--dev", default="cuda")
    ap.add_argument("--model", default=os.environ.get("WR_ANG_MODEL", r"C:\WarRoomBot\models\v6_s3w_ang\last.pt"))
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--copies", type=int, default=4, help="score this many copies of each tape in one pass (the learner's games per pass)")
    ap.add_argument("--profile", default="")
    ap.add_argument("--grad", action="store_true")
    a = ap.parse_args(argv)
    tapes = build(a.tapes) if a.build or not os.path.isfile(a.tapes) else pickle.load(open(a.tapes, "rb"))
    from bot import gpu_learner as G
    if a.dev == "cuda":          # one learner on the PC: the bench holds the lock like one (bot/learner_lock.py)
        from bot import learner_lock
        learner_lock.acquire("tools.score_bench", out="score_bench", wait_s=float(os.environ.get("WARROOM_LOCK_WAIT_S", "60")))
    G._setup(a.dev)
    net, value = G._net(torch.load(a.model, map_location="cpu", weights_only=False), a.dev)
    gl = object.__new__(G.GpuLearner)
    gl.a, gl.dev = SimpleNamespace(chunk=a.chunk), torch.device(a.dev)
    batch = [t for t in tapes for _ in range(a.copies)]
    n_dec = sum(len(t["decs"]) for t in batch)
    sync = (lambda: torch.cuda.synchronize()) if a.dev == "cuda" else (lambda: None)
    lp, _v, _st = gl._pass1(net, value, batch, False)       # warm-up (kernels, allocator)
    sync()
    for t, x in zip(batch[::a.copies], lp[::a.copies]):
        print(f"tape {os.path.basename(t['path'])}: {len(t['decs'])} decisions, max |lp - played| {float(np.abs(x - t['played']).max()):.3g}", flush=True)
    times = []
    for _ in range(a.reps):
        t0 = time.perf_counter()
        gl._pass1(net, value, batch, False)
        sync()
        times.append(time.perf_counter() - t0)
    best, med = min(times), sorted(times)[len(times) // 2]
    print(f"pass 1, {len(batch)} tapes, {n_dec} decisions: median {med:.3f} s ({n_dec / med:.0f} dec/s), best {best:.3f} s "
          f"({n_dec / best:.0f} dec/s)", flush=True)
    if a.grad:
        decs = [d for t in batch for d in t["decs"]][:a.chunk * 16]
        chunks = [decs[i:i + a.chunk] for i in range(0, len(decs), a.chunk)]
        tg = []
        for _ in range(a.reps):
            t0 = time.perf_counter()
            lp_, v_, _c, _f = G.forward(net, value, chunks, [None] * len(chunks), a.dev)
            (lp_.sum() + v_.sum()).backward()
            sync()
            tg.append(time.perf_counter() - t0)
            net.zero_grad(set_to_none=True)
        m = sorted(tg)[len(tg) // 2]
        print(f"forward + backward, {len(decs)} decisions: median {m:.3f} s ({len(decs) / m:.0f} dec/s)", flush=True)
    if a.dev == "cuda":          # the host syncs of one pass: torch's sync debug mode warns once per synchronizing call
        import warnings
        from collections import Counter
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always")
            torch.cuda.set_sync_debug_mode("warn")
            try:
                gl._pass1(net, value, batch, False)
                sync()
            finally:
                torch.cuda.set_sync_debug_mode("default")
        import traceback  # noqa: F401
        where = Counter()
        for w in wl:
            if "synchroniz" in str(w.message):
                where[f"{os.path.basename(w.filename)}:{w.lineno}"] += 1
        print(f"host syncs in one pass: {sum(where.values())} ({n_dec} decisions): " +
              ", ".join(f"{k} x{v}" for k, v in where.most_common(12)), flush=True)
    if a.profile:
        import cProfile
        import io
        import pstats
        pr = cProfile.Profile()
        pr.enable()
        gl._pass1(net, value, batch, False)
        sync()
        pr.disable()
        s = io.StringIO()
        ps = pstats.Stats(pr, stream=s)
        ps.sort_stats("cumulative").print_stats(40)
        ps.sort_stats("tottime").print_stats(40)
        open(a.profile, "w").write(s.getvalue())
        print(f"profile -> {a.profile}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
