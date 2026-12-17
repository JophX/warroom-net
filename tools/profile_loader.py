"""tools/profile_loader.py: where one training chunk's loading time goes (read, decode, assemble, pin, gather, host->device).
  python tools/profile_loader.py --data DIR --ckpt PARENT.pt [--files 32] [--device cuda]
Uses the parent checkpoint's cfg for the data flags (set_data_flags), like the training run does."""
from __future__ import annotations

import argparse
import cProfile
import glob
import os
import pstats
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch

from bot import imitate as I


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--files", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--streams", type=int, default=8)
    ap.add_argument("--seq", type=int, default=8)
    ap.add_argument("--cprofile", action="store_true")
    a = ap.parse_args()
    cfg = torch.load(a.ckpt, map_location="cpu", weights_only=False)["cfg"]
    I.set_data_flags(cfg)
    I.LOAD_PROCS = 0
    fs = sorted(glob.glob(os.path.join(a.data, "*.npz")))[::max(1, 7324 // 400)][:a.files]
    t = time.time()
    raw = [open(f, "rb").read() for f in fs]
    print(f"file read (cold-ish): {time.time() - t:.2f} s for {sum(map(len, raw)) >> 20} MB, {len(fs)} files")
    args = (I.COLLAPSE_REPEATS, I.PACE_KEPT, I.KEYFRAMES, I.HIST_KEPT, I.REFUSED_UPGRADES, I.PLAN_RULE, I.VIEW_MASK, I.BTN, I.Z_REP, I.GUARD_ARG)
    t = time.time()
    for f in fs:
        I._file_parts(f, *args)
    t_parts = time.time() - t
    print(f"decode (_file_parts, incl. np.load/zlib): {t_parts:.2f} s = {t_parts / len(fs) * 1000:.0f} ms/file")
    t = time.time()
    for f in fs:
        z = np.load(f)
        for k in z.files:
            z[k]
    t_zip = time.time() - t
    print(f"  of which np.load + inflate every array: {t_zip:.2f} s")
    pr = cProfile.Profile() if a.cprofile else None
    t = time.time()
    if pr:
        pr.enable()
    data = I.Data(a.data, a.device, files=fs, split="train", maps=cfg["maps"], players=cfg.get("players") or [], seed=0)
    if pr:
        pr.disable()
    t_data = time.time() - t
    print(f"Data() total: {t_data:.2f} s ({t_data - t_parts:.2f} s beyond the per-file decode: concatenate, pin, to-device)")
    if pr:
        pstats.Stats(pr).sort_stats("cumtime").print_stats(14)
    st = I.Streams(data.file_rows, a.streams, a.seq, np.random.default_rng(0), z_drop=0.0)
    tg = th = 0.0
    n = 0
    for _ in range(40):
        idx, w, reset, zon, done = st.next()
        if done:
            break
        if a.device == "cuda":
            torch.cuda.synchronize()
        t = time.time()
        b = data.batch(idx.flatten().to(a.device))
        if a.device == "cuda":
            torch.cuda.synchronize()
        tg += time.time() - t
        n += 1
    print(f"batch gather + H2D: {tg / n * 1000:.1f} ms per micro-batch ({a.streams * a.seq} decisions), pinned={data.host['ent'].is_pinned()}")
    import psutil
    print(f"process RSS {psutil.Process().memory_info().rss >> 20} MB, rows {data.n}")


if __name__ == "__main__":
    main()
