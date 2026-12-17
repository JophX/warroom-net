"""regress3nov (3 Nov 2026), parity suspect 1 (docs/PARITY_3NOV.md): training's History `counts` count EVERY decision of the pro
(imitate.history_arrays), play's count only the orders the bot sent (History.record per sent order), which are the training's kept
rows (keep_rows & ~repeat_rows). This measures, per order type t, over the kept rows of a sample of the training folder,
    factor[t] = sum_i counts_train[i, t] / sum_i counts_kept[i, t]
the factor by which play's count of t falls short of what the model saw in training. The ablation arm CNT feeds play's counts x factor
(r3_trace.py, WARROOM_COUNTS_SCALE). Data, not a choice: types with no kept count get 1.
usage: python counts_factors.py [--xdir C:/WarRoomBot/data/x_uvu] [--every 6] [--out factors.json]"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import bot.imitate as I  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xdir", default="C:/WarRoomBot/data/x_uvu")
    ap.add_argument("--every", type=int, default=6)
    ap.add_argument("--out", default="counts_factors.json")
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.xdir, "*.npz")))[::a.every]
    T = I.T
    s_train, s_kept = np.zeros(T), np.zeros(T)
    rows = 0
    for f in files:
        d = np.load(f)
        typ = d["type"].astype(np.int64)
        keep, _ = I.keep_rows(d, typ)
        keep &= ~I.repeat_rows(d, typ, keep)
        if not keep.any():
            continue
        _, _, c_train = I.history_arrays(d)
        oh = np.zeros((len(typ), T))
        oh[np.arange(len(typ)), typ] = keep
        c_kept = np.concatenate([np.zeros((1, T)), np.cumsum(oh, 0)[:-1]])
        s_train += c_train[keep].sum(0)
        s_kept += c_kept[keep].sum(0)
        rows += int(keep.sum())
    fac = np.where(s_kept > 0, s_train / np.maximum(s_kept, 1e-9), 1.0)
    names = {v: k for k, v in I.OT.items()}
    out = dict(files=len(files), kept_rows=rows, total_train=float(s_train.sum()), total_kept=float(s_kept.sum()),
               factor=[round(float(x), 4) for x in fac], by_type={names.get(t, str(t)): round(float(fac[t]), 4) for t in range(T) if s_kept[t] > 0})
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps({k: out[k] for k in ("files", "kept_rows", "total_train", "total_kept")}), "ratio", round(out["total_train"] / out["total_kept"], 4))
    print(json.dumps(out["by_type"]))


if __name__ == "__main__":
    main()
