"""Offline half of the 3 Nov parity audit, over a spread of x_uvu files (label-driven, no game needed).

    python tests/parity_3nov_offline.py X_DIR MODEL.pt [--every 6] [--out report.json]

Measures where what the live bot builds from its own state differs from what Data builds from the npz, on the rows
training samples (keep rows):
  - umask: unit_mask_of(d) (training) vs the extracted d["unit_mask"] (what the engine hands out live)
  - history: History fed ALL decisions (training: history_arrays) vs fed only the kept ones (the bot's own orders only
    exist when they took effect); counts, since, ltype
  - since stored in fp16 (training) vs fp32 (live)
  - z_done: training's prefix (arange < z_k) vs PlanState driven by the same kept orders
  - prev / gap: training (pace over kept rows) vs the bot's own bookkeeping (previous sent type, frames since it)
  - won (training: the game's result; play: 1), pid (cfg players), style (training: other games' logs; play: zeros when no style games)
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import imitate as I  # noqa: E402
from bot.imitate import OT, T, N_BO  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("xdir")
    ap.add_argument("model")
    ap.add_argument("--every", type=int, default=6)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.xdir, "*.npz")))[::a.every]
    n_tmpl, n_upg = I.vocab_sizes()
    R = dict(files=len(files), kept_rows=0, rows_all=0, umask_rows_differ=0, umask_ent_differ=0, umask_ent_total=0, counts_rows_differ=0,
             since_ent_differ=0, ltype_ent_differ=0, ent_total=0, since_fp16_ent_differ=0, since_fp16_max=0.0,
             zdone_rows_differ=0, zdone_max_abs=0, zdone_rows_differ_no_cancel=0, counts_sum_train=0.0, counts_sum_play=0.0, counts_abs_diff_sum=0.0, prev_rows_differ=0, gap_rows_differ=0, won0_rows=0, first_rows=0)
    gaps_sat = 0
    for f in files:
        d = np.load(f)
        n = len(d["type"])
        typ = d["type"].astype(np.int64)
        keep, _ = I.keep_rows(d, typ)
        rep = I.repeat_rows(d, typ, keep)
        keep &= ~rep
        kidx = np.nonzero(keep)[0]
        if not len(kidx):
            continue
        R["rows_all"] += n
        R["kept_rows"] += len(kidx)
        R["won0_rows"] += len(kidx) * int(int(d["won"]) == 0)
        # umask
        off = np.concatenate([[0], np.cumsum(d["ent_n"].astype(np.int64))])
        um_t = I.unit_mask_of(d) > 0
        um_e = d["unit_mask"] > 0
        diff = um_t != um_e
        for i in kidx:
            R["umask_ent_total"] += int(off[i + 1] - off[i])
            R["umask_ent_differ"] += int(diff[off[i]:off[i + 1]].sum())
            R["umask_rows_differ"] += int(diff[off[i]:off[i + 1]].any())
        # history: all decisions (training) vs only kept decisions (the bot's own orders)
        since, ltype, counts = I.history_arrays(d)
        h, ids = I.History(), d["ids"]
        us = I.units_of(d)
        s_k, l_k, c_k = {}, {}, {}
        for i in range(n):
            if keep[i]:
                s_, l_, c_ = h.features(ids[off[i]:off[i + 1]], int(d["frame"][i]))
                s_k[i], l_k[i], c_k[i] = s_, l_, c_
            row_ids = ids[off[i]:off[i + 1]]
            u = us[i][(us[i] >= 0) & (us[i] < len(row_ids))]
            if keep[i]:
                h.record(int(d["frame"][i]), int(typ[i]), row_ids[u])
        for i in kidx:
            sl = slice(off[i], off[i + 1])
            R["ent_total"] += int(off[i + 1] - off[i])
            R["since_ent_differ"] += int((s_k[i] != since[sl]).sum())
            R["ltype_ent_differ"] += int((l_k[i] != ltype[sl]).sum())
            R["counts_rows_differ"] += int((c_k[i] != counts[i]).any())
            R["counts_sum_train"] += float(counts[i].sum())
            R["counts_sum_play"] += float(c_k[i].sum())
            R["counts_abs_diff_sum"] += float(np.abs(c_k[i] - counts[i]).sum())
            s16 = since[sl].astype(np.float16).astype(np.float32)
            R["since_fp16_ent_differ"] += int((s16 != since[sl]).sum())
            R["since_fp16_max"] = max(R["since_fp16_max"], float(np.abs(s16 - since[sl]).max()))
        # z_done: training prefix vs PlanState driven by the kept orders (the plan is this game's own)
        bo, _ = I.plan_of(typ, d["tmpl"].astype(np.int64), keep, n_tmpl, n_upg)
        made = keep & np.isin(typ, [OT["construct"], OT["queue_unit"], OT["queue_upgrade"]]) & (d["tmpl"] >= 0)
        zk = np.minimum(np.concatenate([[0], np.cumsum(made)[:-1]]), N_BO)
        ps0 = I.PlanState(bo)
        for i in kidx:
            if ps0.first_open() != int(zk[i]):
                R["zdone_rows_differ_no_cancel"] += 1
            if made[i]:
                ps0.order(int(typ[i]), int(d["tmpl"][i]))
        ps = I.PlanState(bo)
        for i in kidx:
            k = ps.first_open()
            if k != int(zk[i]):
                R["zdone_rows_differ"] += 1
                R["zdone_max_abs"] = max(R["zdone_max_abs"], abs(k - int(zk[i])))
            ps.order(int(typ[i]), int(d["tmpl"][i]))
        # prev / gap: the bot's own bookkeeping (type of the last order it sent, frames since it; first = T, min(600, frame))
        fr = d["frame"].astype(np.int64)
        kf, kt = fr[kidx], typ[kidx]
        prev_play = np.concatenate([[T], kt[:-1]])
        gap_play = np.concatenate([[min(int(kf[0]), 600)], np.minimum(np.diff(kf), 600)])
        # training (_file_parts with pace)
        prev_tr = np.concatenate([[T], d["type"][:-1]]).astype(np.int64)
        gap_tr = np.concatenate([[min(int(fr[0]), 600)], np.minimum(np.diff(fr), 600)]).astype(np.float32)
        g2, p2 = gap_tr.copy(), prev_tr.copy()
        g2[kidx] = np.minimum(600, np.diff(np.concatenate([[max(0, int(kf[0]) - 600)], kf])))
        g2[kidx[0]] = min(int(kf[0]), 600)
        p2[kidx] = np.concatenate([[T], typ[kidx][:-1]])
        R["prev_rows_differ"] += int((p2[kidx] != prev_play).sum())
        R["gap_rows_differ"] += int((g2[kidx] != gap_play).sum())
    R["first_rows"] = R["files"]
    R["pct_zdone_rows_differ_no_cancel"] = round(100 * R["zdone_rows_differ_no_cancel"] / max(1, R["kept_rows"]), 3)
    for k in ("umask_rows_differ", "counts_rows_differ", "zdone_rows_differ", "prev_rows_differ", "gap_rows_differ"):
        R["pct_" + k] = round(100 * R[k] / max(1, R["kept_rows"]), 3)
    R["pct_since_ent_differ"] = round(100 * R["since_ent_differ"] / max(1, R["ent_total"]), 3)
    R["pct_ltype_ent_differ"] = round(100 * R["ltype_ent_differ"] / max(1, R["ent_total"]), 3)
    R["pct_since_fp16_ent_differ"] = round(100 * R["since_fp16_ent_differ"] / max(1, R["ent_total"]), 3)
    R["pct_umask_ent_differ"] = round(100 * R["umask_ent_differ"] / max(1, R["umask_ent_total"]), 3)
    R["pct_won0_rows"] = round(100 * R["won0_rows"] / max(1, R["kept_rows"]), 2)
    # style: play with no style games gives zeros; training's k=0 rows go through the encoder
    try:
        pol = I.Policy(a.model, seed=0, temperature=0.8)
        from bot.style import K_MAX, TOKENS
        with torch.no_grad():
            v = pol.net.style_enc(torch.zeros(1, K_MAX, TOKENS, 3, dtype=torch.long, device=pol.dev), torch.zeros(1, dtype=torch.long, device=pol.dev))
        R["style_enc_k0_norm"] = float(v.norm())
        R["style_enc_k0_max_abs"] = float(v.abs().max())
        R["style_play_input_norm"] = 0.0
    except Exception as e:
        R["style_error"] = f"{type(e).__name__}: {e}"[:200]
    print(json.dumps(R, indent=1))
    if a.out:
        json.dump(R, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
