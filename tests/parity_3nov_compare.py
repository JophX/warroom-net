"""Part B comparator of the 3 Nov parity audit: live play batch (parity_3nov_play.py pkl) vs the training batch of the npz row.

    python tests/parity_3nov_compare.py PLAY_DIR X_DIR MODEL.pt --out report.json

For each pkl (gid, slot, takeover frame F) the x_uvu row with frame F is turned into a batch by Data.batch (what training
sees; style_book=None, so no style input) and compared with decisions[0]["b"] (what Net.encode got in play). Per tensor:
exact-match share over rows, max abs diff, first examples. Also reports the 'extra' play inputs that training builds
differently (z_on, style, pid, map, cash, won, plan) and the final-order-mask check of the pro's label type.
"""
import argparse
import glob
import json
import os
import pickle
import sys
from collections import defaultdict

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import imitate as I  # noqa: E402


def cmp(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return False, float("inf"), f"shape {a.shape} vs {b.shape}"
    a64, b64 = a.astype(np.float64), b.astype(np.float64)
    eq = (a64 == b64) | (np.isnan(a64) & np.isnan(b64))
    if eq.all():
        return True, 0.0, ""
    d = np.abs(np.where(eq, 0, a64 - b64))
    w = np.argwhere(~eq)[0]
    return False, float(np.nanmax(np.where(np.isfinite(d), d, 1e30))), f"at {w.tolist()} play={a[tuple(w)]} train={b[tuple(w)]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("play")
    ap.add_argument("xdir")
    ap.add_argument("model")
    ap.add_argument("--out", default="")
    ap.add_argument("--decisions", type=int, default=1)
    a = ap.parse_args()
    ck = torch.load(a.model, map_location="cpu", weights_only=False)
    maps = (ck.get("cfg") or {}).get("maps") if isinstance(ck, dict) else None
    players = list((ck.get("cfg") or {}).get("players") or []) if isinstance(ck, dict) else []
    ENT_AXIS = ("ent", "umask", "etmpl", "since", "ltype", "valid")
    ents = defaultdict(int)
    tot = defaultdict(lambda: {"rows": 0, "exact": 0, "max": 0.0, "ex": []})
    rows_info = []
    for pk in sorted(glob.glob(os.path.join(a.play, "*.pkl"))):
        rec = pickle.load(open(pk, "rb"))
        if not rec["decisions"] or rec["decisions"][0]["b"] is None:
            continue
        f = os.path.join(a.xdir, f"{rec['gid']}_{rec['slot']}.npz")
        z = np.load(f)
        fr = z["frame"].astype(np.int64)
        D = I.Data(a.xdir, "cpu", files=[f], split="train", maps=maps, players=players, style_book=None)
        for k, dec in enumerate(rec["decisions"][:a.decisions]):
            hit = np.nonzero(fr == dec["frame"])[0]
            if k == 0 and not len(hit):
                rows_info.append({"pk": os.path.basename(pk), "no_row_at": dec["frame"]})
                break
            if not len(hit):
                continue
            tb = D.batch(torch.tensor([int(hit[0])]))
            tb = {kk: v.cpu().numpy() for kk, v in tb.items()}
            pb = dict(dec["b"])
            tag = os.path.basename(pk)[:-4]
            # entities are matched by object id (the two sides can list different objects)
            off = np.concatenate([[0], np.cumsum(z["ent_n"].astype(np.int64))])
            ids_t = z["ids"][off[hit[0]]:off[hit[0] + 1]].astype(np.int64)
            ids_p = np.asarray(dec["obs"]["ids"]).astype(np.int64)
            pos_p = {int(v): j for j, v in enumerate(ids_p)}
            pos_t = {int(v): j for j, v in enumerate(ids_t)}
            com = [v for v in pos_t if v in pos_p]
            ip, it = np.array([pos_p[v] for v in com], np.int64), np.array([pos_t[v] for v in com], np.int64)
            ents["rows"] += 1
            ents["train_entities"] += len(ids_t)
            ents["play_entities"] += len(ids_p)
            ents["common"] += len(com)
            ents["play_ghost_entities"] += int((pb["ent"][0][:, 10] > 0).sum())
            ents["train_ghost_entities"] += int((tb["ent"][0][:, 10] > 0).sum())
            ents["rows_with_own_plan"] += int(rec.get("plan_gid") == rec["gid"])
            ents["rows_same_id_set"] += int(set(pos_p) == set(pos_t))
            ent_t = tb["ent"][0]
            for v in set(pos_t) - set(pos_p):
                r_, g_ = int(round(float(ent_t[pos_t[v], 1]))), int(ent_t[pos_t[v], 10] > 0)
                ents[f"only_train_rel{r_}_ghost{g_}"] += 1
            for v in set(pos_p) - set(pos_t):
                r_, g_ = int(round(float(pb["ent"][0][pos_p[v], 1]))), int(pb["ent"][0][pos_p[v], 10] > 0)
                ents[f"only_play_rel{r_}_ghost{g_}"] += 1
            if len(com):
                e_p = np.nan_to_num(pb["ent"][0][ip].astype(np.float32), posinf=60.0)
                ok, mx, ex = cmp(e_p.astype(np.float16).astype(np.float32), ent_t[it])
                t = tot["ent[common ids] play fp32->fp16 vs train"]
                t["rows"] += 1; t["exact"] += int(ok); t["max"] = max(t["max"], mx)
                if not ok and len(t["ex"]) < 3:
                    t["ex"].append(f"{tag} {ex}")
                # per feature column: how many common entities differ
                for c in range(e_p.shape[1]):
                    nd = int((e_p.astype(np.float16).astype(np.float32)[:, c] != ent_t[it][:, c]).sum())
                    ents[f"col{c}_differs"] += nd
                for name in ENT_AXIS:
                    if name in pb and name in tb:
                        pb[name] = pb[name][:, ip]
                        tb[name] = tb[name][:, it]
            for name in sorted(set(pb) | set(tb)):
                if name not in pb or name not in tb:
                    t = tot[name]
                    t.setdefault("only", set()).add("play" if name in pb else "train")
                    continue
                ok, mx, ex = cmp(pb[name], tb[name])
                if name in ("z_bo", "z_cum") and rec.get("plan_gid") == rec["gid"]:
                    t2 = tot[name + " [rows where the play plan IS this game's own plan]"]
                    t2["rows"] += 1; t2["exact"] += int(ok); t2["max"] = max(t2["max"], mx)
                    if not ok and len(t2["ex"]) < 3:
                        t2["ex"].append(f"{tag}[{k}] {ex}")
                t = tot[name]
                t["rows"] += 1
                t["exact"] += int(ok)
                t["max"] = max(t["max"], mx)
                if not ok and len(t["ex"]) < 3:
                    t["ex"].append(f"{tag}[{k}] {ex}")
            # the pro's label vs the final play-time order mask
            tl = dec.get("type_logits")
            if tl is not None:
                lab = int(z["type"][hit[0]])
                t = tot["_label_type_allowed_by_final_mask"]
                t["rows"] += 1
                t["exact"] += int(np.isfinite(tl.reshape(-1)[lab]) and tl.reshape(-1)[lab] > -1e8)
                t["max"] = 0.0
    out = {"_entities": dict(ents)}
    out.update({n: {"rows": v["rows"], "exact": v["exact"], "pct_exact": round(100 * v["exact"] / max(1, v["rows"]), 1), "max_abs": v["max"],
               "examples": v["ex"], "only_in": sorted(v.get("only", []))} for n, v in tot.items()})
    print(json.dumps({"rows_info": rows_info, "tensors": out}, indent=1)[:12000])
    if a.out:
        json.dump({"rows_info": rows_info, "tensors": out}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
