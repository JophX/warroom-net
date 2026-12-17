"""(4 Nov) A trained model's construct rotation drawn after its click and reading it: a head-only fine-tune (DESIGN_NOTES
4 Nov, rotation).

v6_s3w drew a construct's rotation before its click, from the context alone (angle_head(ctx)): the same rotations came out
in both bases (rotated mass -90: 0.37, 0: 0.13, 90: 0.11, 135: 0.10 in each) while the pros' differ (left base 0.08 at
113-203 deg, right base 0.59 at 90-180), and live War Factories in the left base faced away from the enemy (5 of 7 at
23-111 deg; pros there 3%). Net(angle_loc=True) draws the click first and gives the rotation what the net has at the
click (Net.point_features): the AlphaStar order, each argument head reading the arguments drawn before it. This module
gives a trained model that and changes nothing else. The trunk stays frozen, so a construct's context (heads()'
ctx_angle) and its click's features are fixed numbers: they are computed once, over whole games through the memory as
evaluation runs them (cache), and only the two rotation layers (angle_head, angle_loc_in) are fitted on them (tune), with
losses()' rotation terms (0.5 CE of the bin + 2 |offset - residual|). angle_loc_in's last layer starts at zero, so before
the first step the tuned model is its parent exactly (tests/test_angle_loc.py).

    python -m bot.angle_tune lists --init M --data D --out L.json    the manifest's split (check_manifest reads every file)
    python -m bot.angle_tune cache --init M --data D --lists L.json --out C --part 3/30
    python -m bot.angle_tune tune  --init M --cache C --out NEW.pt
    python -m bot.angle_tune eval  --model NEW.pt --cache C --maps MAPS --out E.json
    python -m bot.angle_tune check --model NEW.pt --data D --lists L.json --cache C --files 4
    python -m bot.angle_tune reps  --maps MAPS --map "!1v1 cxn 3 oils" --cache C a.rep ...   (live games against the pros)

Rows: a construct of a known template with its click (angle_rows of an angle_loc model). Each game is read twice, with its
plan (z on, as a game with a plan plays) and without (z off, as Policy(plan=None) plays); the two copies share the game's
weight. A train game weighs its manifest weight (weighted_order's expected visits), a row its keyframe weight (all 1 unless
KEYFRAMES). Early stopping reads an inner split of the TRAIN games (by game id hash); the held-out games and players of
the manifest are never read by the fit. Base and facing (eval, reps) are measurements only: nothing here is a rule of the
policy. Own base = the start nearest the median of a seat's construct clicks; front = the building's local +x
(place_rules: the exit is centre + (cos a, sin a) * offset); it faces the enemy when its front is within 90 deg of the
direction to the enemy's start.
"""
from __future__ import annotations

import argparse
import glob
import gzip
import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from bot import imitate as I
from bot import jobs

KEYS = ("ctx", "pf", "ang", "tmpl", "x", "y", "kw", "fi", "ord", "z", "lp0", "off0")
TUNED = ("angle_head.", "angle_loc_in.")


def _md5(p: str) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _load(path: str, angle_loc: bool | None = None):
    """(ck, cfg, net): a checkpoint, its cfg (angle_loc set when given) and its Net, eval mode, the data flags set."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = dict(ck["cfg"])
    grow = angle_loc is True and not cfg.get("angle_loc")      # a parent without the layer: only angle_loc_in is new
    if angle_loc is not None:
        cfg["angle_loc"] = angle_loc
    I.set_data_flags(cfg)
    net = I.Net(**cfg)
    res = net.load_state_dict(ck["state"], strict=not grow)
    if grow:
        new = sorted(k for k in net.state_dict() if k.startswith("angle_loc_in."))
        if res.unexpected_keys or sorted(res.missing_keys) != new:
            raise RuntimeError(f"warm start: missing {res.missing_keys}, unexpected {res.unexpected_keys} (only {new} may be new)")
    net.eval()
    return ck, cfg, net


def _names() -> list:
    return [t[0] for t in I._vocab_json("templates.json")]


# ---------------------------------------------------------------- lists (PC)

def make_lists(init: str, data_dir: str, out: str, stage: int = 2) -> None:
    """The manifest's split for `stage` (bot.dataset.apply_manifest: the trainer's own call, which checks every file's md5),
    with each file's md5, weight, game and map, and the game index entries of those games (Data reads map, cash and seat
    there): a host gets these two files and the npz, nothing else."""
    from bot import dataset
    cfg = torch.load(init, map_location="cpu", weights_only=False)["cfg"]
    _, train, val_game, val_player, weights = dataset.apply_manifest(data_dir, [], 10 ** 9, stage=stage)
    man = json.load(open(os.path.join(data_dir, "DATA_MANIFEST.json"), encoding="utf-8"))["files"]
    idx = I.game_index()
    files = {}
    for split, fs in (("train", train), ("val_game", val_game), ("val_player", val_player)):
        for f in fs:
            n = os.path.basename(f)
            files[n] = {"split": split, "md5": man[n]["md5"], "w": float(weights.get(f, 1.0)), "gid": str(man[n]["gid"]),
                        "map": (idx.get(str(man[n]["gid"])) or {}).get("map")}
    games = {f["gid"]: idx[f["gid"]] for f in files.values() if f["gid"] in idx}
    missing = sorted({f["gid"] for f in files.values()} - set(games))
    if missing:
        raise SystemExit(f"{len(missing)} games of the split are not in the index ({missing[:3]})")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"stage": stage, "init": init, "init_md5": _md5(init), "n_tmpl": cfg["n_tmpl"], "files": files}, f)
    with open(out[:-5] + ".index.json", "w", encoding="utf-8") as f:
        json.dump({"games": games}, f)
    by = defaultdict(int)
    for v in files.values():
        by[v["split"]] += 1
    print(f"stage {stage}: {dict(by)} files, {len(games)} games -> {out}", flush=True)


# ---------------------------------------------------------------- cache (host)

@torch.no_grad()
def cache_part(init: str, data_dir: str, lists: str, out: str, part: int, nparts: int, chunk: int = 8) -> str:
    """One part (every nparts-th file of the sorted list) of the cache: per construct row the parent's context and the
    click's point_features, the label, and the parent's own rotation (log-probabilities and offsets, the 'before')."""
    ck, cfg, net = _load(init)
    L = json.load(open(lists, encoding="utf-8"))
    names = sorted(L["files"])
    n_tmpl, _ = I.vocab_sizes()
    if n_tmpl != cfg["n_tmpl"]:
        raise SystemExit(f"vocab has {n_tmpl} templates, the model {cfg['n_tmpl']}: wrong WARROOM_VOCAB")
    mine = list(range(part, len(names), nparts))
    bad = [names[i] for i in mine if _md5(os.path.join(data_dir, names[i])) != L["files"][names[i]]["md5"]]
    if bad:
        raise SystemExit(f"{len(bad)} files differ from the manifest md5 ({bad[:3]})")
    acc = {k: [] for k in KEYS}
    stub = SimpleNamespace(angle_loc=True)       # angle_rows of an angle_loc model: with a known template and a click
    job = f"angle_cache_{part:02d}"
    # (4 Nov: "angle_tune cache reports no progress") progress every step, in MB of the part's files:
    # a part was one chunk, so its record was written once, at the end, and removed at once; and one 3.2 MB game among
    # 50-200 KB ones is most of a part's work, which a count of files hides
    sizes = [os.path.getsize(os.path.join(data_dir, names[j])) / 2 ** 20 for j in mine]
    total_mb, done_mb, label = max(sum(sizes), 1e-6), 0.0, f"angle cache part {part + 1}/{nparts}"
    jobs.update(job, label, 0.0, total_mb, "MB")
    t0 = time.time()
    for i in range(0, len(mine), chunk):
        fis = mine[i:i + chunk]
        chunk_mb = sum(sizes[i:i + chunk])
        data = I.Data(data_dir, "cpu", files=[os.path.join(data_dir, names[j]) for j in fis], split="val", maps=cfg["maps"],
                      players=cfg.get("players"))
        I.check_data_for(net, data)
        n_rows = max(1, sum(len(r) for r in data.file_rows))      # each z pass walks every kept row once
        for zi, (z, z_drop) in enumerate(((1, 0.0), (0, 1.0))):
            seen, got = defaultdict(int), 0
            # one stream a game (eval_batches' 32 would compute 32 x 16 rows a step for the chunk's few games)
            for b, enc in I.eval_batches(net, data, streams=len(fis), z_drop=z_drop):
                got += int(b["type"].shape[0])
                jobs.update(job, label, done_mb + chunk_mb * (zi + min(got, n_rows) / n_rows) / 2, total_mb, "MB")
                c, ents, m, xy = enc
                typ = b["type"]
                rows = torch.nonzero(I.angle_rows(stub, b, typ)).squeeze(1)
                if not len(rows):
                    continue
                B, Lr = b["valid"].shape
                out_ = net.heads(c, ents, m, xy, b["valid"], typ, b["tmpl"], torch.zeros(B, Lr), b.get("arg"), need_loc=False)
                pt = torch.stack([b["x"], b["y"]], 1).float()[rows]
                acc["ctx"].append(out_["ctx_units"][rows].float().numpy())
                acc["pf"].append(net.point_features(m[rows], ents[rows], xy[rows], b["valid"][rows], pt).float().numpy())
                acc["lp0"].append(torch.log_softmax(out_["angle"][rows].float(), -1).numpy())
                acc["off0"].append(out_["angle_off"][rows].float().numpy())
                acc["ang"].append(b["angle"][rows].double().numpy())      # (as losses() bins it: the label's own precision)
                for k_, v_ in (("x", b["x"]), ("y", b["y"]), ("kw", b["kw"])):
                    acc[k_].append(v_[rows].float().numpy())
                acc["tmpl"].append(b["tmpl"][rows].numpy().astype(np.int32))
                gfi = np.array([fis[int(f)] for f in b["fidx"][rows]], np.int32)
                acc["fi"].append(gfi)
                o = np.zeros(len(rows), np.int32)
                for r, f in enumerate(gfi):            # a file's rows come in its order (one stream walks one game)
                    o[r] = seen[int(f)]
                    seen[int(f)] += 1
                acc["ord"].append(o)
                acc["z"].append(np.full(len(rows), z, np.int8))
        del data
        done, done_mb = min(i + chunk, len(mine)), done_mb + chunk_mb
        jobs.update(job, label, done_mb, total_mb, "MB")
        print(f"part {part}: {done}/{len(mine)} files, {sum(len(a) for a in acc['ang'])} rows, {time.time() - t0:.0f} s", flush=True)
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f"part_{part:03d}_of_{nparts:03d}.npz")
    cat = {k: (np.concatenate(v) if v else np.zeros((0,), np.float32)) for k, v in acc.items()}
    np.savez(path + ".tmp.npz", **cat)
    os.replace(path + ".tmp.npz", path)
    jobs.finish(job)
    return path


def load_cache(cache: str, lists: str | None = None):
    parts = sorted(glob.glob(os.path.join(cache, "part_*_of_*.npz")))
    if not parts:
        raise SystemExit(f"no cache parts in {cache}")
    nparts = {int(os.path.basename(p).split("_of_")[1][:3]) for p in parts}
    if len(nparts) != 1 or len(parts) != next(iter(nparts)):
        raise SystemExit(f"cache {cache}: {len(parts)} parts of {nparts}")
    zs = [z for z in (np.load(p) for p in parts) if z["ang"].size]      # (a part without a construct row has none)
    cat = {k: np.concatenate([z[k] for z in zs]) for k in KEYS}
    L = json.load(open(lists or os.path.join(cache, "lists.json"), encoding="utf-8"))
    return cat, L


# ---------------------------------------------------------------- tune

def _inner(gid: str, frac: float) -> bool:
    return int(hashlib.md5(("angle-inner-" + gid).encode()).hexdigest()[:8], 16) % 10000 < frac * 10000


def _rot_loss(net, ctx, pf, ang, w):
    """losses()' rotation terms on cached rows: 0.5 CE(bin) + 2 |offset at the label bin - residual|, weighted means.
    Returns (loss, the CE part)."""
    lg, off = net.angle_from(ctx, pf)
    k = I.angle_bin(ang)
    ce = F.cross_entropy(lg.float(), k, reduction="none")
    ws = w.sum().clamp(min=1e-9)
    loss = 0.5 * (ce * w).sum() / ws
    if off is not None:
        l1 = 2 * (off.float().gather(1, k[:, None]).squeeze(1) - I.angle_residual(ang, k)).abs()
        loss = loss + (l1 * w).sum() / ws
    return loss, (ce * w).sum() / ws


def tune(init: str, cache: str, out: str, lr: float = 1e-3, wd: float = 0.01, bs: int = 512, epochs: int = 100,
         patience: int = 8, inner: float = 0.1, seed: int = 0, threads: int = 8) -> dict:
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    ck, cfg, net = _load(init, angle_loc=True)
    cat, L = load_cache(cache)
    names = sorted(L["files"])
    if L.get("init_md5") and L["init_md5"] != _md5(init):
        raise SystemExit("the cache was made from another parent")
    meta = [L["files"][names[i]] for i in cat["fi"]]
    is_tr = np.array([m_["split"] == "train" for m_ in meta])
    inn = np.array([_inner(m_["gid"], inner) for m_ in meta]) & is_tr
    fit = is_tr & ~inn
    w = torch.from_numpy(np.array([m_["w"] for m_ in meta], np.float32) * cat["kw"].astype(np.float32) * 0.5)
    ctx, pf = torch.from_numpy(cat["ctx"]), torch.from_numpy(cat["pf"])
    ang = torch.from_numpy(cat["ang"].astype(np.float64))
    params = [p for n, p in net.named_parameters() if n.startswith(TUNED)]
    for n, p in net.named_parameters():
        p.requires_grad_(n.startswith(TUNED))
    before = {k: v.clone() for k, v in net.state_dict().items() if not k.startswith(TUNED)}
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    fit_i, inn_i = torch.from_numpy(np.nonzero(fit)[0]), torch.from_numpy(np.nonzero(inn)[0])
    print(f"rows: fit {len(fit_i)}, inner {len(inn_i)} (train games {len({m_['gid'] for m_, t in zip(meta, is_tr) if t})}), "
          f"held-out {int((~is_tr).sum())} (not read)", flush=True)

    def inner_loss():
        with torch.no_grad():
            return [float(v) for v in _rot_loss(net, ctx[inn_i], pf[inn_i], ang[inn_i], w[inn_i])]
    l0 = inner_loss()
    best, best_ep, best_state, hist, bad = l0[0], 0, {k: v.clone() for k, v in net.state_dict().items() if k.startswith(TUNED)}, [], 0
    print(f"epoch 0 (the parent): inner loss {l0[0]:.4f}, CE {l0[1]:.4f}", flush=True)
    g = torch.Generator().manual_seed(seed)
    job = "angle_tune_" + os.path.basename(os.path.dirname(os.path.abspath(out)))
    t0 = time.time()
    for ep in range(1, epochs + 1):
        perm = fit_i[torch.randperm(len(fit_i), generator=g)]
        tl = []
        for s in range(0, len(perm), bs):
            ix = perm[s:s + bs]
            loss, _ = _rot_loss(net, ctx[ix], pf[ix], ang[ix], w[ix])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tl.append(float(loss.detach()))
        li = inner_loss()
        hist.append({"epoch": ep, "train": float(np.mean(tl)), "inner": li[0], "inner_ce": li[1]})
        if li[0] < best - 1e-5:
            best, best_ep, bad = li[0], ep, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items() if k.startswith(TUNED)}
        else:
            bad += 1
        jobs.update(job, f"angle tune lr {lr:g} (ends early after {patience} passes without a better inner loss)", ep, epochs,
                    "passes")
        print(f"epoch {ep}: train {hist[-1]['train']:.4f}, inner {li[0]:.4f} (CE {li[1]:.4f}), best {best:.4f} at {best_ep}, "
              f"{time.time() - t0:.0f} s", flush=True)
        if bad >= patience:
            break
    jobs.finish(job)
    sd = net.state_dict()
    sd.update(best_state)
    net.load_state_dict(sd)
    for k, v in net.state_dict().items():           # the trunk is the parent's, bit for bit
        if not k.startswith(TUNED) and not torch.equal(v, before[k]):
            raise RuntimeError(f"{k} changed in a head-only tune")
    info = {"parent": init, "parent_md5": _md5(init), "stage": L.get("stage"), "lr": lr, "wd": wd, "bs": bs, "inner_frac": inner,
            "seed": seed, "epoch": best_ep, "inner_loss_parent": l0[0], "inner_ce_parent": l0[1], "inner_loss": best,
            "inner_ce": next((h["inner_ce"] for h in hist if h["epoch"] == best_ep), l0[1]), "history": hist,
            "rows_fit": int(len(fit_i)), "rows_inner": int(len(inn_i)), "tuned": list(TUNED), "date": time.strftime("%Y-%m-%d %H:%M"),
            "why": "DESIGN_NOTES 4 Nov (rotation): the rotation drawn after the click and reading it; head-only, trunk frozen"}
    cfg_out = dict(ck["cfg"])
    cfg_out["angle_loc"] = True
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    save = {k: v for k, v in ck.items() if k not in ("cfg", "state")}
    save.update({"cfg": cfg_out, "state": net.state_dict(), "angle_tune": info})
    torch.save(save, out + ".tmp")
    os.replace(out + ".tmp", out)
    print(f"-> {out}: epoch {best_ep}, inner loss {l0[0]:.4f} -> {best:.4f}", flush=True)
    return info


# ---------------------------------------------------------------- measurements (no rule of the policy)

def map_starts(maps_dir: str, map_name: str):
    """A map's start positions (world units) and play size, from its parsed json (warroom.maps.landmarks)."""
    for p in glob.glob(os.path.join(maps_dir, "*.json")):
        try:
            d = json.load(open(p, encoding="utf-8"))
        except Exception:
            continue
        if str(d.get("file", "")).lower() == (map_name + ".map").lower() and d.get("starts"):
            st = [d["starts"][k] for k in sorted(d["starts"], key=int)]
            return np.array(st, float), (float(d["play"]["x1"]), float(d["play"]["y1"]))
    return None, None


def _wrap(d):
    return (np.asarray(d, float) + 180.0) % 360.0 - 180.0


def base_name(t: str) -> str:
    """A USA general's building as the plain one (AirF_AmericaWarFactory: AmericaWarFactory), for grouping only."""
    return t.split("_", 1)[1] if t.split("_", 1)[0] in ("Lazr", "SupW", "AirF") else t


def _side(starts, own: int) -> str:
    return "L" if starts[own][0] < starts[1 - own][0] else "R"


def seat_bases(points_by_seat: dict, starts) -> dict:
    """{seat: own start index}: the start nearest the median of the seat's construct clicks (world units)."""
    out = {}
    for s, pts in points_by_seat.items():
        med = np.median(np.asarray(pts, float), 0)
        out[s] = int(np.argmin(((starts - med) ** 2).sum(1)))
    return out


CENTRES = np.arange(I.ANGLE_BINS) * 360.0 / I.ANGLE_BINS


def _summ(items: list, with_model: bool) -> dict:
    """items: dicts with deg (label or played angle), ed (enemy direction, deg), and optionally p0/p1 (16 probabilities) and
    nll0/nll1. The pros'/the bot's histogram over the bins, the facing share, and the models' expected ones."""
    k = np.array([int(round(it["deg"] / 22.5)) % I.ANGLE_BINS for it in items])
    hist = np.bincount(k, minlength=I.ANGLE_BINS) / max(1, len(k))
    d = np.array([_wrap(it["deg"] - it["ed"]) for it in items])
    r = {"n": len(items), "hist": [round(float(v), 4) for v in hist], "face90": float(np.mean(np.abs(d) < 90)) if len(d) else None,
         "face45": float(np.mean(np.abs(d) < 45)) if len(d) else None, "at_m45": float(hist[14]), "bins1_5": float(hist[1:6].sum())}
    if with_model:
        for tag in ("p0", "p1"):
            if items and tag in items[0]:
                P = np.stack([it[tag] for it in items])
                face = np.array([P[i][np.abs(_wrap(CENTRES - it["ed"])) < 90].sum() for i, it in enumerate(items)])
                mean = P.mean(0)
                r[tag] = {"mean": [round(float(v), 4) for v in mean], "face90": float(face.mean()), "at_m45": float(mean[14]),
                          "bins1_5": float(mean[1:6].sum()), "tv": float(0.5 * np.abs(mean - hist).sum())}
        for tag in ("nll0", "nll1"):
            if items and tag in items[0]:
                r[tag] = float(np.mean([it[tag] for it in items]))
    return r


def _table(groups: dict, title: str, min_n: int = 5) -> list:
    lines = [f"== {title}",
             f"{'template':28s} base    n | pro: face  -45  b1-5 | before: nll  face  -45  b1-5   tv | after: nll  face  -45  b1-5   tv"]
    for (t, b), r in sorted(groups.items(), key=lambda kv: (kv[0][0] != "ALL", -kv[1]["n"], kv[0])):
        if r["n"] < min_n and t != "ALL":
            continue
        s = f"{t:28s} {b:4s} {r['n']:4d} |      {r['face90']:.2f} {r['at_m45']:.2f} {r['bins1_5']:.2f} |"
        for tag, nl in (("p0", "nll0"), ("p1", "nll1")):
            if tag in r:
                q = r[tag]
                s += f"   {r.get(nl, float('nan')):9.3f}  {q['face90']:.2f} {q['at_m45']:.2f} {q['bins1_5']:.2f} {q['tv']:.2f} |"
        lines.append(s)
    return lines


@torch.no_grad()
def evaluate(model: str, cache: str, maps_dir: str, out: str | None = None, focus: str = "!1v1 cxn 3 oils") -> dict:
    """The tuned model against its parent on the cached rows: rotation NLL (CE of the bin) by split, plan and map; on the
    focus map per template x base: the pros' rotations, each model's expected ones, the facing share, the share at the -45
    default (bin 14) and at 23-111 deg (bins 1-5), and the total variation between the model's mean and the pros'."""
    ck, cfg, net = _load(model)
    if not getattr(net, "angle_loc", False):
        raise SystemExit(f"{model} has no angle_loc")
    cat, L = load_cache(cache)
    names = sorted(L["files"])
    tn = _names()
    ctx, pf = torch.from_numpy(cat["ctx"]), torch.from_numpy(cat["pf"])
    lp1 = torch.cat([torch.log_softmax(net.angle_from(ctx[s:s + 4096], pf[s:s + 4096])[0].float(), -1)
                     for s in range(0, len(ctx), 4096)]).numpy()
    lp0 = cat["lp0"]
    k = np.round(cat["ang"].astype(np.float64) / (2 * math.pi / I.ANGLE_BINS)).astype(np.int64) % I.ANGLE_BINS
    nll0, nll1 = -lp0[np.arange(len(k)), k], -lp1[np.arange(len(k)), k]
    meta = [L["files"][names[i]] for i in cat["fi"]]
    split = np.array([m_["split"] for m_ in meta])
    mp = np.array([m_.get("map") or "" for m_ in meta])
    held = split != "train"
    inn = np.array([_inner(m_["gid"], ck.get("angle_tune", {}).get("inner_frac", 0.1)) for m_ in meta]) & ~held
    z = cat["z"].astype(bool)
    res = {"model": model, "parent": ck.get("angle_tune", {}).get("parent"), "nll": {}}
    sets = {"focus held-out": held & (mp == focus), "focus train": ~held & (mp == focus), "focus all": mp == focus,
            "family held-out": held, "family inner (early stop)": inn, "family fit": ~held & ~inn,
            "focus val_game": (split == "val_game") & (mp == focus), "focus val_player": (split == "val_player") & (mp == focus)}
    lines = ["== rotation NLL (CE of the 16 bins, mean over rows): before (parent) -> after (tuned)"]
    for nm, sel in sets.items():
        for zt, zs in (("plan", z), ("no plan", ~z)):
            s = sel & zs
            if s.any():
                res["nll"][f"{nm} / {zt}"] = {"n": int(s.sum()), "before": float(nll0[s].mean()), "after": float(nll1[s].mean())}
                lines.append(f"  {nm:28s} {zt:8s} n {int(s.sum()):6d}: {nll0[s].mean():.4f} -> {nll1[s].mean():.4f}")
    starts, (pw, ph) = map_starts(maps_dir, focus)
    if starts is None:
        raise SystemExit(f"no start positions for {focus} in {maps_dir}")
    foc = np.nonzero(mp == focus)[0]
    pts = defaultdict(list)
    for i in foc:
        if z[i]:
            pts[int(cat["fi"][i])].append((cat["x"][i] * pw, cat["y"][i] * ph))
    own = seat_bases(pts, starts)
    P0, P1 = np.exp(lp0), np.exp(lp1)
    res["tables"] = {}
    for nm, sel in (("held-out", held), ("train (fitted on)", ~held)):
        for zt, zs in (("plan", z), ("no plan", ~z)):
            groups = defaultdict(list)
            for i in foc[(sel & zs)[foc]]:
                o = own[int(cat["fi"][i])]
                px, py = cat["x"][i] * pw, cat["y"][i] * ph
                ex, ey = starts[1 - o]
                it = {"deg": math.degrees(float(cat["ang"][i])), "ed": math.degrees(math.atan2(ey - py, ex - px)),
                      "p0": P0[i], "p1": P1[i], "nll0": float(nll0[i]), "nll1": float(nll1[i])}
                b = _side(starts, o)
                groups[(base_name(tn[int(cat["tmpl"][i])]), b)].append(it)
                groups[("ALL", b)].append(it)
            summ = {key: _summ(v, True) for key, v in groups.items()}
            res["tables"][f"{focus} {nm} / {zt}"] = {f"{t}|{b}": v for (t, b), v in summ.items()}
            lines += _table(summ, f"{focus}, {nm} rows, {zt}")
    print("\n".join(lines), flush=True)
    if out:
        with open(out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
        with open(out[:-5] + ".txt", "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    return res


@torch.no_grad()
def check(model: str, data_dir: str, lists: str, cache: str, n_files: int = 4, threads: int = 8) -> float:
    """The cache against the real path: the tuned model through eval_batches and heads(point=label_point) as evaluate and
    losses() run it, on n_files held-out files; each row's log-probabilities against the ones from the cached features.
    Returns the largest difference."""
    torch.set_num_threads(threads)
    ck, cfg, net = _load(model)
    cat, L = load_cache(cache, lists)
    names = sorted(L["files"])
    pick = [n for n in names if L["files"][n]["split"] != "train"][:n_files]
    want = {}
    ctx, pf = torch.from_numpy(cat["ctx"]), torch.from_numpy(cat["pf"])
    for r in range(len(cat["fi"])):
        if names[int(cat["fi"][r])] in pick:
            want[(names[int(cat["fi"][r])], int(cat["z"][r]), int(cat["ord"][r]))] = r
    data = I.Data(data_dir, "cpu", files=[os.path.join(data_dir, n) for n in pick], split="val", maps=cfg["maps"], players=cfg.get("players"))
    worst, n = 0.0, 0
    for zt, z_drop in ((1, 0.0), (0, 1.0)):
        seen = defaultdict(int)
        for b, enc in I.eval_batches(net, data, streams=32, z_drop=z_drop):     # (32: not the cache's, on purpose)
            c, ents, m, xy = enc
            typ = b["type"]
            rows = torch.nonzero(I.angle_rows(net, b, typ)).squeeze(1)
            if not len(rows):
                continue
            B, Lr = b["valid"].shape
            out_ = net.heads(c, ents, m, xy, b["valid"], typ, b["tmpl"], torch.zeros(B, Lr), b.get("arg"), need_loc=False,
                             point=I.label_point(net, b))
            lp = torch.log_softmax(out_["angle"][rows].float(), -1)
            for j, r in enumerate(rows.tolist()):
                f = pick[int(b["fidx"][r])]
                key = (f, zt, seen[f])
                seen[f] += 1
                ci = want.get(key)
                if ci is None:
                    raise RuntimeError(f"row {key} is not in the cache")
                lc = torch.log_softmax(net.angle_from(ctx[ci:ci + 1], pf[ci:ci + 1])[0].float(), -1)[0]
                worst = max(worst, float((lc - lp[j]).abs().max()))
                n += 1
    print(f"check: {n} rows of {len(pick)} held-out files (plan and no plan), largest |log p (cache) - log p (real path)| = {worst:.2e}", flush=True)
    if n != sum(1 for k_ in want):
        raise RuntimeError(f"{n} rows on the real path, {len(want)} in the cache")
    return worst


# ---------------------------------------------------------------- live games (replays)

def replay_constructs(path: str):
    """(frame, player, template id, angle deg, (x, y) world) of every DOZER_CONSTRUCT in a replay: what the game received."""
    from warroom import replay as RP
    data = open(path, "rb").read()
    if path.endswith(".gz"):
        data = gzip.decompress(data)
    rep = RP.read_header(path, data)
    cmds, _ = RP.parse_commands(data, rep.header_size)
    out = []
    for c in cmds:
        if c.type != 1049:
            continue
        ints, reals, loc = c.ints(), [v for t, v in c.args if t == RP.ARG_REAL], c.first(RP.ARG_LOC)
        if ints and reals and loc is not None:
            out.append((c.frame, c.player, int(ints[0]), math.degrees(reals[-1]), (float(loc[0]), float(loc[1]))))
    return out


def replays(paths: list, maps_dir: str, map_name: str, cache: str | None = None, out: str | None = None) -> dict:
    """Live games: each construct the bot sent, per building and base, against the pros' rotations (the cache's label rows
    of map_name, all splits) — the histogram, the facing share, the share at -45 and at 23-111 deg."""
    starts, _ = map_starts(maps_dir, map_name)
    ids = {int(r[2]): r[0] for r in I._vocab_json("templates.json")}
    groups = defaultdict(list)
    for p in paths:
        cs = [c for c in replay_constructs(p) if "America" in ids.get(c[2], "")]
        per = defaultdict(list)
        for c in cs:
            per[c[1]].append(c)
        own = seat_bases({pl: [c[4] for c in v] for pl, v in per.items()}, starts)
        for pl, v in per.items():
            o = own[pl]
            for c in v:
                ex, ey = starts[1 - o]
                it = {"deg": c[3], "ed": math.degrees(math.atan2(ey - c[4][1], ex - c[4][0]))}
                groups[(base_name(ids[c[2]]), _side(starts, o))].append(it)
                groups[("ALL", _side(starts, o))].append(it)
    res = {"bot": {f"{t}|{b}": _summ(v, False) for (t, b), v in groups.items()}, "replays": [os.path.basename(p) for p in paths]}
    if cache:
        cat, L = load_cache(cache)
        names, tn = sorted(L["files"]), _names()
        _, (pw, ph) = map_starts(maps_dir, map_name)
        foc = [i for i in range(len(cat["fi"])) if L["files"][names[int(cat["fi"][i])]].get("map") == map_name and cat["z"][i]]
        pts = defaultdict(list)
        for i in foc:
            pts[int(cat["fi"][i])].append((cat["x"][i] * pw, cat["y"][i] * ph))
        own = seat_bases(pts, starts)
        pro = defaultdict(list)
        for i in foc:
            o = own[int(cat["fi"][i])]
            ex, ey = starts[1 - o]
            px, py = cat["x"][i] * pw, cat["y"][i] * ph
            it = {"deg": math.degrees(float(cat["ang"][i])), "ed": math.degrees(math.atan2(ey - py, ex - px))}
            pro[(base_name(tn[int(cat["tmpl"][i])]), _side(starts, o))].append(it)
            pro[("ALL", _side(starts, o))].append(it)
        res["pros"] = {f"{t}|{b}": _summ(v, False) for (t, b), v in pro.items()}
    lines = [f"== {len(paths)} replays on {map_name}: the bot's constructs against the pros' (training rows)",
             f"{'template':28s} base | bot:   n  face   -45  b1-5 | pros:    n  face   -45  b1-5"]
    for key in sorted(res["bot"], key=lambda k_: (not k_.startswith("ALL|"), -res["bot"][k_]["n"], k_)):
        r = res["bot"][key]
        t, b = key.split("|")
        q = res.get("pros", {}).get(key)
        s = f"{t:28s} {b:4s} | {r['n']:6d}  {r['face90']:.2f}  {r['at_m45']:.2f}  {r['bins1_5']:.2f} |"
        if q:
            s += f" {q['n']:7d}  {q['face90']:.2f}  {q['at_m45']:.2f}  {q['bins1_5']:.2f}"
        lines.append(s)
    print("\n".join(lines), flush=True)
    if out:
        with open(out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bot.angle_tune", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("lists"); a.add_argument("--init", required=True); a.add_argument("--data", required=True)
    a.add_argument("--out", required=True); a.add_argument("--stage", type=int, default=2)
    a = sub.add_parser("cache"); a.add_argument("--init", required=True); a.add_argument("--data", required=True)
    a.add_argument("--lists", required=True); a.add_argument("--out", required=True); a.add_argument("--part", default="0/1")
    a.add_argument("--threads", type=int, default=4); a.add_argument("--chunk", type=int, default=8)
    a = sub.add_parser("tune"); a.add_argument("--init", required=True); a.add_argument("--cache", required=True)
    a.add_argument("--out", required=True); a.add_argument("--lr", type=float, default=1e-3); a.add_argument("--wd", type=float, default=0.01)
    a.add_argument("--bs", type=int, default=512); a.add_argument("--epochs", type=int, default=100)
    a.add_argument("--patience", type=int, default=8); a.add_argument("--inner", type=float, default=0.1)
    a.add_argument("--seed", type=int, default=0); a.add_argument("--threads", type=int, default=8)
    a = sub.add_parser("eval"); a.add_argument("--model", required=True); a.add_argument("--cache", required=True)
    a.add_argument("--maps", required=True); a.add_argument("--out", default=None); a.add_argument("--map", default="!1v1 cxn 3 oils")
    a.add_argument("--threads", type=int, default=8)
    a = sub.add_parser("check"); a.add_argument("--model", required=True); a.add_argument("--data", required=True)
    a.add_argument("--lists", required=True); a.add_argument("--cache", required=True); a.add_argument("--files", type=int, default=4)
    a.add_argument("--threads", type=int, default=8)
    a = sub.add_parser("reps"); a.add_argument("--maps", required=True); a.add_argument("--map", default="!1v1 cxn 3 oils")
    a.add_argument("--cache", default=None); a.add_argument("--out", default=None); a.add_argument("paths", nargs="+")
    args = ap.parse_args(argv)
    if args.cmd == "lists":
        make_lists(args.init, args.data, args.out, args.stage)
    elif args.cmd == "cache":
        torch.set_num_threads(args.threads)
        i, n = (int(v) for v in args.part.split("/"))
        print(cache_part(args.init, args.data, args.lists, args.out, i, n, args.chunk), flush=True)
    elif args.cmd == "tune":
        tune(args.init, args.cache, args.out, args.lr, args.wd, args.bs, args.epochs, args.patience, args.inner, args.seed, args.threads)
    elif args.cmd == "eval":
        torch.set_num_threads(args.threads)
        evaluate(args.model, args.cache, args.maps, args.out, args.map)
    elif args.cmd == "check":
        w = check(args.model, args.data, args.lists, args.cache, args.files, args.threads)
        return 0 if w < 1e-3 else 1
    elif args.cmd == "reps":
        replays(args.paths, args.maps, args.map, args.cache, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
