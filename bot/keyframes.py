"""Keyframe weights (Wen et al. 2021, "Keyframe-Focused Visual Imitation Learning"), 30 Oct.

    python -m bot.keyframes fit   [--files 1500]      # train the copycat on top players' training files
    python -m bot.keyframes write                     # a weight per training row of every file: <npz>.kw.npy
    python -m bot.keyframes show  [--files 250]       # distribution + the highest/lowest-weight rows in plain words

Why: 18-20% of top players' orders re-issue the previous order. The interface proof showed those re-clicks change the
game, so they stay in the data (no dropping); but trained on them unweighted, the model learns "next = same" and the
bot loops. Wen et al.: train a "copycat" that sees ONLY past actions, and weight each row by how badly the copycat
predicts it (its action prediction error, APE): rows a habit explains count less, rows where the player changed
course count more. Nothing is deleted.

The copycat sees, for the last K decisions: order type, frames since the one before, and whether each repeated its
predecessor's units / point or target. It predicts the current row's type, "same units as the previous order" and
"same point/target as the previous order". No observation input: it can explain habit, never the situation.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import imitate as I, jobs, obs_spec as S  # noqa: E402

DATA = r"C:\WarRoomBot\data\all_maps_v4"
MODEL = r"C:\WarRoomBot\models\keyframes_copycat.pt"
NO_GAP = False               # (review G-3) the copycat without the time-since-last-order input: is a macro order
                             # "explained" by the clock alone? `--no-gap` fits and shows that variant (its own model file)
K = 8
T = len(S.ORDERS)
GAP_BINS = np.array([0, 5, 10, 20, 40, 80, 160, 320, 640])
W_MIN, W_MAX = 0.2, 5.0
FEAT = K * (T + len(GAP_BINS) + 2)


def sequences(d) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The training rows of one file, in order: (row index, type, same_units, same_point) each relative to the previous
    TRAINING row (the data the model learns from)."""
    typ = d["type"].astype(np.int64)
    keep, _ = I.keep_rows(d, typ)
    if I.COLLAPSE_REPEATS:
        keep &= ~I.repeat_rows(d, typ, keep)
    rows = np.nonzero(keep)[0]
    off = np.concatenate([[0], np.cumsum(d["ent_n"])])
    ids = d["ids"]
    units = I.units_of(d)
    tgt, xs, ys = d["target"], d["x"], d["y"]
    uset, tset = [], []
    for r in rows:
        u = frozenset(int(ids[off[r] + x]) for x in units[r] if 0 <= x < d["ent_n"][r])
        t = int(tgt[r])
        tid = int(ids[off[r] + t]) if 0 <= t < d["ent_n"][r] else -1
        uset.append(u)
        tset.append((tid, round(float(xs[r]), 2), round(float(ys[r]), 2)))
    same_u = np.array([i > 0 and uset[i] == uset[i - 1] and len(uset[i]) > 0 for i in range(len(rows))], np.int64)
    same_p = np.array([i > 0 and tset[i] == tset[i - 1] and tset[i] != (-1, -1.0, -1.0) for i in range(len(rows))], np.int64)
    return rows, typ[rows], same_u, same_p


def features(fr: np.ndarray, typ: np.ndarray, same_u: np.ndarray, same_p: np.ndarray) -> np.ndarray:
    """Per row: the K previous decisions (type one-hot, gap bucket one-hot, same-units, same-point), newest first."""
    n = len(typ)
    gap = np.concatenate([[640], np.diff(fr)])
    gb = np.clip(np.searchsorted(GAP_BINS, gap, side="right") - 1, 0, len(GAP_BINS) - 1)
    per = np.zeros((n, T + len(GAP_BINS) + 2), np.float32)
    per[np.arange(n), typ] = 1
    if not NO_GAP:
        per[np.arange(n), T + gb] = 1
    per[:, -2] = same_u
    per[:, -1] = same_p
    out = np.zeros((n, K, per.shape[1]), np.float32)
    for k in range(1, K + 1):
        out[k:, k - 1] = per[:-k] if n > k else out[k:, k - 1]
    return out.reshape(n, -1)


class Copycat(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(FEAT, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU())
        self.order_type = nn.Linear(256, T)
        self.same = nn.Linear(256, 2)

    def forward(self, x):
        h = self.body(x)
        return self.order_type(h), self.same(h)


def ape(net: Copycat, x: torch.Tensor, typ: torch.Tensor, su: torch.Tensor, sp: torch.Tensor) -> torch.Tensor:
    """Action prediction error per row: cross-entropy of the type + the two "same as before" bits."""
    lt, ls = net(x)
    ce = nn.functional.cross_entropy(lt, typ, reduction="none")
    bce = nn.functional.binary_cross_entropy_with_logits(ls, torch.stack([su, sp], 1).float(), reduction="none").sum(1)
    return ce + bce


def load(files: list[str]):
    X, Y, U, P = [], [], [], []
    for k, f in enumerate(files):
        d = np.load(f)
        if int(d["top"]) != 1:
            continue
        rows, typ, su, sp = sequences(d)
        if len(rows) < 2:
            continue
        X.append(features(d["frame"][rows].astype(np.int64), typ, su, sp))
        Y.append(typ), U.append(su), P.append(sp)
        jobs.update("keyframes", "Keyframes: reading games", k + 1, len(files), "files")
    return (torch.from_numpy(np.concatenate(X)), torch.from_numpy(np.concatenate(Y)),
            torch.from_numpy(np.concatenate(U)), torch.from_numpy(np.concatenate(P)))


def train_files(n: int) -> list[str]:
    gid = lambda f: os.path.basename(f).split("_")[0]
    fs = [f for f in sorted(glob.glob(os.path.join(DATA, "*.npz"))) if not I.held_out(gid(f))]
    rng = np.random.default_rng(0)
    return [fs[i] for i in rng.permutation(len(fs))[:n]]


def fit(n_files: int, epochs: int = 4):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    X, Y, U, P = load(train_files(n_files))
    net = Copycat().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    n = len(Y)
    steps = epochs * (n // 1024 + 1)
    s = 0
    for ep in range(epochs):
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, 1024):
            j = perm[i:i + 1024]
            loss = ape(net, X[j].to(dev), Y[j].to(dev), U[j].to(dev), P[j].to(dev)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(j)
            s += 1
            jobs.update("keyframes", "Keyframes: training the copycat (past actions only)", s, steps, "steps")
        print(f"epoch {ep + 1}: mean APE {tot / n:.3f} over {n:,} rows", flush=True)
    jobs.finish("keyframes")
    os.makedirs(os.path.dirname(MODEL), exist_ok=True)
    torch.save(net.state_dict(), model_path())
    return net


def weights_of(net: Copycat, d, dev: str = "cpu") -> tuple[np.ndarray, np.ndarray]:
    """(training row indices, weight per row): APE / its mean over the file, clipped to [W_MIN, W_MAX], mean 1 again."""
    rows, typ, su, sp = sequences(d)
    if len(rows) == 0:
        return rows, np.zeros(0, np.float32)
    x = torch.from_numpy(features(d["frame"][rows].astype(np.int64), typ, su, sp)).to(dev)
    with torch.no_grad():
        a = ape(net, x, torch.from_numpy(typ).to(dev), torch.from_numpy(su).to(dev), torch.from_numpy(sp).to(dev)).cpu().numpy()
    w = np.clip(a / max(1e-6, a.mean()), W_MIN, W_MAX)
    return rows, (w / w.mean()).astype(np.float32)


def write():
    """<npz>.kw.npy beside every file: a weight per row (1 for rows training doesn't use), read by imitate.Data when
    imitate.KEYFRAMES is on."""
    net = Copycat()
    net.load_state_dict(torch.load(model_path(), map_location="cpu"))
    net.eval()
    files = sorted(glob.glob(os.path.join(DATA, "*.npz")))
    for k, f in enumerate(files):
        d = np.load(f)
        w = np.ones(len(d["type"]), np.float32)
        rows, wr = weights_of(net, d)
        w[rows] = wr
        np.save(f + ".kw.npy", w)
        jobs.update("keyframes", "Keyframes: writing a weight per row", k + 1, len(files), "files")
    jobs.finish("keyframes")
    print(f"wrote {len(files)} weight files")


def model_path() -> str:
    return MODEL.replace(".pt", "_nogap.pt") if NO_GAP else MODEL


def show(n_files: int):
    net = Copycat()
    net.load_state_dict(torch.load(model_path(), map_location="cpu"))
    net.eval()
    from bot import bridge as B
    names = [t[0] for t in B.templates()]
    ws, ex = [], []
    for f in train_files(n_files):
        d = np.load(f)
        if int(d["top"]) != 1:
            continue
        rows, w = weights_of(net, d)
        rows2, typ, su, sp = sequences(d)
        ws.append(w)
        for r, wi, t, a, b in zip(rows, w, typ, su, sp):
            tm = names[int(d["tmpl"][r])][-22:] if d["tmpl"][r] >= 0 else ""
            ex.append((float(wi), f"{os.path.basename(f)} {int(d['frame'][r]) / 60:6.1f}s {S.ORDERS[t]} {tm}"
                       f"{' (same units as before)' if a else ''}{' (same point/target as before)' if b else ''}"))
    w = np.concatenate(ws)
    print(f"{len(w):,} rows: weight percentiles 5/25/50/75/95 = {np.percentile(w, [5, 25, 50, 75, 95]).round(2)}; "
          f"at the floor {np.mean(w <= W_MIN + 1e-6):.1%}, at the cap {np.mean(w >= W_MAX - 1e-6):.1%}")
    ex.sort()
    print("LOWEST weights (habit explains them):")
    for wi, s in ex[:15]:
        print(f"   {wi:5.2f}  {s}")
    print("HIGHEST weights (a change of course):")
    for wi, s in ex[-15:]:
        print(f"   {wi:5.2f}  {s}")
    rep = np.array([("(same units as before)" in s and "(same point/target as before)" in s) for _, s in ex])
    wv = np.array([wi for wi, _ in ex])
    print(f"share of the loss on exact repeats (same units + same point): unweighted {rep.mean():.1%} -> weighted {wv[rep].sum() / wv.sum():.1%}")
    for t in ("construct", "queue_unit", "queue_upgrade", "move", "stop", "attack_object"):
        m = np.array([f" {t} " in s_ for _, s_ in ex])
        if m.any():
            print(f"   mean weight of {t:14s}: {wv[m].mean():.2f}  (n={m.sum():,}; above 3: {np.mean(wv[m] > 3):.1%})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit", "show", "write"])
    ap.add_argument("--files", type=int, default=1500)
    ap.add_argument("--no-gap", action="store_true")
    a = ap.parse_args()
    NO_GAP = a.no_gap
    if a.cmd == "fit":
        fit(a.files)
    elif a.cmd == "show":
        show(a.files)
    else:
        write()
