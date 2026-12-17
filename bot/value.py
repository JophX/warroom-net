"""The judge: how likely is this player to win from here? (30 Oct) Learned from replay outcomes, no rules about the game.

    python -m bot.value features MODEL_PT --data DIR --out DIR2 --shard I --shards N     # the model's view of each position
    python -m bot.value fit --out DIR2                                                  # learn and test the judge

Each decision of a game is read by the imitation model as the player's own view (fog included), with the plan hidden
and the "won" input the same for everyone (it would give the answer away). The model's core vector plus the game time
go through a small network that learns one thing: did this player win this game. Games the imitation model never
trained on (imitate.held_out) are never used to fit the judge either: they are the test. A judge is only worth
trusting if its numbers mean what they say, so the test reports calibration (of the moments it called 70%, how many
were won?) and how early it knows (ranking accuracy, AUC, per minute of game).
"""
import argparse
import glob
import os
import sys
import zlib

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import jobs  # noqa: E402
from bot.imitate import Data, Net, Streams, held_out, reset_state  # noqa: E402

EVERY = 8           # every 8th decision: neighbours say nearly the same


@torch.no_grad()
def features(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(a.model, map_location=dev, weights_only=False)
    net = Net(**ck["cfg"]).to(dev).eval()
    net.load_state_dict(ck["state"])
    files = [f for f in sorted(glob.glob(os.path.join(a.data, "*.npz")))
             if zlib.crc32(os.path.basename(f).encode()) % a.shards == a.shard and (held_out(os.path.basename(f).split("_")[0]) or a.every_train <= 1
             or zlib.crc32(os.path.basename(f).encode() + b"t") % a.every_train == 0)]
    os.makedirs(a.out, exist_ok=True)
    print(f"shard {a.shard}: {len(files)} games", flush=True)
    C, F, W, G = [], [], [], []
    for start in range(0, len(files), 50):
        chunk = files[start:start + 50]
        data = Data("", dev, files=chunk, split="val", maps=ck["cfg"].get("maps"), players=ck["cfg"].get("players"))
        frames = np.concatenate([np.load(f)["frame"].astype(np.int64) for f in chunk])
        fidx = data.t["fidx"].cpu().numpy()
        won = data.t["won"].cpu().numpy()
        gids = np.array([int(os.path.basename(f).split("_")[0]) for f in chunk])
        st, state = Streams(data.file_rows, 16, 16, np.random.default_rng(0), z_drop=0.0), None
        while True:
            idx, w, reset, zon, done = st.next()
            if done:
                break
            b = data.batch(idx.flatten().to(dev))
            b["z_on"] = torch.zeros(b["type"].shape[0], device=dev)     # no plan: it is taken from the game's own future
            b["won"] = torch.ones_like(b["won"])                        # the answer: the same for everyone
            b["pid"] = torch.zeros_like(b["pid"])                       # the position is judged, not who holds it
            state = reset_state(state, reset)
            with torch.autocast("cuda", torch.bfloat16, enabled=dev == "cuda"):
                c, _, _, _ = net.encode(b)
                c, state = net.remember(c, 16, 16, state)
            k = (w.flatten().to(dev) > 0).cpu().numpy()
            i = idx.flatten().numpy()[k]
            cc = c.float().cpu().numpy()[k]
            keep = i % EVERY == 0
            C.append(cc[keep].astype(np.float16)); F.append(frames[i[keep]]); W.append(won[i[keep]]); G.append(gids[fidx[i[keep]]])
        jobs.update(f"value_feat{a.shard}", f"Judge: reading positions (shard {a.shard})", start + len(chunk), len(files), "games")
    jobs.finish(f"value_feat{a.shard}")
    np.savez(os.path.join(a.out, f"feat_{a.shard}.npz"), c=np.concatenate(C), frame=np.concatenate(F), won=np.concatenate(W), gid=np.concatenate(G))
    print("done", flush=True)


def auc(y, s):
    order = np.argsort(s)
    r = np.empty(len(s)); r[order] = np.arange(1, len(s) + 1)
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / max(1, n0 * n1)


def fit(a):
    zs = [np.load(f) for f in sorted(glob.glob(os.path.join(a.out, "feat_*.npz")))]
    c = np.concatenate([z["c"] for z in zs]).astype(np.float32)
    fr = np.concatenate([z["frame"] for z in zs]).astype(np.float32)
    won = np.concatenate([z["won"] for z in zs]).astype(np.float32)
    gid = np.concatenate([z["gid"] for z in zs])
    test = np.array([held_out(str(g)) for g in gid])
    print(f"{len(c)} positions, {len(np.unique(gid))} games, {len(np.unique(gid[test]))} test games; won share {won.mean():.3f}", flush=True)
    x = np.concatenate([c, (fr / 3600.0)[:, None] / 10.0], 1)
    mu, sd = x[~test].mean(0), x[~test].std(0) + 1e-6
    x = torch.from_numpy((x - mu) / sd)
    y = torch.from_numpy(won)
    # a game's positions are all one outcome: part of the training games is kept aside to know when to stop
    tr_games = np.unique(gid[~test])
    dev_g = set(np.random.default_rng(0).choice(tr_games, max(1, len(tr_games) // 10), replace=False).tolist())
    dv = np.array([g in dev_g for g in gid]) & ~test
    tr = ~test & ~dv
    net = nn.Sequential(nn.Linear(x.shape[1], 128), nn.GELU(), nn.Dropout(0.2), nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.01)
    idx, best, best_state, bad = np.nonzero(tr)[0], 1e9, None, 0
    rng = np.random.default_rng(0)
    for ep in range(40):
        net.train()
        rng.shuffle(idx)
        for i in range(0, len(idx), 2048):
            j = idx[i:i + 2048]
            loss = nn.functional.binary_cross_entropy_with_logits(net(x[j]).squeeze(1), y[j])
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            d = float(nn.functional.binary_cross_entropy_with_logits(net(x[dv]).squeeze(1), y[dv]))
        print(f"  pass {ep + 1}: dev loss {d:.4f} (coin flip 0.6931)", flush=True)
        if d < best - 1e-4:
            best, best_state, bad = d, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 4:
                break
    net.load_state_dict(best_state)
    with torch.no_grad():
        p = torch.sigmoid(net(x[test]).squeeze(1)).numpy()
    t, ft, g = won[test], fr[test] / 3600.0, gid[test]
    print(f"TEST, {len(np.unique(g))} games never seen, {len(t)} positions:")
    print(f"  loss {float(nn.functional.binary_cross_entropy(torch.from_numpy(p), torch.from_numpy(t))):.4f} (coin flip 0.6931), AUC {auc(t, p):.3f}, called the winner {np.mean((p > 0.5) == (t > 0.5)):.3f}")
    print("  calibration (it said -> really won, positions):")
    for lo in np.arange(0, 1, 0.1):
        m = (p >= lo) & (p < lo + 0.1)
        if m.sum():
            print(f"    {lo:.1f}-{lo + 0.1:.1f} -> {t[m].mean():.3f}  ({int(m.sum())})")
    print("  how early it knows:")
    for lo, hi in ((0, 2), (2, 4), (4, 6), (6, 8), (8, 12), (12, 20), (20, 60)):
        m = (ft >= lo) & (ft < hi)
        if m.sum() > 50 and 0 < t[m].mean() < 1:
            print(f"    minute {lo:>2}-{hi:<2}: AUC {auc(t[m], p[m]):.3f}, called the winner {np.mean((p[m] > 0.5) == (t[m] > 0.5)):.3f}  ({int(m.sum())} positions)")
    torch.save({"state": net.state_dict(), "mu": mu, "sd": sd}, os.path.join(a.out, "judge.pt"))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("features")
    f.add_argument("model")
    f.add_argument("--data", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--shard", type=int, default=0)
    f.add_argument("--shards", type=int, default=1)
    f.add_argument("--every-train", type=int, default=3, help="use 1 in this many training games (all held-out games)")
    t = sub.add_parser("fit")
    t.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return features(a) if a.cmd == "features" else fit(a)


if __name__ == "__main__":
    sys.exit(main())
