"""Does the model play like the player it is told to be? (30 Oct, the blueprint's per-player imitation)

    python -m bot.player_test MODEL_PT [--data DIR] [--per-player 3] [--max-players 20]

Held-out games (imitate.held_out) of players the model has its own vector for. Each game goes through the model once
per candidate identity -- every test player, and "anyone" (0) -- teacher-forced: the decisions are the player's own.
Per game and candidate: the mean surprise (negative log-likelihood) of what the player really did, order type plus
the unit/building chosen. If the player vector carries the player's style, telling the model the right player makes
their real decisions least surprising: the true player should rank first among the candidates far above chance.
Reported: top-1 / top-3 rate of the true player, median rank, and the surprise with the true id vs "anyone".
"""
import argparse
import glob
import os
import random
import sys
from collections import defaultdict

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import jobs  # noqa: E402
from bot.imitate import (TEMPLATE, Data, Net, Streams, game_index, held_out, map_vocab, reset_state,  # noqa: E402
                         template_allowed)


@torch.no_grad()
def surprise(net, data: Data, pid: int, streams: int = 32, t: int = 16) -> np.ndarray:
    """Per file: summed NLL and decision count, with every row's player id set to pid."""
    tot = np.zeros((len(data.file_rows), 2))
    st, state = Streams(data.file_rows, streams, t, np.random.default_rng(0), z_drop=0.0), None
    while True:
        idx, w, reset, zon, done = st.next()
        if done:
            return tot
        b = data.batch(idx.flatten().to(data.device))
        b["z_on"] = zon.repeat_interleave(t).to(data.device)
        b["pid"] = torch.full_like(b["pid"], pid)
        state = reset_state(state, reset)
        with torch.autocast("cuda", torch.bfloat16, enabled=data.device == "cuda"):
            c, ents, m, xy = net.encode(b)
            c, state = net.remember(c, streams, t, state)
            typ = b["type"]
            tl = net.type_logits(c, b["omask"]).float().masked_fill(~b["omask"], -1e4)
            nll = -torch.log_softmax(tl, 1).gather(1, typ[:, None]).squeeze(1)
            is_t = torch.isin(typ, torch.tensor(sorted(TEMPLATE), device=typ.device)) & (b["tmpl"] >= 0)
            if is_t.any():
                B, L = b["valid"].shape
                out = net.heads(c, ents, m, xy, b["valid"], typ, b["tmpl"], torch.zeros(B, L, device=c.device), b.get("arg"))
                ml = out["tmpl"].float().masked_fill(~template_allowed(net, b, typ), -1e4)
                tn = -torch.log_softmax(ml, 1).gather(1, b["tmpl"].clamp(min=0)[:, None]).squeeze(1)
                nll = nll + torch.where(is_t, tn, torch.zeros_like(tn))
        keep = w.flatten().to(data.device) > 0
        f = b["fidx"][keep].cpu().numpy()
        np.add.at(tot[:, 0], f, nll[keep].float().cpu().numpy())
        np.add.at(tot[:, 1], f, 1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--data", default=r"C:\WarRoomBot\data\x_v5")
    ap.add_argument("--per-player", type=int, default=3)
    ap.add_argument("--max-players", type=int, default=20)
    a = ap.parse_args(argv)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(a.model, map_location=dev, weights_only=False)
    players = ck["cfg"].get("players") or []
    if not players:
        sys.exit("this model has no player vectors")
    net = Net(**ck["cfg"]).to(dev).eval()
    net.load_state_dict(ck["state"])
    index = {p: i + 1 for i, p in enumerate(players)}          # 0 = anyone
    gi = game_index()
    by_player = defaultdict(list)
    for f in sorted(glob.glob(os.path.join(a.data, "*.npz"))):
        gid, slot = os.path.basename(f)[:-4].split("_")
        if not held_out(gid):
            continue
        me = next((q for q in gi.get(gid, {}).get("players", []) if str(q.get("slot")) == slot), {})
        if me.get("id") in index:
            by_player[me["id"]].append(f)
    test = sorted((p for p, fs in by_player.items() if len(fs) >= a.per_player), key=lambda p: -len(by_player[p]))
    test = test[:a.max_players]
    files = [f for p in test for f in by_player[p][:a.per_player]]
    owner = [index[p] for p in test for _ in by_player[p][:a.per_player]]
    print(f"{len(test)} players with >= {a.per_player} held-out games, {len(files)} games", flush=True)
    data = Data(a.data, dev, files=files, split="val", maps=map_vocab(), players=players)
    cands = [0] + [index[p] for p in test]
    nll = {}
    for i, c in enumerate(cands):
        jobs.update("player_test", "Player test: one pass per identity", i, len(cands), "passes")
        s = surprise(net, data, c)
        nll[c] = s[:, 0] / np.maximum(s[:, 1], 1)
    jobs.finish("player_test")
    ranks, gain = [], []
    for j, own in enumerate(owner):
        scores = sorted(cands[1:], key=lambda c: nll[c][j])
        ranks.append(scores.index(own) + 1)
        gain.append(nll[0][j] - nll[own][j])
    ranks = np.array(ranks)
    n = len(cands) - 1
    print(f"true player's rank among {n} candidates: top-1 {np.mean(ranks == 1):.2f} (chance {1 / n:.2f}), "
          f"top-3 {np.mean(ranks <= 3):.2f} (chance {min(1, 3 / n):.2f}), median rank {np.median(ranks):.0f}")
    print(f"surprise per decision, anyone -> the true player: mean {np.mean([nll[0][j] for j in range(len(files))]):.3f} -> "
          f"{np.mean([nll[o][j] for j, o in enumerate(owner)]):.3f} (better in {np.mean(np.array(gain) > 0):.2f} of games)")
    rng = random.Random(0)
    wrong = [nll[rng.choice([c for c in cands[1:] if c != o])][j] for j, o in enumerate(owner)]
    print(f"surprise with a random other player's id: {np.mean(wrong):.3f}")


if __name__ == "__main__":
    sys.exit(main())
