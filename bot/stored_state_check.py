"""Guard for the learner's stored states (bot/online.py, 31 Oct): with the weights unchanged, each chunk replayed from its
stored state, in shuffled order on one reused Policy (as a learner process does), must give the log-probabilities of
the one sequential pass.  python -m bot.stored_state_check MODEL GAME.pkl [chunk]"""
import pickle
import sys
import zlib

import numpy as np
import torch

from bot.online import Scored, restore, snapshot


def main() -> int:
    model, path = sys.argv[1], sys.argv[2]
    chunk = int(sys.argv[3]) if len(sys.argv) > 3 else 32
    torch.set_num_threads(1)
    args = dict(device="cpu", temperature=0.8, map_name="!1v1 cxn 3 oils", upgrade_mask=True, button_rules=True)
    game = pickle.load(open(path, "rb"))
    pol = Scored(model, **args)
    seq, chunks, cur = [], [], None
    with torch.no_grad():
        for i, x in enumerate(game):
            if cur is None:
                cur = [i, None, len(seq), 0, snapshot(pol)]
            pol.replay_one(pickle.loads(zlib.decompress(x["obs"])), x["trace"])
            if pol.c is None:
                continue
            seq.append(float(pol.lp))
            cur[3] += 1
            if cur[3] == chunk:
                cur[1] = i + 1
                chunks.append(cur); cur = None
        if cur is not None and cur[3]:
            cur[1] = len(game)
            chunks.append(cur)
    other = Scored(model, **args)
    worst = 0.0
    with torch.no_grad():
        for j in np.random.default_rng(0).permutation(len(chunks)):
            i0, i1, n0, cnt, snap = chunks[j]
            restore(other, snap)
            got = []
            for x in game[i0:i1]:
                other.replay_one(pickle.loads(zlib.decompress(x["obs"])), x["trace"])
                if other.c is not None:
                    got.append(float(other.lp))
            assert len(got) == cnt, (j, len(got), cnt)
            worst = max(worst, float(np.abs(np.array(got) - np.array(seq[n0:n0 + cnt])).max()))
    print(f"{len(chunks)} chunks of {chunk}, {len(seq)} decisions: worst difference from the sequential pass {worst:.1e}")
    return 0 if worst < 1e-5 else 1


if __name__ == "__main__":
    sys.exit(main())
