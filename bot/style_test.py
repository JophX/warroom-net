"""Does a style read from a few games make the model play like that player? (30 Oct, v8; players it never saw)

    python -m bot.style_test MODEL_PT [--data DIR] [--shots 5] [--eval 3] [--max-players 24]

Only players held out of training entirely (style.held_out_player). Per player: `shots` of their games give the style
(their raw order logs, bot/style.py), up to `eval` OTHER games of theirs are scored. Every scored game goes through
the model once per candidate style -- this player's, each other test player's, none -- teacher-forced on the
player's own decisions, with the game's plan shown and hidden. Per game and candidate: the mean surprise (negative
log-likelihood) of the order type plus the unit/building chosen. If the style carries how this person plays, their
own few games make their other games least surprising: rank 1 among the candidates far above chance.
"""
import argparse
import glob
import os
import sys
from collections import defaultdict

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import jobs  # noqa: E402
from bot.imitate import TEMPLATE, Data, Net, Streams, game_index, map_vocab, reset_state, template_allowed  # noqa: E402
from bot.style import held_out_player, logs_of  # noqa: E402


@torch.no_grad()
def surprise(net, data: Data, tok, k: int, plan: bool, streams: int = 32, t: int = 16) -> np.ndarray:
    tot = np.zeros((len(data.file_rows), 2))
    st, state = Streams(data.file_rows, streams, t, np.random.default_rng(0), z_drop=0.0), None
    tok_t = torch.as_tensor(tok, device=data.device)[None]
    k_t = torch.tensor([k], device=data.device)
    while True:
        idx, w, reset, zon, done = st.next()
        if done:
            return tot
        b = data.batch(idx.flatten().to(data.device))
        n = b["type"].shape[0]
        b["z_on"] = torch.full((n,), 1.0 if plan else 0.0, device=data.device)
        b["style_tok_u"], b["style_k_u"] = tok_t, k_t
        b["style_inv"] = torch.zeros(n, dtype=torch.long, device=data.device)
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
    ap.add_argument("--shots", type=int, default=5)
    ap.add_argument("--eval", type=int, default=3)
    ap.add_argument("--max-players", type=int, default=24)
    a = ap.parse_args(argv)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(a.model, map_location=dev, weights_only=False)
    if not ck["cfg"].get("style"):
        sys.exit("this model has no style encoder")
    net = Net(**ck["cfg"]).to(dev).eval()
    net.load_state_dict(ck["state"])
    gi = game_index()
    by = defaultdict(list)
    for f in sorted(glob.glob(os.path.join(a.data, "*.npz"))):
        gid, slot = os.path.basename(f)[:-4].split("_")
        me = next((q for q in gi.get(gid, {}).get("players", []) if str(q.get("slot")) == slot), {})
        if held_out_player(me.get("id")):
            by[me["id"]].append(f)
    test = sorted((p for p, fs in by.items() if len(fs) >= a.shots + 1), key=lambda p: -len(by[p]))[:a.max_players]
    rng = np.random.default_rng(0)
    shots, evals, owner = {}, [], []
    for p in test:
        fs = list(by[p])
        rng.shuffle(fs)
        shots[p] = fs[:a.shots]
        for f in fs[a.shots:a.shots + a.eval]:
            evals.append(f)
            owner.append(p)
    print(f"{len(test)} players never trained on (>= {a.shots + 1} games), {len(evals)} games scored, "
          f"style from {a.shots} other games each", flush=True)
    data = Data(a.data, dev, files=evals, split="val", maps=ck["cfg"].get("maps"))
    styles = {p: logs_of(shots[p]) for p in test}
    styles["none"] = (styles[test[0]][0] * 0, 0)
    cands = test + ["none"]
    res = {}
    total = 2 * len(cands)
    for plan in (False, True):
        nll = {}
        for i, c in enumerate(cands):
            jobs.update("style_test", "Style test: one pass per style", (1 if plan else 0) * len(cands) + i, total, "passes")
            s = surprise(net, data, *styles[c], plan=plan)
            nll[c] = s[:, 0] / np.maximum(s[:, 1], 1)
        res[plan] = nll
    jobs.finish("style_test")
    for plan in (False, True):
        nll = res[plan]
        ranks = np.array([sorted(test, key=lambda c: nll[c][j]).index(o) + 1 for j, o in enumerate(owner)])
        own = np.array([nll[o][j] for j, o in enumerate(owner)])
        none = nll["none"]
        other = np.array([np.mean([nll[c][j] for c in test if c != o]) for j, o in enumerate(owner)])
        print(f"plan {'shown' if plan else 'hidden'}: own style ranks 1st in {np.mean(ranks == 1):.2f} of games "
              f"(chance {1 / len(test):.2f}), top-3 {np.mean(ranks <= 3):.2f} (chance {3 / len(test):.2f}), median rank "
              f"{np.median(ranks):.0f}/{len(test)} | surprise per decision: own {own.mean():.3f}, others' {other.mean():.3f}, "
              f"none {none.mean():.3f} (own beats none in {np.mean(own < none):.2f} of games)", flush=True)


if __name__ == "__main__":
    sys.exit(main())
