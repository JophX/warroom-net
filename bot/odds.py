"""Does the bot weigh options as the pros do? (29 Oct: asked: where the bot's 9% for an extra Dozer came from
when almost no pro makes one on Vendetta.)

    python -m bot.odds --model C:\\WarRoomBot\\models\\v3\\best.pt --data C:\\WarRoomBot\\data\\all_maps_v3

On held-out games (a fixed 5% by game id), the model follows each top player's game in order (memory carried, the
game's own plan given) and, before each decision, gives its chances for every order type. Reported:
- each order type: the model's average chance for it against how often the pros gave it (on the same decisions);
- the extra-Dozer spot: right after the first Dozer in the first 30 s, the model's chance of another Dozer against
  what the pros did there (Vendetta: 5 of 218, 2.3%).
Chances are the model's own (temperature 1); play sharpens them (temperature 0.5).
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
from collections import defaultdict

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import imitate as I, obs_spec as S  # noqa: E402

GAME_TIME = S.SCALAR.index("game_time")


def run(model: str, data: str, map_name: str | None, max_files: int) -> dict:
    ck = torch.load(model, map_location="cuda", weights_only=False)
    net = I.Net(**ck["cfg"]).cuda().eval()
    net.load_state_dict(ck["state"])
    gid = lambda f: os.path.basename(f).split("_")[0]
    files = []
    for f in sorted(glob.glob(os.path.join(data, "*.npz"))):
        if not I.held_out(gid(f)):
            continue
        if map_name and I.game_index().get(gid(f), {}).get("map") != map_name:
            continue
        if int(np.load(f)["top"]) == 1:
            files.append(f)
    files = files[:max_files]
    d = I.Data(data, "cuda", files=files, split="val", maps=ck["cfg"].get("maps"))
    names = [n[0] for n in __import__("bot.bridge", fromlist=["templates"]).templates()]
    dozers = torch.tensor([i for i, n in enumerate(names) if "Dozer" in n and "Debris" not in n], device="cuda")
    pred = defaultdict(float)
    real = defaultdict(int)
    n_rows = 0
    spot_model, spot_real = [], []
    # walk the games in order (also for models without memory, so "the previous decision" is known)
    streams, t = 32, 16
    st = I.Streams(d.file_rows, streams, t, np.random.default_rng(0), z_drop=0.0)
    state = None
    last = [None] * streams                # per slot: (type, tmpl) of the previous decision, and Dozers so far
    seen_dozer = [0] * streams
    with torch.no_grad():
        while True:
            idx, w, reset, zon, done = st.next()
            if done:
                break
            for s in range(streams):
                if reset[s]:
                    last[s], seen_dozer[s] = None, 0
            b = d.batch(idx.flatten().cuda())
            b["z_on"] = zon.repeat_interleave(t).cuda()
            with torch.autocast("cuda", torch.bfloat16):
                c, ents, m, xy = net.encode(b)
                if getattr(net, "memory", False):
                    state = I.reset_state(state, reset)
                    c, state = net.remember(c, streams, t, state)
                tl = net.type_logits(c, b["omask"]).float().masked_fill(~b["omask"], -1e4)
            p = torch.softmax(tl, -1)
            # the chance of a Dozer, given a train order (template head, conditioned on that type)
            qt = torch.full((len(c),), I.OT["queue_unit"], device="cuda")
            with torch.autocast("cuda", torch.bfloat16):
                out = net.heads(c, ents, m, xy, b["valid"], qt, torch.full_like(qt, -1), torch.zeros_like(b["valid"], dtype=c.dtype))
            allowed = I.template_allowed(net, b, qt)
            ptm = torch.softmax(out["tmpl"].float().masked_fill(~allowed, -1e4), -1)
            p_dozer = p[:, I.OT["queue_unit"]] * ptm[:, dozers].sum(1)
            typ, tmpl = b["type"].cpu().numpy(), b["tmpl"].cpu().numpy()
            gt = b["scalars"][:, GAME_TIME].cpu().numpy()
            pc, pdz = p.cpu().numpy(), p_dozer.cpu().numpy()
            dz = set(dozers.tolist())
            for s in range(streams):
                for k in range(t):
                    if not w[s, k]:
                        continue
                    r = s * t + k
                    n_rows += 1
                    for o in range(I.T):
                        pred[o] += float(pc[r, o])
                    real[int(typ[r])] += 1
                    prev = last[s]
                    if prev and prev[0] == I.OT["queue_unit"] and prev[1] in dz and seen_dozer[s] == 1 and gt[r] < 30:
                        spot_model.append(float(pdz[r]))
                        spot_real.append(int(typ[r] == I.OT["queue_unit"] and int(tmpl[r]) in dz))
                    if typ[r] == I.OT["queue_unit"] and int(tmpl[r]) in dz:
                        seen_dozer[s] += 1
                    last[s] = (int(typ[r]), int(tmpl[r]))
    return {"files": len(files), "rows": n_rows, "pred": {o: pred[o] / max(1, n_rows) for o in range(I.T)},
            "real": {o: real[o] / max(1, n_rows) for o in range(I.T)}, "spot_model": spot_model, "spot_real": spot_real}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m bot.odds")
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default=r"C:\WarRoomBot\data\all_maps_v3")
    ap.add_argument("--map", default="[RANK] Vendetta ZH v1", help="'' for every map")
    ap.add_argument("--files", type=int, default=400)
    a = ap.parse_args(argv)
    r = run(a.model, a.data, a.map or None, a.files)
    print(f"{a.model}: {r['files']} held-out top-player games, {r['rows']} decisions" + (f" on {a.map}" if a.map else ""))
    print(f"{'order type':28s} {'model':>7s} {'pros':>7s}")
    for o in sorted(range(I.T), key=lambda o: -r["real"][o]):
        if r["real"][o] >= 0.001 or r["pred"][o] >= 0.001:
            print(f"{S.ORDERS[o]:28s} {r['pred'][o]:7.1%} {r['real'][o]:7.1%}")
    sm, sr = r["spot_model"], r["spot_real"]
    if sm:
        print(f"\nRight after the first Dozer (first 30 s), another Dozer: model {np.mean(sm):.1%} (its own chance, "
              f"T=1), pros {np.mean(sr):.1%} ({sum(sr)} of {len(sr)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
