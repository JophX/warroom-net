"""Does the memory core do anything? (30 Oct) An ablation on held-out top-player games.

    python -m bot.memory_check --model C:\\WarRoomBot\\models\\v4_a100\\best.pt

The model follows each held-out game in order twice: with its LSTM state carried from decision to decision (how it
plays), and with the state wiped before every decision (no memory at all). Same weights, same decisions. If the memory
carries nothing useful, the two score the same. Reported per head, plus the follow-through cases: the decision right
after the player started something (built a factory, bought a power) - where remembering what it just did should matter.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import imitate as I  # noqa: E402


@torch.no_grad()
def score(net, data, wipe: bool, streams: int = 32, t: int = 16) -> dict:
    st, state = I.Streams(data.file_rows, streams, t if not wipe else 1, np.random.default_rng(0), z_drop=0.0), None
    tt = t if not wipe else 1
    hit = {"type": [0, 0], "tmpl": [0, 0], "target": [0, 0], "type_after_build": [0, 0], "type_after_power": [0, 0]}
    prev_type = {}
    while True:
        idx, w, reset, zon, done = st.next()
        if done:
            break
        b = data.batch(idx.flatten().cuda())
        b["z_on"] = zon.repeat_interleave(tt).cuda()
        state = None if wipe else I.reset_state(state, reset)
        with torch.autocast("cuda", torch.bfloat16):
            c, ents, m, xy = net.encode(b)
            c, state = net.remember(c, streams, tt, state)
            tl = net.type_logits(c, b["omask"]).float().masked_fill(~b["omask"], -1e4)
            L = b["valid"].shape[1]
            out = net.heads(c, ents, m, xy, b["valid"], b["type"], b["tmpl"], torch.zeros_like(b["valid"], dtype=c.dtype), b.get("arg"))
        typ, pred = b["type"], tl.argmax(1)
        wf = w.flatten().cuda()
        ok = (pred == typ) & wf
        hit["type"][0] += int(ok.sum()); hit["type"][1] += int(wf.sum())
        is_t = torch.isin(typ, torch.tensor(sorted(I.TEMPLATE), device=typ.device)) & (b["tmpl"] >= 0) & wf
        if is_t.any():
            pt = out["tmpl"].float().masked_fill(~I.template_allowed(net, b, typ), -1e4).argmax(1)
            hit["tmpl"][0] += int(((pt == b["tmpl"]) & is_t).sum()); hit["tmpl"][1] += int(is_t.sum())
        is_g = torch.isin(typ, torch.tensor(sorted(I.ENTITY_TARGET), device=typ.device)) & (b["target"] >= 0) & (b["target"] < L) & wf
        if is_g.any():
            pg = out["target"].float().masked_fill(~b["valid"], -1e4).argmax(1)
            hit["target"][0] += int(((pg == b["target"]) & is_g).sum()); hit["target"][1] += int(is_g.sum())
        # follow-through: the decision after a build order / a power use, by the previous decision of the same game
        prev = b["prev"]
        for key, kinds in (("type_after_build", {I.OT["construct"]}), ("type_after_power", I.POWERS)):
            sel = torch.isin(prev, torch.tensor(sorted(kinds), device=prev.device)) & wf
            hit[key][0] += int((ok & sel).sum()); hit[key][1] += int(sel.sum())
    return {k: (v[0] / max(1, v[1]), v[1]) for k, v in hit.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m bot.memory_check")
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default=r"C:\WarRoomBot\data\all_maps_v4")
    ap.add_argument("--files", type=int, default=120)
    a = ap.parse_args(argv)
    ck = torch.load(a.model, map_location="cuda", weights_only=False)
    net = I.Net(**ck["cfg"]).cuda().eval()
    net.load_state_dict(ck["state"])
    gid = lambda f: os.path.basename(f).split("_")[0]
    files = [f for f in sorted(glob.glob(os.path.join(a.data, "*.npz"))) if I.held_out(gid(f))][: a.files]
    data = I.Data(a.data, "cuda", files=files, split="val", maps=ck["cfg"].get("maps"))
    with_mem = score(net, data, wipe=False)
    no_mem = score(net, data, wipe=True)
    print(f"{len(files)} held-out games, {data.n} decisions. Held-out accuracy, memory carried vs wiped every decision:")
    for k in with_mem:
        print(f"  {k:18s} {with_mem[k][0]:.3f}  vs  {no_mem[k][0]:.3f}   ({with_mem[k][1]} cases)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
