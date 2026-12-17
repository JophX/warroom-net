"""actfast-1011: best-case batching gain of the forward on CPU (one thread): B copies of each captured decision's encoder input
(identical entity counts, so no padding) through encode + remember + type_logits + heads (no loc), per-sample time v B=1."""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.environ["PYTHONPATH"].split(":")[0])
torch.set_num_threads(1)
from bot import imitate as I  # noqa: E402

model, cap = sys.argv[1], sys.argv[2]
caps = torch.load(cap, weights_only=False)[::2][:60]
ck = torch.load(model, map_location="cpu", weights_only=False)
net = I.Net(**ck["cfg"]).eval()
net.load_state_dict(ck["state"])


def rep(b, B):
    return {k: (torch.cat([v] * B, 0) if torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == 1 else v) for k, v in b.items()}


def step(b, B, loc):
    c, ents, m, xy = net.encode(b)
    c, _ = net.remember(c, B, 1, None)
    net.type_logits(c, b["omask"])
    n = b["valid"].shape[1]
    net.heads(c, ents, m, xy, b["valid"], torch.zeros(B, dtype=torch.long), torch.full((B,), -1), torch.zeros(B, n), need_loc=loc)


out = {}
with torch.no_grad():
    for loc in (False, True):
        for B in (1, 2, 4, 8, 16):
            bs = [rep(b, B) for b in caps]
            try:
                for b in bs[:3]:
                    step(b, B, loc)
                t0 = time.perf_counter()
                for b in bs:
                    step(b, B, loc)
                dt = (time.perf_counter() - t0) / len(bs)
                out[f"loc{int(loc)}_B{B}"] = {"ms_per_call": round(1e3 * dt, 2), "ms_per_sample": round(1e3 * dt / B, 2)}
            except Exception as e:
                out[f"loc{int(loc)}_B{B}"] = {"error": repr(e)[:300]}
            print(f"loc {loc} B {B}: {out[f'loc{int(loc)}_B{B}']}", flush=True)
print(json.dumps(out))
