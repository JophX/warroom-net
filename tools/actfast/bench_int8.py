"""actfast-1011 offline bench: float32 v int8 forward on captured real encoder inputs (tools/actfast/prof_game.py with ACTFAST_CAPTURE).

    python tools/actfast/bench_int8.py MODEL CAP.pt [CAP2.pt ...]
Per captured decision: encode + remember + type_logits + heads (no loc) + heads (loc), timed, single thread; and the KL between the
float and int8 distributions of the type head (its mask, T 0.8), and of delay / tmpl / arg / loc given the float's type.
"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.environ["PYTHONPATH"].split(":")[0])
torch.set_num_threads(1)
from bot import imitate as I  # noqa: E402
from bot import actfast as AF  # noqa: E402

model = sys.argv[1]
caps = []
for p in sys.argv[2:]:
    caps += torch.load(p, weights_only=False)
ck = torch.load(model, map_location="cpu", weights_only=False)
net = I.Net(**ck["cfg"]).eval()
net.load_state_dict(ck["state"])
TEMP = 0.8


def run(n, b, st, typ=None, loc=True):
    c, ents, m, xy = n.encode(b)
    if getattr(n, "memory", False):
        c, st2 = n.remember(c, 1, 1, st)
    else:
        st2 = st
    tl = n.type_logits(c, b["omask"])[0].float()
    if typ is None:
        om = b["omask"][0]
        typ = int(torch.argmax(tl.masked_fill(~om, -1e4)))
    nn_ = b["valid"].shape[1]
    tt = torch.tensor([typ])
    o1 = n.heads(c, ents, m, xy, b["valid"], tt, torch.tensor([-1]), torch.zeros(1, nn_), need_loc=False)
    o2 = n.heads(c, ents, m, xy, b["valid"], tt, torch.tensor([-1]), torch.zeros(1, nn_), need_loc=True) if loc else None
    return tl, o1, o2, st2, typ


def kl(pl, ql, mask=None):
    if mask is not None:
        pl = pl.masked_fill(~mask, -1e4)
        ql = ql.masked_fill(~mask, -1e4)
    lp = torch.log_softmax(pl.float() / TEMP, -1)
    lq = torch.log_softmax(ql.float() / TEMP, -1)
    return float((lp.exp() * (lp - lq)).sum())


def timeit(n, label):
    st = None
    ts, ts_noloc = [], []
    with torch.no_grad():
        for b in caps:
            t0 = time.perf_counter()
            tl, o1, _, st, typ = run(n, b, st, loc=False)
            ts_noloc.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            _, _, o2, _, _ = run(n, b, st, typ=typ, loc=True)
            ts.append(time.perf_counter() - t0)
    return {"label": label, "n": len(caps), "ms_noloc_med": round(1e3 * float(np.median(ts_noloc)), 2), "ms_noloc_mean": round(1e3 * float(np.mean(ts_noloc)), 2),
            "ms_loc_med": round(1e3 * float(np.median(ts)), 2), "ms_loc_mean": round(1e3 * float(np.mean(ts)), 2)}


out = {"tokens_med": float(np.median([b["valid"].shape[1] for b in caps]))}
# float, fast path on (as the live actors)
for rep in range(2):
    out[f"f32_fast_{rep}"] = timeit(net, "f32 fastpath")
torch.backends.mha.set_fastpath_enabled(False)
out["f32_nofast"] = timeit(net, "f32 no fastpath")
q = AF.quantize(net)
for rep in range(2):
    out[f"int8_{rep}"] = timeit(q, "int8")
# component split (int8 and f32 no fast path): encode, remember, type, heads, loc
def split(n):
    acc = {"encode": [], "remember": [], "type": [], "heads": [], "heads_loc": []}
    st = None
    with torch.no_grad():
        for b in caps:
            t0 = time.perf_counter(); c, ents, m, xy = n.encode(b); t1 = time.perf_counter()
            c, st = n.remember(c, 1, 1, st); t2 = time.perf_counter()
            tl = n.type_logits(c, b["omask"]); t3 = time.perf_counter()
            nn_ = b["valid"].shape[1]
            n.heads(c, ents, m, xy, b["valid"], torch.tensor([0]), torch.tensor([-1]), torch.zeros(1, nn_), need_loc=False); t4 = time.perf_counter()
            n.heads(c, ents, m, xy, b["valid"], torch.tensor([0]), torch.tensor([-1]), torch.zeros(1, nn_), need_loc=True); t5 = time.perf_counter()
            for k, v in zip(acc, (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4)):
                acc[k].append(v)
    return {k: round(1e3 * float(np.mean(v)), 2) for k, v in acc.items()}
torch.backends.mha.set_fastpath_enabled(True)
out["split_f32_fast"] = split(net)
torch.backends.mha.set_fastpath_enabled(False)
out["split_f32_nofast"] = split(net)
out["split_int8"] = split(q)
# KL on real inputs: the same input state for both (the float's chain)
ks = {"type": [], "delay": [], "tmpl": [], "arg": [], "loc": [], "upg": []}
st = None
with torch.no_grad():
    for b in caps:
        tl_f, o1f, o2f, st_next, typ = run(net, b, st)
        tl_q, o1q, o2q, _, _ = run(q, b, st, typ=typ)
        st = st_next
        ks["type"].append(kl(tl_f, tl_q, b["omask"][0]))
        for k in ("delay", "tmpl", "arg", "upg"):
            if k in o1f:
                ks[k].append(kl(o1f[k][0], o1q[k][0]))
        ks["loc"].append(kl(o2f["loc"][0], o2q["loc"][0]))
out["kl"] = {k: {"mean": round(float(np.mean(v)), 5), "p50": round(float(np.median(v)), 5), "p99": round(float(np.percentile(v, 99)), 5), "max": round(float(np.max(v)), 5)}
             for k, v in ks.items() if v}
print(json.dumps(out, indent=1))
