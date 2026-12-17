"""actfast-1011: op-level profile of Net.encode / heads(loc) on captured inputs (torch.profiler, CPU, 1 thread)."""
import os
import sys
import time

import torch

sys.path.insert(0, os.environ["PYTHONPATH"].split(":")[0])
torch.set_num_threads(1)
from bot import imitate as I  # noqa: E402

model, cap = sys.argv[1], sys.argv[2]
caps = torch.load(cap, weights_only=False)[:60]
ck = torch.load(model, map_location="cpu", weights_only=False)
net = I.Net(**ck["cfg"]).eval()
net.load_state_dict(ck["state"])
print({k: v for k, v in ck["cfg"].items() if not isinstance(v, (list, dict))})
# module-level timing by forward hooks on the encoder's children
tm = {}


def pre(name):
    def f(m, i):
        tm.setdefault(name, [0.0, 0])
        m._t0 = time.perf_counter()
    return f


def post(name):
    def f(m, i, o):
        tm[name][0] += time.perf_counter() - m._t0
        tm[name][1] += 1
    return f


for name, m in net.named_children():
    m.register_forward_pre_hook(pre(name))
    m.register_forward_hook(post(name))
with torch.no_grad():
    for b in caps[:5]:
        net.encode(b)
    tm.clear()
    t0 = time.perf_counter()
    for b in caps:
        net.encode(b)
    tot = time.perf_counter() - t0
print(f"encode mean {1e3 * tot / len(caps):.2f} ms")
for k, (s, n) in sorted(tm.items(), key=lambda x: -x[1][0]):
    print(f"  {k:20s} {1e3 * s / len(caps):7.2f} ms/encode  calls {n}")
from torch.profiler import profile, ProfilerActivity  # noqa: E402
with torch.no_grad(), profile(activities=[ProfilerActivity.CPU]) as prof:
    for b in caps[:30]:
        net.encode(b)
print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=30))
print("tokens", [b["valid"].shape[1] for b in caps[:20]])
