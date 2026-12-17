"""Commit (private bytes) of a process at each CUDA start-up stage; run once per CUDA_MODULE_LOADING value, under tools/with_gpu_lock.py."""
import json
import os

import psutil

p = psutil.Process()


def mb() -> int:
    return round(p.memory_info().private / 2 ** 20)


out = {"CUDA_MODULE_LOADING": os.environ.get("CUDA_MODULE_LOADING", "(unset)"), "start": mb()}
import torch  # noqa: E402

out["import torch"] = mb()
x = torch.zeros(1, device="cuda")
out["cuda context"] = mb()
net = torch.nn.Sequential(torch.nn.Linear(512, 512), torch.nn.GELU(), torch.nn.Linear(512, 512)).cuda()
a = torch.randn(64, 512, device="cuda")
with torch.autocast("cuda", torch.bfloat16):
    loss = net(a).float().pow(2).mean()
loss.backward()
torch.optim.AdamW(net.parameters()).step()
torch.cuda.synchronize()
out["after bf16 fwd/bwd/adam"] = mb()
print(json.dumps(out))
