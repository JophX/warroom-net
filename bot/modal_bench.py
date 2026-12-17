"""Quick timing: one data chunk, one GPU type, on Modal (29 Oct benchmark)."""
import os
import time

import modal

app = modal.App("warroom-bench")
vol = modal.Volume.from_name("warroom-data", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.11.0", "numpy==2.4.6")
         .add_local_dir(os.path.join(os.path.dirname(os.path.abspath(__file__))), "/root/wr/bot",
                        ignore=["__pycache__", "*.pyc"]))


@app.function(image=image, gpu=os.environ.get("WARROOM_GPU", "A100-40GB"), cpu=8, memory=32768, volumes={"/data": vol},
              timeout=1800)
def bench() -> dict:
    import subprocess
    import sys
    sys.path.insert(0, "/root/wr")
    gpu_name = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    os.environ["WARROOM_VOCAB"] = "/data/vocab"
    os.environ["WARROOM_INDEX"] = "/data/index.json"
    from bot import imitate as I
    t0 = time.time()
    import glob
    files = sorted(glob.glob("/data/all_maps_v4/*.npz"))[:100]
    maps = I.map_vocab()
    data = I.Data("", "cuda", files=files, split="train", maps=maps)
    t_load = time.time() - t0
    nt, nu = I.vocab_sizes()
    net = I.Net(nt, nu, history=True, cont=I.CONT, pointer=True, angle_bins=I.ANGLE_BINS, v2=True,
                loc_margin=I.LOC_MARGIN, v3=True, memory=True, n_maps=len(maps), events=True).cuda()
    import torch
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4)
    import numpy as np
    rng = np.random.default_rng(0)
    t1 = time.time()
    st, state, steps = I.Streams(data.file_rows, 16, 8, rng), None, 0
    while True:
        idx, w, reset, zon, done = st.next()
        if done:
            break
        b = data.batch(idx.flatten().cuda())
        b["z_on"] = zon.repeat_interleave(8).cuda()
        state = I.reset_state(state, reset.cuda())
        with torch.autocast("cuda", torch.bfloat16):
            loss, parts, state = I.seq_losses(net, b, 16, 8, state, w.cuda())
        opt.zero_grad()
        loss.backward()
        opt.step()
        steps += 1
    t_train = time.time() - t1
    return {"gpu": gpu_name, "files": len(files), "decisions": data.n, "load_s": round(t_load, 1),
            "train_s": round(t_train, 1), "steps": steps, "decisions_per_s": round(data.n / max(t_train, 0.01), 0)}


@app.local_entrypoint()
def main():
    r = bench.remote()
    print(r)
