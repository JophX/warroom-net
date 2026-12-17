"""WarRoom-Net training on Modal's GPUs (29 Oct): the PC only starts it; hosta extracts and uploads the data.

    modal run bot/modal_train.py --args "--epochs 1 --chunk 100 ..."         # a run (or a timing test)
    modal volume ls warroom-data                                             # what is stored

The volume `warroom-data` holds the extracted games (/all_maps_v4, put there by hosta: `modal volume put`), the game's
vocabularies (/vocab) and the game index (/index.json). Checkpoints and the training log are written to /runs/<name>
on the same volume; `modal volume get warroom-data /runs/<name>` brings them home.
Training is bot/imitate.py unchanged: the same code as on the PC, so results compare.
"""
from __future__ import annotations

import os

import modal

app = modal.App("warroom-net")
vol = modal.Volume.from_name("warroom-data", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.11.0", "numpy==2.4.6", "psutil")
         .add_local_dir(os.path.join(os.path.dirname(os.path.abspath(__file__))), "/root/wr/bot",
                        ignore=["__pycache__", "*.pyc"]))


@app.function(image=image, gpu=os.environ.get("WARROOM_GPU", "A100-40GB"), cpu=8, memory=49152, volumes={"/data": vol},
              timeout=24 * 3600)
def train(name: str, args: str, index: str = "/data/index.json") -> str:
    import shlex
    import subprocess
    import sys
    import time
    out = f"/data/runs/{name}"
    os.makedirs(out, exist_ok=True)
    # (4 Nov) WARROOM_SKILL: the players' ratings for train --top-cut (bot.dataset.SKILL); a missing file raises there
    env = {**os.environ, "WARROOM_VOCAB": "/data/vocab", "WARROOM_INDEX": index, "WARROOM_TRAINER": "/data/trainer", "PYTHONPATH": "/root/wr",
           "PYTHONUNBUFFERED": "1", "WARROOM_SKILL": "/data/skill.json"}
    cmd = [sys.executable, "-m", "bot.imitate", "train", "--stream", "--out", out] + shlex.split(args)
    t0 = time.time()
    with open(f"{out}/run.log", "a") as log:
        log.write(f"$ {' '.join(cmd)}\n")
        log.flush()
        p = subprocess.Popen(cmd, cwd="/root/wr", env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        last = time.time()
        for line in p.stdout:
            log.write(line)
            log.flush()
            print(line, end="", flush=True)
            if time.time() - last > 300:              # checkpoints and log reach the volume every 5 minutes
                vol.commit()
                last = time.time()
        p.wait()
    vol.commit()
    return f"{name}: exit {p.returncode} after {time.time() - t0:.0f} s"


@app.local_entrypoint()
def main(name: str = "v4", args: str = "", index: str = "/data/index.json"):
    print(train.remote(name, args, index))
