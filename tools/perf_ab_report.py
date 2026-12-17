"""tools/perf_ab_report.py: one trainer run's measured throughput, GPU use and commit, from its own files.

    python tools/perf_ab_report.py RUN_DIR [RUN_DIR ...]

RUN_DIR holds train.log (the trainer's chunk lines), train_local_summary.json (the launcher's 15 s samples) and commit_kill.jsonl
(tools/commit_kill.py's 1 s samples). Reported per run:
  steps, decisions: the last chunk line's step; the decisions summed from the 'prof:' lines;
  steps/s, decisions/s: over the training loop (the chunks' own seconds, 'prof: chunk X s'), and steady (chunks after the first,
    which holds the first load and, for the fast step, the graph captures);
  GPU %: the mean of commit_kill's 1 s nvidia-smi samples from the first to the last sample with the model on the GPU (VRAM above
    the idle level + 1 GB); also the launcher's 15 s samples while steps were counted;
  peak commit: commit_kill's (0.5 s samples, system-wide %), and the run's start commit."""
from __future__ import annotations

import json
import os
import re
import sys


def load_jsonl(p):
    out = []
    if os.path.isfile(p):
        for ln in open(p, encoding="utf-8"):
            ln = ln.strip()
            if ln:
                try:
                    out.append(json.loads(ln))
                except ValueError:
                    pass
    return out


def report(d: str) -> dict:
    log = open(os.path.join(d, "train.log"), encoding="utf-8", errors="replace").read() if os.path.isfile(os.path.join(d, "train.log")) else ""
    prof = [tuple(float(x) for x in m.groups()) for m in re.finditer(
        r"prof: chunk ([\d.]+) s = data wait ([\d.]+) \+ batch gather/H2D ([\d.]+) \+ GPU sync ([\d.]+) \+ python/launch ([\d.]+);.*?; (\d+) decisions", log)]
    steps = [int(m.group(1)) for m in re.finditer(r"files, step (\d+)/", log)]
    stop = re.search(r"stopped at step (\d+), (\d+) s", log)
    fast = re.findall(r"fast step: \d+ micro-batches, (\d+) CUDA graphs captured in ([\d.]+) s(.*)", log)
    r = {"run": d, "chunks": len(prof)}
    if prof:
        t_all = sum(p[0] for p in prof)
        dec_all = sum(p[5] for p in prof)
        r.update(train_s=round(t_all, 1), decisions=int(dec_all))
        r["chunk_split_s"] = {k: round(sum(p[i] for p in prof), 1) for i, k in enumerate(("chunk", "data_wait", "gather", "gpu_sync", "python_launch"))}
    last = int(stop.group(1)) if stop else (steps[-1] if steps else 0)
    r["steps"] = last
    if prof and steps:
        r["steps_per_s"] = round(last / r["train_s"], 3)
        r["decisions_per_s"] = round(r["decisions"] / r["train_s"], 1)
        if len(prof) > 1 and len(steps) > 1:
            t_ss = sum(p[0] for p in prof[1:len(steps)])
            r["steady_steps_per_s"] = round((steps[len(prof[1:len(steps)])] - steps[0]) / t_ss, 3) if t_ss > 0 else None
            r["steady_decisions_per_s"] = round(sum(p[5] for p in prof[1:len(steps)]) / t_ss, 1) if t_ss > 0 else None
    if fast:
        r["graphs"] = {"captured": int(fast[-1][0]), "capture_s": float(fast[-1][1]), "note": fast[-1][2].strip()}
    ck = [x for x in load_jsonl(os.path.join(d, "commit_kill.jsonl")) if not x.get("summary")]
    summ = [x for x in load_jsonl(os.path.join(d, "commit_kill.jsonl")) if x.get("summary")]
    if ck:
        vr = [x["vram_mb"] for x in ck if x.get("vram_mb") is not None]
        idle = min(vr) if vr else 0
        on = [i for i, x in enumerate(ck) if x.get("vram_mb") is not None and x["vram_mb"] > idle + 1024]
        if on:
            win = ck[on[0]:on[-1] + 1]
            g = [x["gpu"] for x in win if x.get("gpu") is not None]
            r["gpu_mean_1s"] = round(sum(g) / len(g), 1) if g else None
            r["gpu_samples_1s"] = len(g)
            r["gpu_ge85_share"] = round(sum(x >= 85 for x in g) / len(g), 3) if g else None
            r["vram_peak_mb"] = max(x["vram_mb"] for x in win)
        r["peak_commit_1s"] = max(x["commit"] for x in ck)
        r["peak_tree_mb"] = max(x["tree_mb"] for x in ck)
    if summ:
        r["peak_commit"] = summ[-1]["peak_commit"]
        r["start_commit"] = summ[-1]["start_commit"]
        r["stop"] = summ[-1]["stop"]
    sp = os.path.join(d, "train_local_summary.json")
    if os.path.isfile(sp):
        s = json.load(open(sp))
        smp = [x for x in s.get("samples", []) if x.get("step")]
        if smp:
            r["gpu_mean_15s"] = round(sum(x["gpu"] for x in smp) / len(smp), 1)
            r["launcher_samples"] = len(smp)
        r["launcher_stop"] = s.get("stop_reason")
        r["settings"] = s.get("settings")
    return r


if __name__ == "__main__":
    for d in sys.argv[1:]:
        print(json.dumps(report(d), indent=1))
