"""tools/commit_kill.py: run a command under a hard Windows commit-charge stop (adaptive, no percentage cap).

    python tools/commit_kill.py [--every 0.5] [--log FILE] -- <command ...>

Samples CommitTotal / CommitLimit (GetPerformanceInfo; not RAM %) every --every seconds, plus the GPU's utilisation and memory
(nvidia-smi) once a second. The rule is the launcher's (tools/train_local.py): free commit (limit - used) < the biggest 0.5 s jump seen
(prior 2.5 GB until 2 min of samples) + 1 GB on 2 samples in a row, or free commit < 1 GB on one sample, kills the whole process tree (taskkill /T /F). Writes one
JSON line per second to --log (t, commit %, the tree's private MB, GPU %, VRAM MB) and a summary at the end (peak commit, mean
GPU % while the tree ran, the stop reason). Exit code: the command's, or 99 when stopped."""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
import threading
import time

import psutil


class _PERF(ctypes.Structure):
    _fields_ = [(n, ctypes.c_size_t) for n in ("cb", "CommitTotal", "CommitLimit", "CommitPeak", "PhysicalTotal",
                                               "PhysicalAvailable", "SystemCache", "KernelTotal", "KernelPaged",
                                               "KernelNonpaged", "PageSize", "HandleCount", "ProcessCount", "ThreadCount")]


def commit() -> tuple[float, float, float]:
    """(percent, used MB, limit MB) of the commit charge."""
    p = _PERF()
    p.cb = ctypes.sizeof(p)
    ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(p), p.cb)
    used, lim = p.CommitTotal * p.PageSize / 2 ** 20, p.CommitLimit * p.PageSize / 2 ** 20
    return 100.0 * used / lim, used, lim


def tree_private_mb(pid: int) -> float:
    try:
        root = psutil.Process(pid)
        procs = [root] + root.children(recursive=True)
    except psutil.Error:
        return 0.0
    tot = 0
    for p in procs:
        try:
            tot += p.memory_info().private
        except psutil.Error:
            pass
    return tot / 2 ** 20


def kill_tree(pid: int) -> None:
    subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], capture_output=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--every", type=float, default=0.5)
    ap.add_argument("--log", default="")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if not cmd:
        ap.error("no command")
    pc0, used0, lim = commit()
    prior_mb, margin_mb, hard_mb, jump, last, bad, pairs = 2560.0, 1024.0, 1024.0, 0.0, used0, 0, 0
    if lim - used0 < prior_mb + margin_mb:
        print(f"commit_kill: free commit {lim - used0:.0f} MB < jump prior + 1 GB: not started", flush=True)
        return 99
    gpu = {"util": None, "mem": None}
    stop = threading.Event()

    def gpu_loop():
        while not stop.is_set():
            try:
                o = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True, timeout=5).stdout.strip().split(",")
                gpu["util"], gpu["mem"] = float(o[0]), float(o[1])
            except Exception:
                pass
            stop.wait(1.0)
    threading.Thread(target=gpu_loop, daemon=True).start()
    proc = subprocess.Popen(cmd)
    t0, last_log, peak, why = time.time(), 0.0, (pc0, used0), ""
    samples = []
    logf = open(a.log, "a", encoding="utf-8") if a.log else None
    try:
        while proc.poll() is None:
            pc, used, _ = commit()
            if pc > peak[0]:
                peak = (pc, used)
            jump, last, pairs = max(jump, used - last), used, pairs + 1
            free = lim - used
            need = (jump if pairs >= 240 else max(jump, prior_mb)) + margin_mb
            bad = bad + 1 if free < need else 0
            if free < hard_mb or bad >= 2:
                why = f"free commit {free:.0f} MB < {hard_mb:.0f} MB" if free < hard_mb else f"free commit {free:.0f} MB < jump {need - margin_mb:.0f} MB + 1 GB"
                kill_tree(proc.pid)
                break
            now = time.time()
            if now - last_log >= 1.0:
                last_log = now
                rec = {"t": round(now - t0, 1), "commit": round(pc, 2), "tree_mb": round(tree_private_mb(proc.pid)),
                       "gpu": gpu["util"], "vram_mb": gpu["mem"]}
                samples.append(rec)
                if logf:
                    logf.write(json.dumps(rec) + "\n")
                    logf.flush()
            time.sleep(a.every)
    finally:
        stop.set()
        if proc.poll() is None and not why:
            kill_tree(proc.pid)
            why = why or "watchdog ended: tree killed"
    rc = proc.wait() if not why else 99
    g = [s["gpu"] for s in samples if s["gpu"] is not None]
    summ = {"summary": True, "cmd": cmd, "seconds": round(time.time() - t0, 1), "start_commit": round(pc0, 2),
            "peak_commit": round(peak[0], 2), "peak_commit_used_mb": round(peak[1]), "commit_limit_mb": round(lim),
            "peak_tree_mb": max((s["tree_mb"] for s in samples), default=0), "gpu_mean_all": round(sum(g) / len(g), 1) if g else None,
            "stop": why or f"exit {rc}"}
    print("commit_kill: " + json.dumps(summ), flush=True)
    if logf:
        logf.write(json.dumps(summ) + "\n")
        logf.close()
    return rc


if __name__ == "__main__":
    sys.exit(main())
