"""Fast experiment loop (4 Nov: "much shorter runs and then test"): local-GPU fine-tune of at most --minutes, the checkpoint to the hosts,
the SPRT gate that stops early (bot/sprt.py via `v7_gate --sprt`), guarded replay bats of 2 wins and 2 losses, one summary line. No Modal.

  python tools/fast_loop.py --init X.pt --recipe "<imitate train flags>" --minutes 15 --level hard_nocheat+oil --baseline 0.10 [--name N] [--cap 60]

--recipe is the flag string of `python -m bot.imitate train` (or @file; the v7 stage-3 flags are in C:\WarRoomBot\fastloop\recipe_v7s3.txt); the loop adds
--init, --out, --data, --max-minutes and, when absent, --epochs 1000 (the budget ends the run; the rate warms up and decays over the budget),
--seq 8 --val-files 8; streams/chunk/accum are auto-picked by tools/train_local.py (the only way to train locally, see docs/GPU_PLAYBOOK.md)."""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WRB = os.environ.get("WARROOM_BOT_DIR", r"C:\WarRoomBot")
GPU_PY = os.path.join(WRB, "venv", "Scripts", "python.exe")
if not os.path.isfile(GPU_PY):
    GPU_PY = sys.executable
DATA = os.path.join(WRB, "data", "x_stage1_e1x", "out")


def commit_charge() -> float:
    """Windows commit charge in percent (not RAM %), the limit is 85."""
    try:
        import ctypes

        class PERF(ctypes.Structure):
            _fields_ = [(n, ctypes.c_size_t) for n in ("cb", "CommitTotal", "CommitLimit", "CommitPeak", "PhysicalTotal", "PhysicalAvailable",
                                                       "SystemCache", "KernelTotal", "KernelPaged", "KernelNonpaged", "PageSize", "HandleCount",
                                                       "ProcessCount", "ThreadCount")]
        p = PERF()
        p.cb = ctypes.sizeof(p)
        ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(p), p.cb)
        return 100.0 * p.CommitTotal / p.CommitLimit
    except Exception:
        return 0.0


def train_cmd(a, out):
    """(5 Nov) training goes through tools/train_local.py only: preflight, auto-picked streams/chunk/accum, watchdog, budget ETA (docs/GPU_PLAYBOOK.md)."""
    return [sys.executable, "-u", os.path.join(ROOT, "tools", "train_local.py"), "--data", a.data, "--out", out, "--init", os.path.abspath(a.init),
            "--max-minutes", str(a.minutes), "--recipe", a.recipe]


def run_stage(cmd, log_path, env=None, echo=None):
    """Run cmd to the end, its output to log_path (and each line to echo(line)); returns the return code."""
    with open(log_path, "w", encoding="utf-8", errors="replace") as lf:
        p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        try:
            for line in p.stdout:
                lf.write(line)
                lf.flush()
                if echo:
                    echo(line)
            return p.wait()
        except BaseException:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True) if os.name == "nt" else p.kill()
            raise


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--init", required=True)
    ap.add_argument("--recipe", required=True, help="imitate train flags as one string, or @file")
    ap.add_argument("--minutes", type=float, default=15)
    ap.add_argument("--level", default="hard_nocheat+oil")
    ap.add_argument("--baseline", type=float, required=True)
    ap.add_argument("--cap", type=int, default=60, help="SPRT game cap")
    ap.add_argument("--name", default="")
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--tree", default="HEAD", help="commit whose code the hosts run (v7_gate --tree)")
    ap.add_argument("--hosts", default="")
    ap.add_argument("--wave", type=int, default=16)
    ap.add_argument("--skip-train", action="store_true", help="use the existing <out>/last.pt (plumbing tests, or the gate of a run "
                                                                "trained with --train-only)")
    ap.add_argument("--train-only", action="store_true", help="(5 Nov) stop after the fine-tune: an offline check picks the play flags, "
                                                              "then --skip-train runs the gate (the GPU trains the next run meanwhile)")
    ap.add_argument("--no-adjudicate", action="store_true", help="adjudication is ON by default in the gate (v7_gate; docs/ADJUDICATION.md): this turns it off")
    ap.add_argument("--extra", default="", help="(5 Nov) refusal_count play flags for the gate (v7_gate --extra), e.g. '--units-decode any'")
    ap.add_argument("--host-par", default="", help="(5 Nov) game slots per host (v7_gate --host-par), e.g. 'hosta=44,hostb=20,hostc=11,hostd=11'")
    ap.add_argument("--no-bats", action="store_true")
    a = ap.parse_args(argv)
    name = a.name or time.strftime("fl%m%d_%H%M")
    out = os.path.join(WRB, "fastloop", name)
    os.makedirs(out, exist_ok=True)
    day = time.strftime("%Y-%m-%d")
    bats = os.path.join(WRB, "watch", f"{day} {name}")
    T = {}
    t_all = time.time()

    # 1. local fine-tune
    ck = os.path.join(out, "last.pt")
    t0 = time.time()
    if not a.skip_train:
        env = dict(os.environ, WARROOM_LOAD_PROCS="0", PYTHONPATH=ROOT)
        rc = run_stage(train_cmd(a, out), os.path.join(out, "launcher.log"), env=env, echo=lambda ln: print("  | " + ln.rstrip(), flush=True))
        if rc or not os.path.isfile(ck):
            raise SystemExit(f"fast_loop: fine-tune failed rc={rc} ({os.path.join(out, 'train.log')})")
    T["train"] = time.time() - t0
    print(f"[fast_loop] fine-tune done in {T['train']:.0f} s -> {ck}", flush=True)
    if a.train_only:
        return 0

    # 2+3. checkpoint to the hosts (v7_gate pushes it with the tools before the first game) and the SPRT gate
    cmd = [sys.executable, "-m", "bot.v7_gate", "--model", ck, "--tag", name, "--sprt", "--level", a.level, "--baseline", str(a.baseline),
           "--sprt-cap", str(a.cap), "--sprt-wave", str(a.wave), "--tree", a.tree, "--pl-games", "0", "--no-open",
           "--bats-dir", bats] + (["--hosts", a.hosts] if a.hosts else []) + (["--no-bats"] if a.no_bats else [])         + (["--extra", a.extra] if a.extra else []) + (["--no-adjudicate"] if a.no_adjudicate else []) + (["--host-par", a.host_par] if a.host_par else [])
    t_push = {"t": None}
    t0 = time.time()
    lines = []

    def echo(line):
        lines.append(line.rstrip())
        print("  | " + line.rstrip(), flush=True)
        if t_push["t"] is None and ("dispatcher: " in line and "tasks to start" in line):
            t_push["t"] = time.time()
    rc = run_stage(cmd, os.path.join(out, "gate.log"), env=dict(os.environ, PYTHONPATH=ROOT), echo=echo)
    t1 = time.time()
    T["push"] = ((t_push["t"] or t1) - t0)
    T["gate"] = t1 - (t_push["t"] or t0)
    sprt = next((ln for ln in reversed(lines) if ln.startswith("SPRT ")), "")
    bat_lines = [ln for ln in lines if ln.startswith("  bat: ")]
    if rc or not sprt:
        raise SystemExit(f"fast_loop: gate failed rc={rc} ({os.path.join(out, 'gate.log')})")
    n_bats = sum("-> " in ln for ln in bat_lines)
    T["total"] = time.time() - t_all
    print(f"FAST-LOOP {name}: fine-tune {T['train'] / 60:.1f} min, push {T['push']:.0f} s, gate {T['gate'] / 60:.1f} min | {sprt} | "
          f"{n_bats} bats in {bats} | total {T['total'] / 60:.1f} min", flush=True)
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump({"name": name, "seconds": T, "sprt": sprt, "bats": bat_lines, "bats_dir": bats, "init": a.init, "recipe": a.recipe,
                   "level": a.level, "baseline": a.baseline, "extra": a.extra, "host_par": a.host_par}, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
