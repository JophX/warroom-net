"""tools/train_local.py: the ONLY sanctioned way to start local GPU training (4 Nov: "create some kind of forced interface...
otherwise we are wasting time"). It wraps `python -m bot.imitate train` and applies docs/GPU_PLAYBOOK.md automatically:

  preflight   data on a local SSD (not D:), chunk >= 4x streams, free commit for the predicted peak (limit - used >= max jump + 1 GB), one GPU job at a time (lock + process
              scan), free VRAM; streams / chunk / accum are picked from free RAM, commit and VRAM unless overridden with --override-reason
  watchdog    after a warm-up, every 15 s: GPU util (nvidia-smi), steps/s, commit charge. GPU < 70% for 2 min -> prints the likely bottleneck
              (memory gate / CPU / data wait) from the loader's own log lines. Free commit < measured jump + 1 GB -> the tree is stopped
  fast guard  (5 Nov) commit sampled every 0.5 s beside the 15 s watchdog (fast_commit_guard), with the same adaptive rule, no percentage cap: free
              commit < the biggest jump seen (0.5 s samples learn spikes the 15 s ones miss) + 1 GB on 2 samples in a row -> guard stop (resumes from
              resume.pt once that room is back); free commit < 1 GB -> the tree is killed at once (about to hit the commit limit)
  fast step   (5 Nov) the trainer's FastStep is the default: a tree without it, or WARROOM_FAST=0, is refused unless --old-step and
              --override-reason; which step ran is in the summary ("fast_step")
  progress    with --max-minutes the bar's total and ETA come from the time budget, never from epochs (bot/jobs.py)
  exit        the whole process tree is killed on exit, timeout or Ctrl-C; the lock is released; <out>/train_local_summary.json is written

  python tools/train_local.py --data C:\\WarRoomBot\\data\\x --out RUN --init X.pt --max-minutes 15 --recipe "<imitate train flags>|@file"
  python tools/train_local.py ... --dry-run          (preflight + the command, no GPU)
  --override-reason "why" is required for any explicit --streams / --chunk / --accum / --min-free-mb (and recorded in the summary)."""
from __future__ import annotations

import argparse
import atexit
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WRB = os.environ.get("WARROOM_BOT_DIR", r"C:\WarRoomBot")
GPU_PY = os.path.join(WRB, "venv", "Scripts", "python.exe")
if not os.path.isfile(GPU_PY):
    GPU_PY = sys.executable
LOCK = os.path.join(WRB, "gpu_train.lock")
LOCAL_DRIVES = set(os.environ.get("WARROOM_LOCAL_DRIVES", "C").upper())      # D: is the slow HDD archive
# (4 Nov, the user approved) no fixed 85% cap: stop/back off only when FREE commit (limit - used) < the largest measured jump + 1 GB
JUMP_PRIOR_MB = 2560               # runtime guard prior (first-chunk commit jump, measured 2.6-4.9 GB on 5 Nov)
PRED_JUMP_MB = 1024                # preflight/auto-pick: residual beyond the fitted delta (the delta already contains the first-chunk jump)
JUMP_MIN_PAIRS = 8                 # sample pairs before the measured jump replaces the prior (2 min)
MARGIN_MB = 1024
HARD_FREE_MB = 512                 # real allocation-failure risk: stop at once
PAGING_PAGES_S = 2000.0            # Pages Input/sec (4 KB pages = 8 MB/s) sustained = RAM is spilling to disk; idle PC: mean 30, max 82
PAGING_WINDOW_S = 30.0
PAGING_AVAIL_MB = 1500.0           # (4 Nov) page-ins only mean spilling with little RAM left: the memory-mapped cache's clean file pages come back at 10-60k/s with 2+ GB free and cost no commit
# Measured / estimated constants (docs/GPU_PLAYBOOK.md): VRAM of a streamed run on the 3060 Ti, RAM of a loaded chunk
VRAM_MB = {8: 3300, 16: 4800, 32: 6400}     # 5 Nov bf16 peaks incl. bulk arrays on the GPU: 8/32 3.3 GB, 16/64 4.8 GB, 32/64 6.3 GB (32/128 7.4 GB)
VRAM_MARGIN_MB = 600
RAM_PER_FILE_MB = 20               # per-chunk load estimate (process RSS 2.7 GB at 58 files, 3.3 GB at 64-128)
# Peak commit growth over the pre-run base, fitted to the 4 Nov fine-tune (commit limit 34.1 GB, base 54% = 18.4 GB):
#   16 streams / chunk 64 peaked 87.8% (+11.5 GB); 32 streams 85.1% at 76 s and rising (>= +10.6 GB); 8 streams / chunk 32 fine.
#   delta = 5400 + 300 x streams + 25 x chunk (MB) gives +11.5 GB, +16.6 GB (32/64, conservative), +8.6 GB (8/32). Three points: refine.
# 5 Nov, own-process commit sampled every 0.5 s (fastloop/sampler.py): python+torch import 1.3 GB, then within 3 s of the first chunk the commit
# jumps by ~VRAM (WDDM charges GPU memory to the commit): 8 streams / chunk 32 peak 4.9 GB (+3.6 GB), 16 / 64 6.5 GB (+5.2 GB), host-pinned bulk 6.95 GB.
# 10 / 64 peak 6.0 GB (+4.7 GB). delta = 1500 + 150 x streams + 20 x chunk (MB) gives +3.3, +4.3, +5.2 GB. JUMP_CAP_MB caps the picked run's own jump (operator, 5 Nov).
DELTA_BASE_MB, DELTA_PER_STREAM_MB, DELTA_PER_FILE_MB = 1500, 150, 20
JUMP_CAP_MB = 4096
BATCH = 512                        # streams x seq x accum, fast_loop's recipe batch (16 x 8 x 4)
LOADER_FLAGS = ("--streams", "--chunk", "--accum", "--min-free-mb", "--max-commit")
MIN_RESUME_S = 20.0        # less budget than this left after a stop: finish, do not resume
AUTO_RESUME_STOPS, RESUME_HOLD_S, RESUME_POLL_S = 3, 120.0, 10.0      # guard stops before giving up; free commit must hold this long before a resume
CACHE_MIN_FREE_GB = 6.0             # the pack cache stops being worth writing under this much free disk
GPU_LOW, LOW_WINDOW_S, SAMPLE_S, WARMUP_S = 70.0, 120.0, 15.0, 60.0
# (5 Nov) the same adaptive rule at a 0.5 s sample (fast_commit_guard): spikes were faster than the 15 s samples. No percentage cap (the user, 4 Nov).
KILL_FREE_MB, FAST_SAMPLE_S = 1024, 0.5      # last resort: free commit under 1 GB is about to hit the limit, kill the tree at once
FAST_MIN_PAIRS = 240      # 0.5 s pairs (2 min) before the measured jump replaces the prior


# ---------------------------------------------------------------- measurements
def commit_info() -> tuple[float, float, float]:
    """(commit %, commit total MB, commit limit MB) from Windows GetPerformanceInfo; (0, 0, 0) elsewhere."""
    try:
        import ctypes

        class PERF(ctypes.Structure):
            _fields_ = [(n, ctypes.c_size_t) for n in ("cb", "CommitTotal", "CommitLimit", "CommitPeak", "PhysicalTotal", "PhysicalAvailable",
                                                       "SystemCache", "KernelTotal", "KernelPaged", "KernelNonpaged", "PageSize", "HandleCount",
                                                       "ProcessCount", "ThreadCount")]
        p = PERF()
        p.cb = ctypes.sizeof(p)
        ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(p), p.cb)
        mb = p.PageSize / 2 ** 20
        return 100.0 * p.CommitTotal / p.CommitLimit, p.CommitTotal * mb, p.CommitLimit * mb
    except Exception:
        return 0.0, 0.0, 0.0


def gpu_info() -> dict:
    """{'util': %, 'free_mb': MB, 'used_mb': MB} from nvidia-smi, or {} when there is none."""
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.free,memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10).stdout.strip().splitlines()[0]
        u, f, m = [float(x) for x in o.split(",")]
        return {"util": u, "free_mb": f, "used_mb": m}
    except Exception:
        return {}


def other_gpu_jobs(me: int | None = None) -> list[str]:
    """Command lines of other processes that train on this GPU (bot.imitate train, gpu_learner, bot.rl, modal-free local)."""
    import psutil
    me = me or os.getpid()
    mine = {me} | {p.pid for p in psutil.Process(me).parents()}
    out = []
    for p in psutil.process_iter(["pid", "cmdline"]):
        try:
            c = " ".join(p.info["cmdline"] or [])
        except Exception:
            continue
        if p.info["pid"] in mine or "train_local" in c:
            continue
        if re.search(r"bot\.imitate\s+train|gpu_learner|bot[./\\]rl\b|bot\.rl\b|bot\.impala\b", c):
            out.append(f"pid {p.info['pid']}: {c[:160]}")
    return out


# ---------------------------------------------------------------- pure rules (tests/test_train_local.py)
def data_is_local(path: str, drives=None) -> tuple[bool, str]:
    drives = drives or LOCAL_DRIVES
    p = os.path.abspath(path) if not path.startswith("\\\\") else path
    if p.startswith("\\\\"):
        return False, f"{path} is a network path"
    d = os.path.splitdrive(p)[0].rstrip(":").upper()
    if d and d not in drives:
        return False, f"{path} is on {d}: (the slow HDD / not a local SSD; allowed drives: {''.join(sorted(drives))}); copy it to C:\\WarRoomBot first"
    return True, ""


STREAM_CANDIDATES = (32, 24, 20, 16, 14, 12, 10, 8)      # the trainer takes any stream count (Streams(n) is generic)


def vram_need_mb(streams: int) -> float:
    """VRAM of a run: linear between the measured 8 / 16 / 32 streams (1.5 / 2.7 / 5.2 GB), plus the margin."""
    xs = sorted(VRAM_MB)
    for a, b in zip(xs, xs[1:]):
        if streams <= b:
            return VRAM_MB[a] + (VRAM_MB[b] - VRAM_MB[a]) * (streams - a) / (b - a) + VRAM_MARGIN_MB
    return VRAM_MB[xs[-1]] * streams / xs[-1] + VRAM_MARGIN_MB


def predict_delta_mb(streams: int, chunk: int) -> float:
    """Predicted peak commit growth of a run (fit in the constants above)."""
    return DELTA_BASE_MB + DELTA_PER_STREAM_MB * streams + DELTA_PER_FILE_MB * chunk


def preflight_need_mb(chunk: int, jump_mb: float = PRED_JUMP_MB) -> float:
    """Free commit that must remain at the predicted peak: the jump (prior) + this chunk's load estimate + 1 GB."""
    return jump_mb + RAM_PER_FILE_MB * chunk + MARGIN_MB


def peak_free_mb(used_mb: float, limit_mb: float, streams: int, chunk: int) -> float:
    return limit_mb - used_mb - predict_delta_mb(streams, chunk)


def pick_settings(vram_free_mb: float, used_mb: float, limit_mb: float, seq: int = 8, batch: int = BATCH, max_chunk: int = 256, cap_mb: float = JUMP_CAP_MB) -> dict:
    """Largest streams, then largest chunk, whose predicted peak leaves free commit >= jump + chunk load + 1 GB, with chunk >= 4x streams and
    VRAM for the streams. Raises ValueError (with the reasons) when nothing fits."""
    why = []
    for s in STREAM_CANDIDATES:
        if vram_free_mb < vram_need_mb(s):
            why.append(f"{s} streams need {vram_need_mb(s):.0f} MB VRAM, {vram_free_mb:.0f} free")
            continue
        if predict_delta_mb(s, 4 * s) > cap_mb:
            why.append(f"{s} streams: predicted own commit jump {predict_delta_mb(s, 4 * s):.0f} MB > cap {cap_mb:.0f} MB")
            continue
        room = limit_mb - used_mb - DELTA_BASE_MB - DELTA_PER_STREAM_MB * s - PRED_JUMP_MB - MARGIN_MB
        fit = min(max_chunk, int(room // (DELTA_PER_FILE_MB + RAM_PER_FILE_MB)), int((cap_mb - DELTA_BASE_MB - DELTA_PER_STREAM_MB * s) // DELTA_PER_FILE_MB))
        if fit < 4 * s:
            why.append(f"{s} streams (chunk >= {4 * s}): predicted peak leaves {peak_free_mb(used_mb, limit_mb, s, 4 * s):.0f} MB free, "
                       f"need {preflight_need_mb(4 * s):.0f}")
            continue
        chunk = max(4 * s, fit // 16 * 16)
        accum = min(range(1, 17), key=lambda x: (abs(s * seq * x - batch), x))      # effective batch closest to 512 (exact when s divides 64)
        return {"streams": s, "chunk": chunk, "accum": accum, "seq": seq, "min_free_mb": 500, "batch": s * seq * accum}
    raise ValueError("no setting fits: " + "; ".join(why))


def check_explicit(streams: int, chunk: int, vram_free_mb: float, used_mb: float, limit_mb: float) -> list[str]:
    """Rule violations of a chosen (streams, chunk): the errors an --override-reason downgrades to warnings."""
    e = []
    if chunk < 4 * streams:
        e.append(f"chunk {chunk} < 4 x streams {streams}: streams sit idle at the end of every chunk (fineD smoke3: GPU mean 23%, 43% of samples < 10%)")
    if predict_delta_mb(streams, chunk) > JUMP_CAP_MB:
        e.append(f"streams {streams} / chunk {chunk}: predicted own commit jump {predict_delta_mb(streams, chunk):.0f} MB > cap {JUMP_CAP_MB} MB (a guard stop next to other work)")
    free, need = peak_free_mb(used_mb, limit_mb, streams, chunk), preflight_need_mb(chunk)
    if limit_mb and free < need:
        e.append(f"streams {streams} / chunk {chunk}: predicted peak leaves {free:.0f} MB free commit, need {need:.0f} (jump + chunk load + 1 GB)")
    if streams <= 32 and vram_need_mb(streams) > vram_free_mb:
        e.append(f"{streams} streams need ~{vram_need_mb(streams):.0f} MB VRAM, {vram_free_mb:.0f} MB free")
    if streams > 32:
        e.append(f"{streams} streams overflow the 8 GB card (64 streams: 31 dec/s)")
    return e


class ResumeGate:
    """After a guard stop: True once free commit has stayed >= need_mb for hold_s; False after timeout_s; None while waiting."""

    def __init__(self, need_mb: float, hold_s: float = RESUME_HOLD_S, timeout_s: float = 1800.0):
        self.need_mb, self.hold_s, self.timeout_s, self.t0, self.since = need_mb, hold_s, timeout_s, None, None

    def feed(self, t: float, free_mb: float) -> bool | None:
        self.t0 = t if self.t0 is None else self.t0
        if free_mb >= self.need_mb:
            self.since = t if self.since is None else self.since
        else:
            self.since = None
        if self.since is not None and t - self.since >= self.hold_s:
            return True
        return False if t - self.t0 >= self.timeout_s else None


def remaining_budget_s(budget_s: float, used_s: float) -> float:
    """A resumed run trains the rest of the budget only, so 15 min in total stay 15 min."""
    return max(0.0, budget_s - used_s)


def resume_need_mb(jump_mb: float, predicted_delta_mb: float) -> float:
    """Free commit needed before a resume: the larger of the jump the guard measured and the predictor's peak, plus the guard's 1 GB margin."""
    return max(jump_mb, predicted_delta_mb) + MARGIN_MB


class CommitGuard:
    """Absolute-margin guard: stop when free commit < measured max jump + 1 GB (2 samples in a row), or < HARD_FREE_MB (at once)."""

    def __init__(self, prior_mb=JUMP_PRIOR_MB, margin_mb=MARGIN_MB, min_pairs=JUMP_MIN_PAIRS):
        self.prior, self.margin, self.last, self.jump, self.pairs, self.bad, self.min_pairs = prior_mb, margin_mb, None, 0.0, 0, 0, min_pairs

    def need_mb(self) -> float:
        return (self.jump if self.pairs >= self.min_pairs else max(self.jump, self.prior)) + self.margin

    def feed(self, used_mb: float, limit_mb: float, own_mb: float | None = None) -> str | None:
        """own_mb = commit of the trainer's own process tree: the jump is measured on it when given, so other programs' spikes (a pytest run, a build)
        do not inflate the margin this run must keep (5 Nov: system-wide jumps of 7.6-10.6 GB against an own jump of 3.6-5.2 GB)."""
        cur = used_mb if own_mb is None else own_mb
        if self.last is not None:
            self.jump, self.pairs = max(self.jump, cur - self.last), self.pairs + 1
        self.last = cur
        free = limit_mb - used_mb
        if free < HARD_FREE_MB:
            return f"free commit {free:.0f} MB < {HARD_FREE_MB} MB: allocation failure imminent"
        self.bad = self.bad + 1 if free < self.need_mb() else 0
        if self.bad >= 2:
            return f"free commit {free:.0f} MB < max jump {self.need_mb() - self.margin:.0f} MB + 1 GB"
        return None


def fast_commit_guard(proc, guard: "CommitGuard", stop: threading.Event, hit: dict, info=None, own=None, sample_s: float = FAST_SAMPLE_S, kill=None,
                      learn=None) -> None:
    """Run in a thread beside the child, 0.5 s samples (info() -> (commit %, used MB, limit MB); own() -> the tree's own commit MB or None).
    guard is a CommitGuard(min_pairs=FAST_MIN_PAIRS): it learns the biggest jump from these samples and stops on free < jump + 1 GB (2 in a row).
    A stop sets hit["why"] and the stop event (the launcher's loop then takes the usual guard stop and may resume). Free commit under
    KILL_FREE_MB kills the tree here at once (hit["killed"]). hit["peak"] = highest commit %. No percentage cap. learn() False (the
    learner's warm-up, rl_warm: its own start and the GPU cap filling are a one-off jump) = only that kill, nothing learned."""
    info, kill = info or commit_info, kill or kill_tree
    while not stop.is_set() and proc.poll() is None:
        pct, used, lim = info()
        hit["peak"] = max(hit.get("peak", 0.0), pct)
        if lim:
            if lim - used < KILL_FREE_MB:
                hit["why"], hit["killed"] = f"free commit {lim - used:.0f} MB < {KILL_FREE_MB} MB (0.5 s sample): tree killed at once", True
                kill(proc)
                stop.set()
                return
            if learn is not None and not learn():
                stop.wait(sample_s)
                continue
            o = own() if own else None
            if own is not None and o is None:
                guard.last = None        # no own sample (the tree ended, or unreadable): never a pair across two measures (5 Nov: an own
                stop.wait(sample_s)      # 6 MB then a system-wide 29.5 GB 'jump' made a resume wait for 30 GB free)
                continue
            why = guard.feed(used, lim, o)
            hit["jump"] = guard.jump
            if why:
                hit["why"] = f"{why} (0.5 s samples)"
                stop.set()
                return
        stop.wait(sample_s)


def tree_has_fast_step(root: str = ROOT) -> bool:
    """(5 Nov) The trainer this launcher starts (python -m bot.imitate from root) has the fast step (bot/imitate.py FastStep, branch
    v7-train-perf): 1.9x steps/s at batch 480, GPU 89%, at the old step's commit (docs/GPU_PLAYBOOK.md)."""
    try:
        return "class FastStep" in open(os.path.join(root, "bot", "imitate.py"), encoding="utf-8", errors="replace").read()
    except OSError:
        return False


def paging_spilling(series: list, thr: float = PAGING_PAGES_S, window: float = PAGING_WINDOW_S) -> bool:
    """series = [(t, pages_input_per_s)]: True when every sample of the last `window` s is >= thr and the window is covered."""
    if not series:
        return False
    t = series[-1][0]
    w = [(a, r) for a, r in series if t - a <= window + SAMPLE_S]      # one tick of slack: ticks are 15 s apart, so 3 samples span 30 s
    return t - w[0][0] >= window and all(r >= thr for _, r in w)


def pages_input_s() -> float | None:
    """Hard page faults served from disk, Pages Input/sec (typeperf, 1 s sample); None when unavailable."""
    try:
        o = subprocess.run(["typeperf", "\\Memory\\Pages Input/sec", "-sc", "1"], capture_output=True, text=True, timeout=10).stdout.splitlines()
        row = [ln for ln in o if ln.startswith('"') and "PDH" not in ln and "Memory" not in ln][-1]
        return float(row.split('","')[1].strip('"'))
    except Exception:
        return None


def budget_progress(elapsed_s: float, budget_min: float, step: int = 0, rate: float = 0.0) -> tuple[str, float, float, str]:
    """(label, done, total, unit) for bot/jobs.py: with a time budget the bar is seconds of the budget, so total and ETA come from it."""
    total = budget_min * 60.0
    done = min(elapsed_s, total)
    left = max(0.0, total - elapsed_s)
    return (f"local training: {budget_min:.1f} min budget, {int(left // 60)}:{int(left % 60):02d} left, step {step}, {rate:.2f} steps/s",
            done, total, "s")


def rl_progress(elapsed_s: float, budget_min: float, step: int = 0, rate: float = 0.0, max_steps: int = 0) -> tuple[str, float, float, str]:
    """(label, done, total, unit) for bot/jobs.py of an RL learner. (6 Nov) A block that ends at --max-steps is a bar of step / max-steps
    whose ETA comes from the measured steps/s; its 90-min time budget is only a cap (shown as the bar's ETA it read as the block taking
    longer and longer). Without --max-steps: the time budget, as budget_progress."""
    if not max_steps or max_steps <= 0:
        return budget_progress(elapsed_s, budget_min, step, rate)
    left = (max_steps - step) / rate if rate > 0 and step < max_steps else None
    eta = f"about {int(left // 60)}:{int(left % 60):02d} left at {rate:.2f} steps/s" if left is not None else f"{rate:.2f} steps/s"
    return (f"RL policy block: step {step} / {max_steps}, {eta} (time cap {budget_min:.0f} min)", float(min(step, max_steps)),
            float(max_steps), "steps")


def flag_int(flags: list, name: str, default: int = 0) -> int:
    """The int value of a `--name V` flag in a learner's argv (0 when absent)."""
    try:
        return int(flags[flags.index(name) + 1])
    except (ValueError, IndexError):
        return default


def diagnose(util_mean: float, waiting: str, free_mb: float, cpu_pct: float, since_line_s: float) -> str:
    """The likely bottleneck of a GPU under GPU_LOW, from the loader's own log lines and the host's load."""
    if waiting:
        return f"MEMORY GATE: the loader is waiting ({waiting.strip()}); free commit {free_mb:.0f} MB. Fix: --min-free-mb <= 500 (the rule is free commit, not free RAM), kill ghosts"
    if free_mb < JUMP_PRIOR_MB + MARGIN_MB:
        return f"MEMORY: free commit {free_mb:.0f} MB is near the guard; a smaller --chunk or closing programs frees it"
    if since_line_s > 180:
        return f"NO PROGRESS: no log line for {since_line_s:.0f} s (hung load or a dead feeder); check the child tree"
    if cpu_pct >= 85:
        return f"CPU: the training tree uses {cpu_pct:.0f}% of the cores; the Python batch gather / loader threads are the limit (GPU waits on them)"
    return (f"DATA WAIT: GPU {util_mean:.0f}%, CPU {cpu_pct:.0f}%, memory fine: the GPU idles while a chunk loads/pins or on short chunks; raise --chunk "
            f"(>= 4x streams) or check the data is on the SSD")


def diagnose_window(win: list, prof: list, waiting: str = "", since_line_s: float = 0.0) -> list[str]:
    """Why the GPU sat under GPU_LOW for a window. win: samples {t, util, step, pages, free_mb, cpu} (step / pages / cpu may be None);
    prof: the trainer's per-chunk 'prof:' lines in the window, {chunk, wait, gather, sync, other} seconds. Returns the causes found,
    most telling first ([] = none of the known ones). (4 Nov: the it09a run sat at 16-46% and the old rule said only 'data wait'
    with CPU 0%, measured on a fresh psutil object every tick; it knew nothing of steps frozen across samples or of paging.)"""
    out = []
    free = [w["free_mb"] for w in win if w.get("free_mb") is not None]
    pg = [w["pages"] for w in win if w.get("pages") is not None]
    if waiting:
        out.append(f"MEMORY GATE (commit gate): the loader is waiting ({waiting.strip()}); free commit {min(free, default=0):.0f} MB. Fix: --min-free-mb <= 500 "
                   f"(the rule is free commit, not free RAM), kill ghosts")
    if pg and (max(pg) >= PAGING_PAGES_S or sum(pg) / len(pg) >= PAGING_PAGES_S / 4):
        out.append(f"PAGING: Pages Input peaked {max(pg):.0f}/s, mean {sum(pg) / len(pg):.0f}/s over the window (idle PC: mean 30): RAM is spilling to disk "
                   f"while the loader and the trainer fight for it; a pack cache (WARROOM_LOAD_CACHE) or a smaller --chunk cuts it")
    if free and min(free) < JUMP_PRIOR_MB + MARGIN_MB:
        out.append(f"COMMIT GATE: free commit fell to {min(free):.0f} MB (guard {JUMP_PRIOR_MB + MARGIN_MB} MB); a smaller --chunk or closing programs frees it")
    if since_line_s > 180:
        out.append(f"NO PROGRESS: no log line for {since_line_s:.0f} s (hung load or a dead feeder); check the child tree")
    steps = [w["step"] for w in win if w.get("step") is not None]
    frozen = sum(1 for a, b in zip(steps, steps[1:]) if b == a)
    pt = sum(p["chunk"] for p in prof)
    if prof and pt > 0:
        wait = sum(p["wait"] for p in prof) / pt
        if wait >= 0.25:
            out.append(f"DATA WAIT: the training thread waited {100 * wait:.0f}% of {pt:.0f} s for the next chunk to load ({len(prof)} chunks; "
                       f"loader {sum(p.get('load', 0) for p in prof) / len(prof):.1f} s a chunk): the loader is the limit")
        else:
            sync, gather = sum(p["sync"] for p in prof) / pt, sum(p["gather"] for p in prof) / pt
            other = 1 - wait - sync - gather
            if other >= 0.5:
                out.append(f"LAUNCH BOUND / CPU BOUND: only {100 * wait:.0f}% of the time is data wait; {100 * other:.0f}% is the Python side of the step "
                           f"(kernel launches, loss code), the GPU waits on it: a bigger micro-batch (more --streams) fills it")
    elif frozen >= 2 and len(steps) >= 4:
        out.append(f"DATA WAIT: steps frozen across {frozen} of {len(steps) - 1} sample intervals (step {steps[-1]}) during chunk load; "
                   f"the trainer logs no per-chunk profile, so this is inferred")
    cpu = [w["cpu"] for w in win if w.get("cpu") is not None]
    if cpu and sum(cpu) / len(cpu) >= 85:
        out.append(f"CPU BOUND: the training tree uses {sum(cpu) / len(cpu):.0f}% of the cores; the Python batch gather / loader threads are the limit")
    return out


class Watch:
    """Rolling GPU-utilisation window; feed() returns a diagnosis string every LOW_WINDOW_S while util stays < GPU_LOW."""

    def __init__(self, window_s=LOW_WINDOW_S, low=GPU_LOW):
        self.window, self.low, self.s, self.last_say = window_s, low, [], -1e9
        self.win = []

    def feed(self, t: float, util: float, state: dict, free_mb: float, cpu: float, step=None, pages=None, prof=None) -> str | None:
        self.s.append((t, util))
        self.win.append({"t": t, "util": util, "step": step, "pages": pages, "free_mb": free_mb, "cpu": cpu})
        self.s = [x for x in self.s if t - x[0] <= self.window]
        self.win = [x for x in self.win if t - x["t"] <= self.window]
        if self.s[-1][0] - self.s[0][0] < self.window * 0.9 or any(u >= self.low for _, u in self.s) or t - self.last_say < self.window:
            return None
        self.last_say = t
        m = sum(u for _, u in self.s) / len(self.s)
        since = t - state.get("line_t", t)
        found = diagnose_window(self.win, [p for p in (prof or []) if p["t"] >= self.win[0]["t"]], state.get("waiting", ""), since)
        if found:
            return f"GPU mean {m:.0f}%: " + " | ".join(found) if not found[0].startswith(("MEMORY GATE", "NO PROGRESS")) else " | ".join(found)
        return diagnose(m, state.get("waiting", ""), free_mb, cpu, since)


# ---------------------------------------------------------------- launcher
def kill_tree(p: subprocess.Popen | None) -> None:
    if p is None or p.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
    else:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except Exception:
            p.kill()


_HOLDER = None


def take_lock(wait_s: float | None = None, out: str = "", who: str = "tools/train_local.py") -> None:
    """Take the one-learner lock (bot/learner_lock.py: atomic, alive = pid + create time, stale broken safely); wait up to
    WARROOM_LOCK_WAIT_S (default 600) for another holder, then refuse. The learner this launcher starts inherits it (ancestor)."""
    global _HOLDER
    sys.path.insert(0, ROOT)
    from bot import learner_lock
    os.makedirs(os.path.dirname(LOCK), exist_ok=True)
    w = float(os.environ.get("WARROOM_LOCK_WAIT_S", "600")) if wait_s is None else wait_s
    _HOLDER = learner_lock.acquire(who, out=out, wait_s=w, log=lambda m: print("[train_local] " + m, flush=True))


def release_lock() -> None:
    if _HOLDER is not None:
        _HOLDER.release()


def lock_holder() -> dict | None:
    """The live holder's record of the learner lock, or None."""
    sys.path.insert(0, ROOT)
    from bot import learner_lock
    rec, _ = learner_lock.read(LOCK)
    return rec if rec is not None and learner_lock.alive(rec) and rec.get("pid") != os.getpid() else None


def parse_recipe(rec: str) -> list[str]:
    if rec.startswith("@"):
        f, _, more = rec[1:].partition(" ")
        rec = " ".join(open(f, encoding="utf-8").read().split()) + " " + more
    return shlex.split(rec.replace("\\", "\\\\") if os.name == "nt" else rec)


def strip_flags(flags: list[str], names=LOADER_FLAGS) -> tuple[list[str], dict]:
    """Remove the loader flags (and their value) from a recipe; returns (rest, {flag: value}) so the launcher can warn."""
    rest, found, i = [], {}, 0
    while i < len(flags):
        if flags[i] in names:
            found[flags[i]] = flags[i + 1] if i + 1 < len(flags) else ""
            i += 2
        else:
            rest.append(flags[i])
            i += 1
    return rest, found


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", default="")
    ap.add_argument("--recipe", default="", help="imitate train flags as one string, or @file (loader flags in it are replaced by the auto-pick)")
    ap.add_argument("--max-minutes", type=float, default=0.0)
    ap.add_argument("--streams", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--accum", type=int, default=0)
    ap.add_argument("--min-free-mb", type=int, default=0)
    ap.add_argument("--override-reason", default="", help="required with an explicit --streams/--chunk/--accum/--min-free-mb or a recipe's own")
    ap.add_argument("--grace-min", type=float, default=10.0, help="time past the budget (load + final save) before the tree is killed")
    ap.add_argument("--warmup-s", type=float, default=WARMUP_S)
    ap.add_argument("--load-cache", default=os.path.join(WRB, "loadcache"),
                    help="folder of pre-decoded memory-mapped packs (bot/loadcache.py; built lazily on the first pass, tools/build_loader_cache.py ahead); '' = off")
    ap.add_argument("--no-auto-resume", dest="auto_resume", action="store_false",
                    help="a guard stop (commit margin / paging) ends the run; default: keep the lock, wait for room, resume with the rest of the budget (max 3 stops)")
    ap.add_argument("--resume-wait-min", type=float, default=30.0, help="how long to wait for free commit after a guard stop before giving up")
    ap.add_argument("--test-force-stop-s", type=float, default=0.0, help="test only: force one guard stop this many seconds in, to exercise auto-resume live")
    ap.add_argument("--old-step", action="store_true",
                    help="allow the old training step (a tree without FastStep, or WARROOM_FAST=0); needs --override-reason")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("extra", nargs="*", help="more imitate train flags after --")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    summary = {"out": a.out, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "samples": [], "diagnoses": [], "warnings": [], "stop_reason": ""}
    sp = os.path.join(a.out, "train_local_summary.json")

    def save():
        with open(sp, "w") as f:
            json.dump(summary, f, indent=1)

    # --- preflight
    errs, warns = [], summary["warnings"]
    flags, from_recipe = strip_flags(parse_recipe(a.recipe) + a.extra) if a.recipe or a.extra else ([], {})
    explicit = {k: v for k, v in {"--streams": a.streams, "--chunk": a.chunk, "--accum": a.accum, "--min-free-mb": a.min_free_mb}.items() if v}
    if explicit and not a.override_reason:
        errs.append(f"explicit {explicit} needs --override-reason \"why the playbook's auto-pick is wrong\" (docs/GPU_PLAYBOOK.md)")
    if from_recipe:
        warns.append(f"recipe loader flags {from_recipe} replaced by the auto-pick (use --override-reason with explicit flags to keep your own)")
    # (5 Nov) the fast step is the default: a tree without it, or WARROOM_FAST=0, only with --old-step and a reason
    if not tree_has_fast_step():
        (warns if a.old_step and a.override_reason else errs).append(
            f"{ROOT}: bot/imitate.py has no FastStep (5 Nov: 1.9x steps/s, GPU 89% at the old commit): launch from a tree with branch "
            f"v7-train-perf merged (docs/GPU_PLAYBOOK.md), or --old-step with --override-reason")
    elif os.environ.get("WARROOM_FAST", "1") == "0" and not (a.old_step and a.override_reason):
        errs.append("WARROOM_FAST=0 runs the old step (about half the speed): --old-step with --override-reason \"why\"")
    ok, why = data_is_local(a.data)
    if not ok:
        errs.append(why)
    elif not os.path.isdir(a.data):
        errs.append(f"data folder {a.data} does not exist")
    cc, cc_total, cc_limit = commit_info()
    free_now = cc_limit - cc_total
    if cc_limit and free_now < JUMP_PRIOR_MB + MARGIN_MB:
        errs.append(f"free commit {free_now:.0f} MB < {JUMP_PRIOR_MB + MARGIN_MB} MB (jump prior + 1 GB): sweep ghosts (taskkill /T /F), not training")
    g = gpu_info()
    if not g:
        errs.append("nvidia-smi gave nothing: no usable GPU")
    others = other_gpu_jobs()
    if others:
        errs.append("another GPU training is running: " + " | ".join(others))
    vram = g.get("free_mb", 0.0)
    auto = False
    try:
        pick = pick_settings(vram, cc_total, cc_limit)
    except ValueError as e:
        pick = None
        if not explicit:
            errs.append(str(e))
    use = dict(pick or {})
    for k, f in (("--streams", "streams"), ("--chunk", "chunk"), ("--accum", "accum"), ("--min-free-mb", "min_free_mb")):
        if explicit.get(k):
            use[f] = explicit[k]
    if explicit and "streams" in use and "chunk" in use:
        v = check_explicit(use["streams"], use["chunk"], vram, cc_total, cc_limit)
        (warns if a.override_reason else errs).extend(v)
    auto = not explicit
    summary.update(commit_pct=cc, commit_free_mb=free_now, commit_limit_mb=cc_limit, vram_free_mb=vram, settings=use, auto_picked=auto, override_reason=a.override_reason)
    if a.max_minutes <= 0:
        warns.append("no --max-minutes: progress and ETA will be epoch-based (the bar can show 'pass 1/1000'); give a time budget")
    if a.load_cache:
        try:
            import shutil
            os.makedirs(a.load_cache, exist_ok=True)
            fr = shutil.disk_usage(a.load_cache).free / 2 ** 30
            if fr < CACHE_MIN_FREE_GB:
                warns.append(f"load cache {a.load_cache}: only {fr:.1f} GB free (< {CACHE_MIN_FREE_GB} GB): packs are skipped when a write fails, decode stays in the loader thread")
        except OSError as e:
            warns.append(f"load cache unusable ({e}): decoding in the loader thread")
    summary["errors"] = errs
    for w in warns:
        print(f"[train_local] WARN {w}", flush=True)
    if errs:
        for e in errs:
            print(f"[train_local] REFUSED {e}", flush=True)
        summary["stop_reason"] = "preflight refused"
        save()
        return 2
    cmd = [GPU_PY, "-u", "-m", "bot.imitate", "train", "--data", a.data, "--out", a.out] + (["--init", os.path.abspath(a.init)] if a.init else [])
    if a.max_minutes:
        cmd += ["--max-minutes", str(a.max_minutes)]
        if "--epochs" not in flags:
            cmd += ["--epochs", "1000"]            # the budget ends the run
    cmd += flags + ["--streams", str(use["streams"]), "--chunk", str(use["chunk"]), "--accum", str(use["accum"]),
                    "--min-free-mb", str(use.get("min_free_mb", 500)), "--max-commit", "100"]      # the launcher owns the commit guard
    if "--seq" not in flags:
        cmd += ["--seq", str(use.get("seq", 8))]
    if "--val-files" not in flags:
        cmd += ["--val-files", "8"]
    summary["cmd"] = cmd
    print(f"[train_local] settings {use} ({'auto-picked' if auto else 'override: ' + a.override_reason}); VRAM free {vram:.0f} MB, commit {cc:.0f}% "
          f"(free {free_now:.0f} MB; predicted peak leaves {peak_free_mb(cc_total, cc_limit, use['streams'], use['chunk']):.0f} MB)", flush=True)
    if a.dry_run:
        print("[train_local] dry run, command: " + " ".join(cmd), flush=True)
        summary["stop_reason"] = "dry run"
        save()
        return 0

    # --- run
    import psutil
    take_lock(out=a.out)
    env = dict(os.environ, WARROOM_LOAD_PROCS="0", PYTHONPATH=ROOT)
    if a.load_cache:
        env["WARROOM_LOAD_CACHE"] = a.load_cache
        summary["load_cache"] = a.load_cache
    kw = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
    budget_s = a.max_minutes * 60.0
    t0 = time.time()
    st = {"waiting": "", "line_t": time.time(), "step": 0, "step_t": time.time(), "rate": 0.0, "prof": []}
    pg, cur, gd = [], {"proc": None}, {"guard": CommitGuard(), "fast": CommitGuard(min_pairs=FAST_MIN_PAIRS)}
    base_used = commit_info()[1]
    summary["stops"], summary["resumes"] = [], []

    def cleanup(*_):
        kill_tree(cur["proc"])
        release_lock()
    atexit.register(cleanup)
    for sg in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sg, lambda *_: (cleanup(), os._exit(130)))
        except Exception:
            pass
    log = open(os.path.join(a.out, "train.log"), "w", encoding="utf-8", errors="replace")

    def attempt(resume: bool, used_s: float) -> tuple[str, str]:
        """One child run; a resume carries on from <out>/resume.pt (the child restores its own used budget). Returns (kind, why):
        'guard' (commit margin or paging stop: may resume), 'timeout', or 'done' (the child ended on its own)."""
        proc = subprocess.Popen(cmd + (["--resume"] if resume else []), cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace", **kw)
        cur["proc"] = proc
        st["waiting"], st["line_t"] = "", time.time()
        procs = {}
        a_t0 = time.time()

        def reader():
            for line in proc.stdout:
                log.write(line)
                log.flush()
                st["line_t"] = time.time()
                m = re.search(r"prof: chunk ([\d.]+) s = data wait ([\d.]+) \+ batch gather/H2D ([\d.]+) \+ GPU sync ([\d.]+) \+ python/launch ([\d.]+); its load \(background thread\) ([\d.]+) s", line)
                if m:
                    c_, w_, g_, sy_, o_, l_ = (float(x) for x in m.groups())
                    st["prof"].append({"t": time.time() - t0, "chunk": c_, "wait": w_, "gather": g_, "sync": sy_, "other": o_, "load": l_})
                if "waiting before loading" in line:
                    st["waiting"] = line
                elif line.startswith("  epoch"):
                    st["waiting"] = ""
                    m = re.search(r"step (\d+)/", line)
                    if m:
                        s_, now = int(m.group(1)), time.time()
                        if s_ > st["step"] and now > st["step_t"]:
                            st["rate"] = (s_ - st["step"]) / (now - st["step_t"])
                        st["step"], st["step_t"] = s_, now
                if "fast step:" in line and "batch inputs" in line or "fast step off" in line:
                    summary["fast_step"] = line.strip()      # (5 Nov) which training step ran: FastStep's first line, or the old step's note
                if line.startswith(("  epoch", "--max-minutes", "done in", "Traceback", "  waiting", "  NOTE", "  resumed", "  fast step:",
                                    "  fast step off")):
                    print("  | " + line.rstrip(), flush=True)
        th = threading.Thread(target=reader, daemon=True)
        th.start()
        hit, kill_stop = {}, threading.Event()       # the 0.5 s guard (fast_commit_guard): adaptive margin stop, last-resort kill under 1 GB free

        def own_mb():
            try:
                root_ = psutil.Process(proc.pid)
                return sum(p.memory_info().pagefile for p in [root_] + root_.children(recursive=True)) / 2 ** 20
            except Exception:
                return None
        kt = threading.Thread(target=fast_commit_guard, args=(proc, gd["fast"], kill_stop, hit), kwargs={"own": own_mb}, daemon=True)
        kt.start()
        watch, first_el, step0 = Watch(), None, st["step"]
        hard = a_t0 + remaining_budget_s(budget_s, used_s) + a.grace_min * 60 if budget_s else float("inf")
        try:
            while proc.poll() is None:
                kill_stop.wait(SAMPLE_S)
                if hit.get("why"):
                    break
                el = time.time() - t0
                guard = gd["guard"]
                guard.jump = max(guard.jump, gd["fast"].jump)      # the 0.5 s samples' jump counts in the 15 s guard's margin too
                gi, (cc, used_mb, lim_mb) = gpu_info(), commit_info()
                pr = pages_input_s()
                if pr is not None:
                    pg.append((el, pr))
                try:       # (4 Nov) one Process object per pid kept between ticks: cpu_percent(None) on a fresh one is always 0.0
                    root = psutil.Process(proc.pid)
                    tree = [root] + root.children(recursive=True)
                    cpu = sum(procs.setdefault(p.pid, p).cpu_percent(None) for p in tree) / (psutil.cpu_count() or 1)
                    own = sum(p.memory_info().pagefile for p in tree) / 2 ** 20
                except Exception:
                    cpu, own = 0.0, None
                row = {"t": round(el), "gpu": gi.get("util"), "vram_mb": gi.get("used_mb"), "commit": round(cc, 1), "free_commit_mb": round(lim_mb - used_mb),
                       "pages_in_s": None if pr is None else round(pr), "cpu": round(cpu), "step": st["step"], "steps_s": round(st["rate"], 2)}
                summary["samples"].append(row)
                cur["peak_used"] = max(cur.get("peak_used", 0.0), used_mb)
                print(f"[train_local] {int(el // 60)}:{int(el % 60):02d} GPU {row['gpu']}% VRAM {row['vram_mb'] or 0:.0f} MB commit {cc:.0f}% (free {lim_mb - used_mb:.0f} MB, need {guard.need_mb():.0f}) pages-in {pr if pr is None else round(pr)}/s CPU {cpu:.0f}% "
                      f"step {st['step']} {st['rate']:.2f} steps/s", flush=True)
                try:
                    from bot import jobs
                    if budget_s:
                        jobs.update("train_" + os.path.basename(os.path.normpath(a.out)), *budget_progress(used_s + time.time() - a_t0, a.max_minutes, st["step"], st["rate"]))
                except Exception:
                    pass
                if el > a.warmup_s and gi.get("util") is not None:
                    d = watch.feed(el, gi["util"], st, lim_mb - used_mb, cpu, step=st["step"], pages=pr, prof=st["prof"])
                    if d:
                        print(f"[train_local] GPU under {GPU_LOW:.0f}% for {LOW_WINDOW_S:.0f} s: {d}", flush=True)
                        summary["diagnoses"].append({"t": round(el), "text": d})
                why_stop = guard.feed(used_mb, lim_mb, own) if lim_mb else None
                if st["step"] > step0 and first_el is None:
                    first_el = el      # (4 Nov) the first chunk's cold read of the memory-mapped cache is 10-60k pages/s and is not spilling: paging counts from the first trained step
                if why_stop is None and first_el is not None and psutil.virtual_memory().available / 2 ** 20 < PAGING_AVAIL_MB and paging_spilling([x for x in pg if x[0] >= first_el]):
                    why_stop = (f"paging: Pages Input >= {PAGING_PAGES_S:.0f}/s for {PAGING_WINDOW_S:.0f} s, real RAM is spilling to disk; restart with smaller "
                                f"streams (now {use['streams']}) or chunk")
                if why_stop is None and a.test_force_stop_s and not summary["stops"] and el > a.test_force_stop_s:
                    why_stop = f"test-forced stop at {a.test_force_stop_s:g} s (--test-force-stop-s)"
                if why_stop:
                    return "guard", why_stop
                if time.time() > hard:
                    return "timeout", f"timeout: {a.max_minutes} min budget + {a.grace_min} min grace exceeded"
                save()
            if hit.get("why"):
                return "guard", hit["why"]
        finally:
            kill_stop.set()
            summary["peak_commit_0_5s"] = max(summary.get("peak_commit_0_5s") or 0.0, round(hit.get("peak", 0.0), 2))
            kill_tree(proc)
            th.join(5)
            kt.join(5)
        if hit.get("why"):          # the child ended in the same instant the cap was hit
            return "guard", hit["why"]
        return "done", ""

    kind, why, used_s = "done", "", 0.0
    try:
        while True:
            t_a = time.time()
            kind, why = attempt(bool(summary["resumes"]) and os.path.isfile(os.path.join(a.out, "resume.pt")), used_s)
            used_s += time.time() - t_a
            if kind != "guard":
                break
            try:       # the child's own training clock at its last saved chunk (wall time also counts its start-up and the lost partial chunk)
                used_s = float(json.load(open(os.path.join(a.out, "resume.pt.json")))["elapsed"])
            except (OSError, ValueError, KeyError):
                pass
            n = len(summary["stops"]) + 1
            summary["stops"].append({"t": round(time.time() - t0), "step": st["step"], "reason": why, "attempt": n})
            summary["stop_reason"] = f"{why}: tree stopped (resume.pt is saved at each chunk end)"
            print(f"[train_local] STOP {n}/{AUTO_RESUME_STOPS}: {why}", flush=True)
            can = bool(a.auto_resume and budget_s and remaining_budget_s(budget_s, used_s) > MIN_RESUME_S)      # without a resume.pt yet the run starts again from --init (nothing was trained)
            if not can or n >= AUTO_RESUME_STOPS:
                if not can and a.auto_resume and budget_s:
                    summary["stop_reason"] += "; budget used up, no resume"
                if can:
                    summary["stop_reason"] += f"; gave up after {n} stops"
                break
            save()
            jmp = max(gd["guard"].jump, gd["fast"].jump)        # the guard's own survival rule is jump + 1 GB; peak-over-base also counts other programs' growth, so it over-waits
            need = resume_need_mb(jmp, jmp if jmp > 0 else predict_delta_mb(use["streams"], use["chunk"]))
            gate = ResumeGate(need, RESUME_HOLD_S, a.resume_wait_min * 60.0)
            print(f"[train_local] lock kept; waiting up to {a.resume_wait_min:g} min for free commit "
                  f">= {need:.0f} MB for {RESUME_HOLD_S:.0f} s", flush=True)
            while True:
                _, u_mb, l_mb = commit_info()
                ok = gate.feed(time.time(), l_mb - u_mb)
                if ok is not None:
                    break
                time.sleep(RESUME_POLL_S)
            if not ok:
                summary["stop_reason"] += f"; no room for {a.resume_wait_min:g} min: gave up"
                break
            summary["resumes"].append({"t": round(time.time() - t0), "after_stop": n, "budget_used_s": round(used_s), "budget_left_s": round(remaining_budget_s(budget_s, used_s))})
            gd["guard"] = CommitGuard()
            gd["fast"].last, gd["fast"].bad = None, 0      # keep the learned jump; the first sample after the restart is no pair
            print(f"[train_local] RESUME {n}: budget left {remaining_budget_s(budget_s, used_s):.0f} s", flush=True)
    finally:
        kill_tree(cur["proc"])
        release_lock()
        try:        # (4 Nov) the bar of a run that ended must go: a stale one kept showing a growing ETA
            from bot import jobs
            jobs.finish("train_" + os.path.basename(os.path.normpath(a.out)))
        except Exception:
            pass
    if kind == "timeout":
        summary["stop_reason"] = why
        print(f"[train_local] {why}", flush=True)
    rc = cur["proc"].poll()
    ss = [s for s in summary["samples"] if s["t"] > a.warmup_s and s["gpu"] is not None]
    summary.update(rc=rc, seconds=round(time.time() - t0), mean_gpu_after_warmup=round(sum(s["gpu"] for s in ss) / len(ss), 1) if ss else None,
                   peak_commit=max((s["commit"] for s in summary["samples"]), default=None), final_step=st["step"],
                   max_commit_jump_mb=round(max(gd["guard"].jump, gd["fast"].jump)), peak_pages_in_s=max((r for _, r in pg), default=None))
    summary["stop_reason"] = summary["stop_reason"] or ("ok" if rc == 0 else f"child rc={rc}")
    save()
    print(f"[train_local] done: {summary['stop_reason']}; mean GPU {summary['mean_gpu_after_warmup']}%, peak commit {summary['peak_commit']}% "
          f"(0.5 s samples: {summary.get('peak_commit_0_5s')}%), step: {summary.get('fast_step', '?')[:60]}, summary {sp}", flush=True)
    return 0 if summary["stop_reason"] == "ok" else 1


# ---------------------------------------------------------------- system 3: the RL learner (bot/impala.py, docs/RL_PIPELINE.md)
# (4 Nov, the operator) the RL learner runs on the launcher's margin rule (91eb344, the user's of 4 Nov: free commit >= the largest measured
# jump + 1 GB, the hard floor, paging), NOT a fixed 85 % cap: smoke2 / smoke3 were stopped at 86 % with 4.8 GB still free
RL_BASE_MB = 2500                   # the learner's own commit without the GPU (smoke2, measured: 4944 MB private with ~2.4 GB reserved on the GPU)
# (smoke1, 4 Nov, measured) on this PC every GB the CUDA caching allocator reserves is also a GB of the process's commit charge, so the
# learner's commit is RL_BASE_MB + its GPU cap (--gpu-cap-gb) + its segment queue (--queue-mb)
RL_STEP = re.compile(r"\[impala\] \d+:\d\d step (\d+) ")
# (5 Nov 22:33) the warm-up also lasts until the learner's first RL_WARM_STEPS steps: its first step fills the GPU cap (VRAM 0.9 -> 3.9 GB,
# +4.3 GB commit); after a 72 s first publish that came after the fixed 60 s, the 15 s guard learned it as a steady-state jump and stopped
# the continuation at step 1668 (need 5.3 GB, free 4.5-5.3 GB). In the warm-up only the hard floors hold (the 0.5 s kill under 1 GB free,
# HARD_FREE_MB); jumps are learned from the steady state. A memory-guard stop then waits for room and resumes (RL_RESUMES), re-armed.
RL_WARM_STEPS = 10
RL_RESUMES = 3


def rl_warm(el: float, warmup_s: float, step: int, first_step) -> bool:
    """The learner's warm-up: before warmup_s s, or before its first RL_WARM_STEPS steps (first_step = the first step it logged)."""
    return el <= warmup_s or first_step is None or step - first_step < RL_WARM_STEPS


def rl_resume_need_mb(own_mb: float, jump_mb: float) -> float:
    """Free commit before a stopped learner starts again: its own commit + the margin rule (max(measured jump, prior) + 1 GB)."""
    return own_mb + max(jump_mb, JUMP_PRIOR_MB) + MARGIN_MB


def rl_cmd(a, flags: list, minutes: float) -> list:
    return [GPU_PY, "-u", "-m", "bot.impala", "--run", a.run, "--max-minutes", f"{minutes:.2f}"] + flags


def main_rl(argv=None) -> int:
    """tools/train_local.py rl --run DIR --max-minutes M [--wait-lock-min W] -- <bot.impala flags>

    System 3's learner through this launcher: the same preflight (one learner on the PC: the lock, waited for at most --wait-lock-min, and
    the process scan; free VRAM; free commit for the learner's own + the jump prior + 1 GB; the run folder on the SSD; lr > 0 only with --approved), the same
    watchdog (GPU util with the bottleneck diagnosis, steps/s from the learner's status lines, the commit guard, paging, the budget) and the
    whole-tree kill. A guard stop first asks the learner to stop (<run>/STOP: checkpoint, acks, summary), then kills the tree."""
    ap = argparse.ArgumentParser(prog="tools/train_local.py rl", description=main_rl.__doc__.split("\n\n")[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--max-minutes", type=float, required=True)
    ap.add_argument("--grace-min", type=float, default=5.0)
    ap.add_argument("--wait-lock-min", type=float, default=0.0, help="wait at most this long for another GPU training to end (timed)")
    ap.add_argument("--vram-need-mb", type=float, default=3000.0)
    ap.add_argument("--warmup-s", type=float, default=WARMUP_S)
    ap.add_argument("--resume-wait-min", type=float, default=30.0, help="after a memory-guard stop, wait at most this long for room to resume")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("extra", nargs="*", help="bot.impala flags after --")
    a = ap.parse_args(argv)
    os.makedirs(a.run, exist_ok=True)
    summary = {"run": a.run, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "samples": [], "diagnoses": [], "stop_reason": ""}
    sp = os.path.join(a.run, "train_local_rl_summary.json")

    def save():
        with open(sp, "w") as f:
            json.dump(summary, f, indent=1)
    flags = list(a.extra)

    def flag(name, default=None):
        return flags[flags.index(name) + 1] if name in flags and flags.index(name) + 1 < len(flags) else default
    errs = []
    if (float(flag("--lr", 0) or 0) > 0 or float(flag("--value-lr", 0) or 0) > 0) and not (flag("--approved", "") or "").strip():
        errs.append("lr > 0 is real RL training: it needs explicit approval (--approved \"<the requirement, dated>\")")
    ok, why = data_is_local(a.run)
    if not ok:
        errs.append(why)
    t_wait = time.time() + a.wait_lock_min * 60.0
    while True:                                      # one GPU job on the PC: wait (timed) while another holds the lock or the GPU
        busy = other_gpu_jobs()
        j = lock_holder()
        if j:
            busy = busy + [f"lock {LOCK}: pid {j['pid']} ({j.get('who') or ''} {j.get('out')})"]
        if not busy or time.time() >= t_wait:
            break
        print(f"[train_local rl] waiting for the GPU ({len(busy)} job(s): {busy[0][:120]}); {max(0, t_wait - time.time()) / 60:.1f} min left", flush=True)
        time.sleep(15.0)
    if busy:
        errs.append("another GPU training is running: " + " | ".join(busy))
    cc, used, limit = commit_info()
    g = gpu_info()
    if not g:
        errs.append("nvidia-smi gave nothing: no usable GPU")
    elif g["free_mb"] < a.vram_need_mb:
        errs.append(f"{g['free_mb']:.0f} MB VRAM free, the learner needs {a.vram_need_mb:.0f}")
    own = RL_BASE_MB + 1024.0 * float(flag("--gpu-cap-gb", 2.0)) + float(flag("--queue-mb", 256))      # bot.impala's defaults
    if limit and limit - used < own + JUMP_PRIOR_MB + MARGIN_MB:
        errs.append(f"free commit {limit - used:.0f} MB < the learner's {own:.0f} MB + max jump {JUMP_PRIOR_MB} + margin {MARGIN_MB}")
    summary.update(commit_pct=round(cc, 1), free_commit_mb=round(limit - used), vram_free_mb=g.get("free_mb"), errors=errs, learner_commit_mb=round(own))
    cmd = rl_cmd(a, flags, a.max_minutes)
    summary["cmd"] = cmd
    if errs:
        for e in errs:
            print(f"[train_local rl] REFUSED {e}", flush=True)
        summary["stop_reason"] = "preflight refused"
        save()
        return 2
    print(f"[train_local rl] preflight ok: VRAM free {g['free_mb']:.0f} MB, commit {cc:.0f}% (free {limit - used:.0f} MB)", flush=True)
    if a.dry_run:
        print("[train_local rl] dry run, command: " + " ".join(cmd), flush=True)
        summary["stop_reason"] = "dry run"
        save()
        return 0
    import psutil                                    # (5 Nov) it was never imported here: own_mb() and the CPU % were silently None / 0
    take_lock(wait_s=0, out=a.run, who="tools/train_local.py rl")
    env = dict(os.environ, PYTHONPATH=ROOT)
    kw = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
    cur = {"proc": None}

    def cleanup(*_):
        if cur["proc"] is not None:
            kill_tree(cur["proc"])
        release_lock()
    atexit.register(cleanup)
    for sg in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sg, lambda *_: (cleanup(), os._exit(130)))
        except Exception:
            pass
    st = {"line_t": time.time(), "step": 0, "step_t": time.time(), "rate": 0.0, "waiting": "", "first": None}
    log = open(os.path.join(a.run, "learner.log"), "a", encoding="utf-8", errors="replace")
    t0 = time.time()
    hard = t0 + (a.max_minutes + a.grace_min) * 60.0
    summary.update(stops=[], resumes=[])
    acc = {"peak": 0.0, "fast_jump": 0.0, "jump": 0.0, "need": 0.0, "own_peak": 0.0}

    def run_once(minutes: float):
        """One learner process: started, watched, stopped. -> (kind, why, rc): kind "guard" = a memory guard stopped it (it may resume),
        "timeout" = the budget, "done" = it ended by itself. The guards are new for each process (re-armed), and so is its warm-up."""
        proc = subprocess.Popen(rl_cmd(a, flags, minutes), cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                encoding="utf-8", errors="replace", **kw)
        cur["proc"] = proc
        st["first"] = None

        def reader():
            for line in proc.stdout:
                log.write(line)
                log.flush()
                st["line_t"] = time.time()
                m = RL_STEP.search(line)
                if m:
                    s_, now = int(m.group(1)), time.time()
                    if st["first"] is None:
                        st["first"] = s_
                    if s_ > st["step"] and now > st["step_t"]:
                        st["rate"] = (s_ - st["step"]) / (now - st["step_t"])
                    st["step"], st["step_t"] = s_, now
                print("  | " + line.rstrip(), flush=True)
        th = threading.Thread(target=reader, daemon=True)
        th.start()
        t1 = time.time()
        watch, guard, pages = Watch(), CommitGuard(prior_mb=JUMP_PRIOR_MB), []
        hit, fast_stop, warm = {}, threading.Event(), {"on": True}

        def own_mb():
            try:
                root_ = psutil.Process(proc.pid)
                v = sum(p_.memory_info().pagefile for p_ in [root_] + root_.children(recursive=True)) / 2 ** 20
                acc["own_peak"] = max(acc["own_peak"], v)
                return v
            except Exception:
                return None
        # the 0.5 s guard from the start: kill-only in the warm-up (the hard floor under 1 GB free), it learns jumps after it
        fast = threading.Thread(target=fast_commit_guard, args=(proc, CommitGuard(min_pairs=FAST_MIN_PAIRS), fast_stop, hit),
                                kwargs={"own": own_mb, "sample_s": FAST_SAMPLE_S, "learn": lambda: not warm["on"]}, daemon=True)
        fast.start()
        kind, why = "done", ""
        try:
            while proc.poll() is None:
                fast_stop.wait(SAMPLE_S)
                el, elt = time.time() - t1, time.time() - t0
                warm["on"] = rl_warm(el, a.warmup_s, st["step"], st["first"])
                gi, (cc, used, limit) = gpu_info(), commit_info()
                pr = pages_input_s()
                if pr is not None:
                    pages.append((el, pr))
                try:
                    root = psutil.Process(proc.pid)
                    cpu = sum(p.cpu_percent(None) for p in [root] + root.children(recursive=True)) / (psutil.cpu_count() or 1)
                except Exception:
                    cpu = 0.0
                row = {"t": round(elt), "gpu": gi.get("util"), "vram_mb": gi.get("used_mb"), "commit": round(cc, 1), "free_commit_mb": round(limit - used),
                       "pages_in_s": pr, "cpu": round(cpu), "step": st["step"], "steps_s": round(st["rate"], 3), "warm": warm["on"]}
                summary["samples"].append(row)
                print(f"[train_local rl] {int(elt // 60)}:{int(elt % 60):02d} GPU {row['gpu']}% VRAM {row['vram_mb']} MB commit {cc:.0f}% CPU {cpu:.0f}% "
                      f"step {st['step']} {st['rate']:.2f} steps/s" + (" (warm-up)" if warm["on"] else ""), flush=True)
                try:
                    from bot import jobs
                    jobs.update("rl_" + os.path.basename(os.path.normpath(a.run)),
                                *rl_progress(elt, a.max_minutes, st["step"], st["rate"], flag_int(flags, "--max-steps")))
                except Exception:
                    pass
                if not warm["on"] and gi.get("util") is not None:
                    d = watch.feed(el, gi["util"], st, limit - used, cpu)
                    if d:
                        print(f"[train_local rl] GPU under {GPU_LOW:.0f}% for {LOW_WINDOW_S:.0f} s: {d}", flush=True)
                        summary["diagnoses"].append({"t": round(elt), "text": d})
                # the margin rule (91eb344): the guard learns the steady state's jumps; in the warm-up only the hard floors hold
                w = None
                if limit and limit - used < HARD_FREE_MB:
                    w = f"free commit {limit - used:.0f} MB < {HARD_FREE_MB} MB: allocation failure imminent"
                elif limit and not warm["on"]:
                    w = guard.feed(used, limit)
                if w is None and hit.get("why"):
                    w = hit["why"]
                if w is None and paging_spilling(pages):
                    w = f"paging: Pages Input/s >= {PAGING_PAGES_S:.0f} for {PAGING_WINDOW_S:.0f} s (RAM spills to disk)"
                if w is not None:
                    kind = "guard"
                elif time.time() > hard:
                    w, kind = f"timeout: {a.max_minutes} min budget + {a.grace_min} min grace exceeded", "timeout"
                if w:
                    why = w
                    print(f"[train_local rl] stopping: {why}", flush=True)
                    open(os.path.join(a.run, "STOP"), "w").close()      # the learner's clean stop: checkpoint, acks, summary
                    try:
                        proc.wait(timeout=90)
                    except subprocess.TimeoutExpired:
                        pass
                    break
                save()
        finally:
            fast_stop.set()
            kill_tree(proc)
            th.join(5)
        if not why and hit.get("why"):              # the 0.5 s guard killed the tree (under 1 GB free) before the loop saw it
            kind, why = "guard", hit["why"]
        acc.update(peak=max(acc["peak"], hit.get("peak", 0.0)), fast_jump=max(acc["fast_jump"], hit.get("jump", 0.0)),
                   jump=max(acc["jump"], guard.jump), need=max(acc["need"], guard.need_mb()))
        return kind, why, proc.poll()

    kind, why, rc = "done", "", None
    try:
        while True:
            kind, why, rc = run_once(max(0.5, a.max_minutes - (time.time() - t0) / 60.0))
            if kind != "guard":
                break
            n = len(summary["stops"]) + 1
            left_s = a.max_minutes * 60.0 - (time.time() - t0)
            summary["stops"].append({"t": round(time.time() - t0), "step": st["step"], "reason": why, "attempt": n})
            if n > RL_RESUMES or left_s < MIN_RESUME_S:
                why += f"; gave up after {n} stops" if n > RL_RESUMES else "; budget used up, no resume"
                break
            need = rl_resume_need_mb(acc["own_peak"] or own, max(acc["jump"], acc["fast_jump"]))
            print(f"[train_local rl] STOP {n}/{RL_RESUMES}: {why}; lock kept, waiting up to {a.resume_wait_min:g} min for free commit "
                  f">= {need:.0f} MB held {RESUME_HOLD_S:.0f} s", flush=True)
            save()
            gate = ResumeGate(need, RESUME_HOLD_S, a.resume_wait_min * 60.0)
            while True:
                _, u_mb, l_mb = commit_info()
                ok = gate.feed(time.time(), l_mb - u_mb)
                if ok is not None:
                    break
                time.sleep(RESUME_POLL_S)
            if not ok:
                why += f"; no room ({need:.0f} MB free) for {a.resume_wait_min:g} min: gave up"
                break
            left_s = a.max_minutes * 60.0 - (time.time() - t0)
            summary["resumes"].append({"t": round(time.time() - t0), "after_stop": n, "need_mb": round(need), "budget_left_s": round(left_s)})
            print(f"[train_local rl] RESUME {n}: free commit >= {need:.0f} MB for {RESUME_HOLD_S:.0f} s; {left_s / 60:.1f} min of the budget left",
                  flush=True)
            if left_s < MIN_RESUME_S:
                why += "; budget used up while waiting, no resume"
                break
    finally:
        if cur["proc"] is not None:
            kill_tree(cur["proc"])
        release_lock()
    summary["peak_commit_0_5s"] = round(acc["peak"], 2)
    summary["fast_guard_jump_mb"] = round(acc["fast_jump"])
    ss = [s_ for s_ in summary["samples"] if not s_.get("warm") and s_["gpu"] is not None]
    summary.update(rc=rc, seconds=round(time.time() - t0), final_step=st["step"],
                   mean_gpu_after_warmup=round(sum(s_["gpu"] for s_ in ss) / len(ss), 1) if ss else None,
                   peak_commit=max((s_["commit"] for s_ in summary["samples"]), default=None),
                   min_free_commit_mb=min((s_["free_commit_mb"] for s_ in summary["samples"]), default=None),
                   max_commit_jump_mb=round(acc["jump"]), guard_need_mb=round(acc["need"]), learner_commit_peak_mb=round(acc["own_peak"]))
    summary["stop_reason"] = why or ("ok" if rc == 0 else f"child rc={rc}")
    save()
    print(f"[train_local rl] done: {summary['stop_reason']}; mean GPU {summary['mean_gpu_after_warmup']}%, peak commit {summary['peak_commit']}%, "
          f"{len(summary['stops'])} guard stops, {len(summary['resumes'])} resumes, summary {sp}", flush=True)
    return 0 if summary["stop_reason"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main_rl(sys.argv[2:]) if sys.argv[1:2] == ["rl"] else main())
