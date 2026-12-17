"""LOCAL MODE actors (7 Nov, home network down / on mobile data): N actor games on THIS PC, feeding the learner's local stream
(bot/impala.py --local: pseudo host 'pc', spool <run>/spool_pc, weights = <run>/LATEST.json). No ssh, no Wine: the engine runs natively
(bot/bridge.py: WINE = os.name != 'nt'). One rl_actor process (bot/rl_actor.py, the same code the hosts run) per game; a finished game is
replaced at once.

    python -m bot.local_actors run --run C:\\WarRoomBot\\rl\\rlnp0 --n 6 [--levels L1,L2,..] [--exe WarRoomTrainer_aggro7.exe] [--g0 N]
        [--max-backlog 160] [--minutes M] [--extra "<rl_actor flags>"]
    <run>/ACTOR_OVERRIDE.json (levels, exe), when present, wins - the same opponent mix as the host actors.
    Stops on <run>/STOP_ACTORS, --minutes, or SIGTERM/Ctrl-C; every game is killed as a whole process tree (taskkill /T /F).
    <run>/local_actors_status.json every 5 s: games, running, commit numbers, the backlog.

--n is the CEILING. Games are started one every --ramp-s and only while (a) fewer than --n run, (b) the cores allow it (n < cores - 3),
(c) free commit >= the learner's biggest jump (--jump-mb, 4300) + 1 GB + the biggest commit one game's tree was measured at (never into
swap), (d) the learner's backlog (status.json queue_n + unsent) is under --max-backlog.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import signal
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
_orig_init = subprocess.Popen.__init__


def _nowin_init(self, *a, **k):                     # CREATE_NO_WINDOW for every Popen (as autopilot/nowin.py)
    k["creationflags"] = k.get("creationflags", 0) | 0x08000000
    _orig_init(self, *a, **k)


subprocess.Popen.__init__ = _nowin_init

PY = r"C:\WarRoomBot\venv\Scripts\python.exe"
DEFAULT_LEVELS = "hard_nocheat+oil,hard_nocheat+oil,hard_nocheat+oil,hard_cheat25+oil"
DEFAULT_EXTRA = "--units-decode any --move-bias 1.39 --adjudicate --adjudicate-audit 0.1 --no-plan"
BELOW_NORMAL = 0x00004000
NEW_GROUP = 0x00000200


def commit_free_mb() -> float:
    class PI(ctypes.Structure):
        _fields_ = [(n, ctypes.c_size_t) for n in ("cb", "CommitTotal", "CommitLimit", "CommitPeak", "PhysicalTotal", "PhysicalAvailable",
                                                   "SystemCache", "KernelTotal", "KernelPaged", "KernelNonpaged", "PageSize", "HandleCount",
                                                   "ProcessCount", "ThreadCount")]
    p = PI()
    p.cb = ctypes.sizeof(p)
    ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(p), p.cb)
    return (p.CommitLimit - p.CommitTotal) * p.PageSize / 2 ** 20


def tree_commit_mb(pid: int) -> float:
    """Private (committed) MB of a process and all its children."""
    import psutil
    try:
        root = psutil.Process(pid)
        tot = 0
        for pr in [root] + root.children(recursive=True):
            try:
                mi = pr.memory_info()
                tot += getattr(mi, "private", None) or mi.vms
            except psutil.Error:
                pass
        return tot / 2 ** 20
    except psutil.Error:
        return 0.0


def kill_tree(pid: int) -> None:
    subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, timeout=60, stdin=subprocess.DEVNULL)


def backlog(run: str):
    try:
        if time.time() - os.path.getmtime(os.path.join(run, "status.json")) > 120:
            return None
        st = json.load(open(os.path.join(run, "status.json")))
        return int(st.get("queue_n") or 0) + sum(int((x or {}).get("unsent") or 0) for x in (st.get("hosts") or {}).values())
    except (OSError, ValueError, TypeError):
        return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bot.local_actors")
    ap.add_argument("cmd", choices=["run"])
    ap.add_argument("--run", required=True)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--levels", default=DEFAULT_LEVELS)
    ap.add_argument("--exe", default="WarRoomTrainer_aggro7.exe")
    ap.add_argument("--T", type=int, default=64)
    ap.add_argument("--g0", type=int, default=0)
    ap.add_argument("--extra", default=DEFAULT_EXTRA)
    ap.add_argument("--minutes", type=float, default=0.0, help="game minutes cap per game (rl_actor --minutes; 0 = its default 40)")
    ap.add_argument("--run-minutes", type=float, default=0.0, help="stop the whole job after this long (0 = until STOP_ACTORS)")
    ap.add_argument("--max-backlog", type=int, default=160)
    ap.add_argument("--jump-mb", type=float, default=4300.0, help="the learner's biggest measured commit jump (train_local's rule: free >= jump + 1 GB)")
    ap.add_argument("--game-mb", type=float, default=1500.0, help="prior for one game's tree commit until measured")
    ap.add_argument("--ramp-s", type=float, default=20.0)
    ap.add_argument("--reserve-cores", type=int, default=3)
    ap.add_argument("--stop-file", default="")
    a = ap.parse_args(argv)
    run = a.run
    ov = os.path.join(run, "ACTOR_OVERRIDE.json")
    if os.path.exists(ov):
        o = json.load(open(ov))
        a.levels, a.exe = o.get("levels", a.levels), o.get("exe", a.exe)
        print(f"local_actors: override {ov}: levels {a.levels} exe {a.exe}", flush=True)
    levels = a.levels.split(",")
    stop_file = a.stop_file or os.path.join(run, "STOP_ACTORS")
    spool = os.path.join(run, "spool_pc")
    base = os.path.join(run, "local_actors")
    for d in (os.path.join(spool, "in"), base, os.path.join(base, "work"), os.path.join(run, "jobs")):
        os.makedirs(d, exist_ok=True)
    g = a.g0 or (70_000_000 + (int(time.time()) // 60 % 5000) * 100)
    env = dict(os.environ, WARROOM_TRAINER_EXE=a.exe, WARROOM_LEGAL="1", WARROOM_BUTTON_STATE="1", WARROOM_JOBS=os.path.join(run, "jobs"),
               PYTHONPATH=ROOT, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    cores = os.cpu_count() or 4
    cap_cores = max(1, cores - a.reserve_cores)
    running: dict = {}                      # pid -> (Popen, g, t0)
    st = {"ok": 0, "failed": 0, "quick_fail_run": 0, "game_mb_max": a.game_mb, "min_free_mb": None, "max_running": 0, "held": ""}
    t_start, t_spawn = time.time(), 0.0
    stopping = False

    def on_sig(*_):
        nonlocal stopping
        stopping = True
    for s in (signal.SIGINT, signal.SIGTERM, getattr(signal, "SIGBREAK", signal.SIGTERM)):
        try:
            signal.signal(s, on_sig)
        except (ValueError, OSError):
            pass
    outf = open(os.path.join(base, "actors.out"), "a", buffering=1)
    last_status = 0.0
    print(f"local_actors: run {run}, ceiling n={a.n}, cores {cores} (cap {cap_cores}), levels {levels}, exe {a.exe}, g0 {g}", flush=True)
    while True:
        now = time.time()
        if stopping or os.path.exists(stop_file) or (a.run_minutes and now - t_start > a.run_minutes * 60):
            break
        for pid, (p, gg, t0) in list(running.items()):          # finished games
            rc = p.poll()
            if rc is not None:
                running.pop(pid)
                if rc == 0:
                    st["ok"] += 1
                    st["quick_fail_run"] = 0
                else:
                    st["failed"] += 1
                    st["quick_fail_run"] = st["quick_fail_run"] + 1 if now - t0 < 90 else 0
                kill_tree(pid)                                   # whatever the game left (the engine process)
        for pid, (p, gg, t0) in running.items():                  # the biggest tree commit seen = the per-game need
            st["game_mb_max"] = max(st["game_mb_max"] if st["game_mb_max"] != a.game_mb else 0, tree_commit_mb(pid))
        free = commit_free_mb()
        st["min_free_mb"] = free if st["min_free_mb"] is None else min(st["min_free_mb"], free)
        need = a.jump_mb + 1024 + st["game_mb_max"]
        bl = backlog(run)
        why = ""
        if len(running) >= min(a.n, cap_cores):
            why = "at ceiling"
        elif free < need:
            why = f"free commit {free:.0f} < {need:.0f}"
        elif bl is not None and bl > a.max_backlog:
            why = f"learner backlog {bl} > {a.max_backlog}"
        elif st["quick_fail_run"] >= 5:
            why = "5 games in a row failed within 90 s: holding (look at actors.out)"
        elif now - t_spawn < a.ramp_s:
            why = "ramp"
        st["held"] = why
        if not why:
            lvl = levels[g % len(levels)]
            cmd = [PY, "-u", "-m", "bot.rl_actor", "--run", run, "--spool", spool, "--g", str(g), "--level", lvl, "--T", str(a.T),
                   "--out", os.path.join(base, "actors.jsonl"), "--host", "pc", "--work", os.path.join(base, "work", f"g{g}")]
            if a.minutes:
                cmd += ["--minutes", str(a.minutes)]
            cmd += a.extra.split()
            p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=outf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                 creationflags=BELOW_NORMAL | NEW_GROUP)
            running[p.pid] = (p, g, now)
            st["max_running"] = max(st["max_running"], len(running))
            g += 1
            t_spawn = now
        if now - last_status > 5:
            last_status = now
            d = dict(st, t=round(now, 1), time=time.strftime("%F %T"), running=len(running), cores=cores, free_commit_mb=round(free), need_mb=round(need),
                     backlog=bl, uptime_s=round(now - t_start), games=sorted(x[1] for x in running.values()))
            tmp = os.path.join(run, "local_actors_status.json.tmp")
            json.dump(d, open(tmp, "w"), indent=1)
            os.replace(tmp, os.path.join(run, "local_actors_status.json"))
        time.sleep(2.0)
    print(f"local_actors: stopping ({len(running)} running; ok {st['ok']} failed {st['failed']})", flush=True)
    for pid in list(running):
        kill_tree(pid)
    time.sleep(1.0)
    json.dump(dict(st, stopped=time.strftime("%F %T")), open(os.path.join(run, "local_actors_job.json"), "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
