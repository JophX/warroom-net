#!/scratch/user/venv/bin/python
"""regress3nov host runner (3 Nov 2026): the pass_18 regression ablations (docs/REGRESSION_3NOV.md). Copy of v10games/p18demo/runner.py
(itself a copy of the p18base runner that played the pass_18 baseline) with: ROOT /scratch/user/regress3nov, one Wine prefix per host
(R3_PREFIX, an established one), display :94, marker REGRESS3NOV, and several code trees: each job names its tree (trees/<tree>), whether
it runs through r3_trace.py (a behaviour-neutral trace wrapper) or plain `-m bot.refusal_count`, the flag set (base = the baseline's
`--plan --upgrade-mask --power-lock --button-rules --legal-menu`, head = the demo's, the same without --legal-menu, which HEAD's
refusal_count has on by default and does not accept), and the ablation env switches it may set (ARM_ENV).

  ROOT/queue.jsonl      one job per line: {"item","level","g","tree","wrap","flags","env"}
  ROOT/slots            max games at once (re-read every tick)
  ROOT/<item>/results.jsonl   one row per finished real game (won True/False, or None at the full length = time limit)
  ROOT/<item>/failed.jsonl    a start that played no game: NEVER a result; retried here (6 attempts at most)
  ROOT/<item>/reps/<level>_gNN_<win|loss|timeout>.{rep,rep.wr.json,session.json,r3_trace.json}
  ROOT/status.json      every tick
  ROOT/STOP             no new games; running ones finish; the runner exits when none are left
  ROOT/STOP_NOW         kill the recorded game groups (exact PGIDs, only members carrying our mark) and exit

Every game is its own session/process group; only recorded PGIDs are signalled (never pkill, never by pattern).
"""
import glob
import json
import os
import resource
import shutil
import signal
import subprocess
import sys
import time

E = os.environ.get
ROOT = E("R3_ROOT", "/scratch/user/regress3nov")
PREFIX = E("R3_PREFIX", "/scratch/user/.wine_v10")
DISPLAY = E("R3_DISPLAY", ":94")
EXE = "WarRoomTrainer_e1u.exe"
LEAN = f"{ROOT}/lean"
PY = "/scratch/user/venv/bin/python"
MAP = r"UserData\Maps\!1v1 cxn 3 oils test\!1v1 cxn 3 oils test.map"
FLAGS = {"base": ["--plan", "--upgrade-mask", "--power-lock", "--button-rules", "--legal-menu"],
         "head": ["--plan", "--upgrade-mask", "--power-lock", "--button-rules"],
         # (wave 1 arm HNP) meant as "no plan", but HEAD's refusal_count has --plan ON by default: this is "head" again (a determinism
         # check: 16 of 16 games identical to arm H). The real no-plan arm is r3_trace.py's WARROOM_PLAN_TRACK=none (--no-plan)
         "head_noplan": ["--upgrade-mask", "--power-lock", "--button-rules"],
         "base_noplan": ["--upgrade-mask", "--power-lock", "--button-rules", "--legal-menu"]}
MARK = "REGRESS3NOV"
TICK = 10
RAM_MIN = 0.20
NOFILE = 32768
MAX_PER_PREFIX = 80          # below the 88 games one wineserver's handle table holds
UID = os.getuid()
LOG = f"{ROOT}/runner.log"
STATUS = f"{ROOT}/status.json"
STATE = f"{ROOT}/state.json"
# the only env switches a job may set: the PlanState ablation switches of bot/imitate.py (default unset = HEAD's behaviour); wave 8 adds
# HEAD 96157c6's own A/B switches (WARROOM_PLAN_SYNC; WARROOM_PLANS, which replaces the plans.npz set above)
ARM_ENV = ("WARROOM_PLAN_TRACK", "WARROOM_PLAN_REOPEN", "WARROOM_PLAN_UPSYNC", "WARROOM_PLAY_WON", "WARROOM_COUNTS_SCALE", "WARROOM_STYLE_GAMES",
           "WARROOM_PLAN_SYNC", "WARROOM_PLANS")
NICE = "19"


def log(msg):
    with open(LOG, "a") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")


def atomic_json(path, obj):
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f)
    os.replace(path + ".tmp", path)


def scan():
    out = {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            if os.stat(f"/proc/{d}").st_uid != UID:
                continue
            with open(f"/proc/{d}/stat") as f:
                s = f.read()
            fl = s[s.rfind(")") + 2:].split()
            out[int(d)] = (int(fl[2]), fl[0])
        except (OSError, IndexError, ValueError):
            continue
    return out


def has_mark(pid, tag):
    try:
        with open(f"/proc/{pid}/environ", "rb") as f:
            env = f.read().split(b"\0")
    except OSError:
        return False
    return f"{MARK}={tag}".encode() in env


def members(procs, pgid):
    return [p for p, v in procs.items() if v[0] == pgid and v[1] != "Z"]


def sig_group(procs, pgid, tag, sig):
    for p in members(procs, pgid):
        if has_mark(p, tag):
            try:
                os.kill(p, sig)
            except ProcessLookupError:
                pass


def kill_group(pgid, tag):
    """CONT, TERM, then KILL for the members of one game group that carry its mark. Returns the number that survived TERM."""
    procs = scan()
    sig_group(procs, pgid, tag, signal.SIGCONT)
    sig_group(procs, pgid, tag, signal.SIGTERM)
    for _ in range(10):
        time.sleep(0.5)
        procs = scan()
        if not [p for p in members(procs, pgid) if has_mark(p, tag)]:
            return 0
    left = [p for p in members(procs, pgid) if has_mark(p, tag)]
    sig_group(procs, pgid, tag, signal.SIGKILL)
    time.sleep(1)
    return len(left)


def mem_avail_frac():
    m = {}
    with open("/proc/meminfo") as f:
        for ln in f:
            k, v = ln.split(":")
            m[k] = int(v.split()[0])
            if "MemAvailable" in m and "MemTotal" in m:
                break
    return m["MemAvailable"] / m["MemTotal"]


_ws = {}


def wine_guard():
    """Open-files limit of the wineserver of OUR prefix (exact PID) raised to NOFILE: at its 2048 default it refuses new clients."""
    pid = _ws.get("pid")
    if pid is not None and not os.path.exists(f"/proc/{pid}"):
        pid = None
    if pid is None:
        for d in os.listdir("/proc"):
            if not d.isdigit():
                continue
            try:
                if os.stat(f"/proc/{d}").st_uid != UID or not open(f"/proc/{d}/comm").read().startswith("wineserver"):
                    continue
                if f"WINEPREFIX={PREFIX}".encode() in open(f"/proc/{d}/environ", "rb").read().split(b"\0"):
                    pid = int(d)
                    break
            except OSError:
                continue
        _ws["pid"] = pid
    if pid is None:
        return
    try:
        soft = hard = 0
        for ln in open(f"/proc/{pid}/limits"):
            if ln.startswith("Max open files"):
                soft, hard = (int(x) for x in ln.split()[3:5])
        if soft < NOFILE <= hard:
            subprocess.run(["prlimit", "--pid", str(pid), f"--nofile={NOFILE}:{hard}"], capture_output=True)
            log(f"wineserver pid {pid}: open-files limit {soft} -> {NOFILE}")
    except OSError:
        pass


def game_env(tag, tree, arm=None):
    e = dict(os.environ)
    for k in list(e):
        if k.startswith("WARROOM_"):
            e.pop(k)                    # nothing inherited: a game gets exactly the flags below and its arm's
    td = f"{ROOT}/trees/{tree}"
    e.update(HOME="/scratch/user", WINEPREFIX=PREFIX, DISPLAY=DISPLAY, WINEDLLOVERRIDES="ucrtbase=n,b", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
             WINEDEBUG="-all", WARROOM_TRAINER=LEAN, WARROOM_PLANS=f"{ROOT}/models/plans.npz", PYTHONPATH=td, WARROOM_TRAINER_EXE=EXE,
             WARROOM_LEGAL="1", PYTHONUNBUFFERED="1", **{MARK: tag})   # pass_18's own play env (p18base/p18demo): WARROOM_LEGAL only
    for k, v in (arm or {}).items():
        if k not in ARM_ENV:
            raise ValueError(f"job env {k} not allowed")
        e[k] = str(v)
    return e


def launch(job, attempt):
    item, g, level, tree = job["item"], job["g"], job["level"], job["tree"]
    gdir = f"{ROOT}/{item}"
    tag = f"{item}_g{g:02d}_a{attempt}"
    work, out = f"{gdir}/work/g{g:02d}_a{attempt}", f"{gdir}/games/g{g:02d}_a{attempt}.jsonl"
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work, exist_ok=True)
    os.makedirs(f"{gdir}/games", exist_ok=True)
    td = f"{ROOT}/trees/{tree}"
    script = ["r3_trace.py"] if job.get("wrap") else ["-m", "bot.refusal_count"]
    cmd = ["nice", "-n", NICE, PY, *script, "--model", f"{ROOT}/models/pass_18.pt", "--games", "100", "--only", str(g),
           "--levels", level, "--opponent", "FactionAmerica", "--map", MAP, "--map-name", "!1v1 cxn 3 oils",
           "--minutes", "40", "--temperature", "0.8", "--seed-offset", "500", "--parallel", "1", *FLAGS[job["flags"]],
           "--out", out, "--work", work]
    logf = open(f"{gdir}/games/g{g:02d}_a{attempt}.log", "w")
    logf.write(json.dumps({"job": job, "cmd": cmd}) + "\n")
    logf.flush()
    p = subprocess.Popen(cmd, cwd=td, env=game_env(tag, tree, job.get("env")), stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT,
                         start_new_session=True, preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_NOFILE, (NOFILE, NOFILE)))
    logf.close()
    return {"pid": p.pid, "pgid": p.pid, "tag": tag, "item": item, "g": g, "level": level, "attempt": attempt, "out": out, "work": work, "t0": time.time(),
            "timeout_s": 40 * 60}, p


def last_row(path):
    try:
        rows = [json.loads(x) for x in open(path) if x.strip()]
        return rows[-1] if rows else None
    except (OSError, ValueError):
        return None


def failed_row(r, timeout_s):
    """No game was played, or it ended before the game was over: not a result. A real result is a win/loss, or a time-out (won None at the full length)."""
    if r is None:
        return True
    if r.get("won") is not None:
        return False
    ln = r.get("length_s")
    return ln is None or ln < timeout_s - 100


def copy_reps(r, row):
    reps = sorted(glob.glob(f"{r['work']}/*.rep"), key=os.path.getmtime)
    if not reps:
        return None
    src = reps[-1]
    res = "win" if row.get("won") is True else "loss" if row.get("won") is False else "timeout"
    stem = f"{r['level']}_g{r['g']:02d}_{res}"
    gdir = f"{ROOT}/{r['item']}"
    os.makedirs(f"{gdir}/reps", exist_ok=True)
    for a, b in [(f"{r['work']}/r3_trace.json", f"{gdir}/reps/{stem}.r3_trace.json"), (src, f"{gdir}/reps/{stem}.rep"),
                 (src + ".wr.json", f"{gdir}/reps/{stem}.rep.wr.json"), (src[:-4] + ".session.json", f"{gdir}/reps/{stem}.session.json")]:
        if os.path.exists(a):
            shutil.copyfile(a, b + ".tmp")
            os.replace(b + ".tmp", b)
    return stem


def read_queue():
    jobs = []
    try:
        for ln in open(f"{ROOT}/queue.jsonl"):
            if ln.strip():
                try:
                    jobs.append(json.loads(ln))
                except ValueError:
                    pass
    except OSError:
        pass
    return jobs


def tried_attempts(item, g):
    n = 0
    for p in glob.glob(f"{ROOT}/{item}/games/g{g:02d}_a*.log"):
        n = max(n, int(os.path.basename(p).split("_a")[1].split(".")[0]))
    return n


def done_set():
    d = set()
    for p in glob.glob(f"{ROOT}/*/results.jsonl"):
        item = os.path.basename(os.path.dirname(p))
        for ln in open(p):
            if ln.strip():
                d.add((item, json.loads(ln)["game"]))
    return d


def main():
    os.makedirs(ROOT, exist_ok=True)
    pidf = f"{ROOT}/runner.pid"
    if os.path.exists(pidf):
        try:
            old = int(open(pidf).read())
            if os.path.exists(f"/proc/{old}") and has_mark(old, "runner"):
                sys.exit(f"runner already running: {old}")
        except ValueError:
            pass
    open(pidf, "w").write(str(os.getpid()))
    stopping = [False]
    signal.signal(signal.SIGTERM, lambda *a: stopping.__setitem__(0, True))
    signal.signal(signal.SIGINT, lambda *a: stopping.__setitem__(0, True))
    games, popen = {}, {}
    try:
        for r in json.load(open(STATE)):
            if os.path.exists(f"/proc/{r['pid']}") and has_mark(r["pid"], r["tag"]):
                games[r["tag"]] = r
                log(f"adopted running game {r['tag']} pid {r['pid']}")
    except (OSError, ValueError):
        pass
    log(f"runner start pid {os.getpid()} prefix {PREFIX} display {DISPLAY} exe {EXE}")
    retry_at = {}
    while True:
        t_tick = time.time()
        now = time.time()
        for p in popen.values():
            p.poll()
        procs = scan()
        stop_file = os.path.exists(f"{ROOT}/STOP") or stopping[0]
        stop_now = os.path.exists(f"{ROOT}/STOP_NOW")
        for tag, r in list(games.items()):
            lead = procs.get(r["pid"])
            if lead and lead[1] != "Z" and lead[0] == r["pgid"]:
                continue
            left = kill_group(r["pgid"], tag)
            if left:
                log(f"{tag}: {left} processes of the group survived TERM, killed")
            row = last_row(r["out"])
            games.pop(tag)
            popen.pop(tag, None)
            if stop_now:
                continue
            gdir = f"{ROOT}/{r['item']}"
            if failed_row(row, r["timeout_s"]):
                row = dict(row or {"won": None, "length_s": None})
                row.update(game=r["g"], attempt=r["attempt"], wall_s=round(now - r["t0"]), failed=True)
                with open(f"{gdir}/failed.jsonl", "a") as f:
                    f.write(json.dumps(row) + "\n")
                retry_at[(r["item"], r["g"])] = now + 60 * r["attempt"]
                log(f"{tag}: FAILED START after {now - r['t0']:.0f} s (exit {row.get('exit_code')}); not a result")
                continue
            row = dict(row)
            row.update(seed=2500 + r["g"], game=r["g"], item=r["item"], level_name=r["level"], attempt=r["attempt"], wall_s=round(now - r["t0"]),
                       host=os.uname().nodename.split(".")[0])
            try:
                row["rep"] = copy_reps(r, row)
            except OSError as e:
                row["rep"] = None
                log(f"{tag}: rep copy failed: {e!r}")
            with open(f"{gdir}/results.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
            log(f"{tag}: result won={row.get('won')} length_s={row.get('length_s')} wall {row['wall_s']} s rep {row['rep']}")
        if stop_now:
            for tag, r in list(games.items()):
                kill_group(r["pgid"], tag)
                games.pop(tag)
            log("STOP_NOW: all groups killed")
            break
        try:
            slots = min(MAX_PER_PREFIX, int(open(f"{ROOT}/slots").read().strip()))
        except (OSError, ValueError):
            slots = 0
        wine_guard()
        queue = read_queue()
        done = done_set()
        running_keys = {(r["item"], r["g"]) for r in games.values()}
        pend = [j for j in queue if (j["item"], j["g"]) not in done and (j["item"], j["g"]) not in running_keys
                and retry_at.get((j["item"], j["g"]), 0) <= now and tried_attempts(j["item"], j["g"]) < 6]
        seen, uniq = set(), []
        for j in pend:
            k = (j["item"], j["g"])
            if k not in seen:
                seen.add(k)
                uniq.append(j)
        pend = uniq
        reason = ""
        n_new = 0
        if stop_file:
            reason = "STOP"
        elif mem_avail_frac() <= RAM_MIN:
            reason = "low RAM"
        else:
            for j in pend:
                if len(games) >= slots or n_new >= 6:
                    break
                rec, po = launch(j, tried_attempts(j["item"], j["g"]) + 1)
                games[rec["tag"]] = rec
                popen[rec["tag"]] = po
                n_new += 1
                log(f"launch {rec['tag']} pid {rec['pid']}")
        atomic_json(STATUS, dict(t=now, pid=os.getpid(), slots=slots, n_run=len(games), pending=len(pend) - n_new, reason=reason,
                                 running=[[r["item"], r["g"], round(now - r["t0"])] for r in games.values()], done=len(done)))
        atomic_json(STATE, list(games.values()))
        if stop_file and not games:
            break
        time.sleep(max(1.0, TICK - (time.time() - t_tick)))
    log("runner stopped")
    try:
        os.remove(pidf)
    except OSError:
        pass


if __name__ == "__main__":
    main()      # started with REGRESS3NOV=runner in its environment (start_r3.sh)
