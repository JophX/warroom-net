"""Always-on utilisation monitor (PC daemon, one instance).  Every 60 s: one sample -> C:\\WarRoomBot\\util\\util.jsonl, alarms -> C:\\WarRoomBot\\alerts.log,
backlog items started on idle resources (tools/backlog.py).  See docs/UTILISATION.md.

    python tools/util_monitor.py run [--minutes N]      (foreground; single instance via util/monitor.lock; stop: create util/STOP)
    python tools/util_monitor.py once                   (one sample, printed, nothing written)
"""
from __future__ import annotations

import argparse
import base64
import collections
import glob
import json
import os
import re
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import backlog as BL  # noqa: E402
import util_heartbeat as HB  # noqa: E402

WRB = BL.WRB
UTIL_DIR = BL.UTIL_DIR
SAMPLES = os.path.join(UTIL_DIR, "util.jsonl")
EVENTS = os.path.join(UTIL_DIR, "events.jsonl")
ALERTS = os.path.join(WRB, "alerts.log")
GPU_LOCK = os.path.join(WRB, "gpu_train.lock")
HOSTS = ("hostc", "hostd", "hosta", "hostb")
SSH_USER = "user"
TICK_S = 60
CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0

GPU_LOW = 70.0
HOST_LOW = 0.70
MAX_REQUEUE = 2
RULES = {          # name: seconds the condition must hold before RAISE (0 = at once)
    "ORPHAN-SCAN": 0, "DISPATCH-DOWN": 180, "JOB-STUCK": 300, "HOSTS-IDLE-WITH-JOBS": 300, "GPU-RESUME-WAIT": 0, "GPU-RESUME-TIMEOUT": 0, "TRAIN-GAVE-UP": 0, "GPU-UNDERUSED": 300, "GPU-IDLE-WITH-BACKLOG": 600, "HOSTS-UNDERUSED": 600, "NO-PROGRESS": 0, "STALE-WATCHERS": 0}
NO_PROGRESS_S = 2700
RESUME_WAIT_TIMEOUT_S = 1800 + 120      # train_local --resume-wait-min default 30 min + one hold period; past this the launcher should have given up
STALE_H = 2.0
CLEAR_AFTER = 2          # consecutive false samples before CLEAR
GAP_RESET_S = 180        # a longer hole in the samples restarts every sustain timer


def dur(s):
    s = int(s)
    return f"{s // 60}m {s % 60:02d}s"


# ------------------------------------------------------------------------------------------------------------------------ alarm engine (pure)
def host_totals(s):
    ours = sum(h.get("ours", 0) for h in (s.get("hosts") or {}).values() if h.get("ok"))
    usable = sum(h.get("usable", 0) for h in (s.get("hosts") or {}).values() if h.get("ok"))
    return ours, usable


def hosts_under(s):
    ours, usable = host_totals(s)
    return usable > 0 and ours < HOST_LOW * usable


INFO_ALARMS = {"GPU-RESUME-WAIT"}      # informational: logged as NOTE lines, not RAISE


def resume_wait_from_summary(sm, now):
    """train_local auto-resume: after a guard stop the launcher keeps the lock and waits for commit room, so the GPU idles on purpose.
    {'reason', 'wait_s'} while stops > resumes and it has not given up, else None."""
    try:
        stops, resumes = sm.get("stops") or [], sm.get("resumes") or []
        if len(stops) <= len(resumes) or "gave up" in (sm.get("stop_reason") or ""):
            return None
        t0 = time.mktime(time.strptime(sm["started"], "%Y-%m-%d %H:%M:%S"))
        return {"reason": str(stops[-1].get("reason", ""))[:120], "wait_s": max(0, round(now - (t0 + stops[-1].get("t", 0))))}
    except Exception:
        return None


def stuck_jobs(jobs):
    """Ids of running daemon jobs with nothing pending or running (and done below the cap when the row carries one)."""
    out = []
    for j in jobs:
        cap = j.get("cap", j.get("total"))
        if j.get("state") == "running" and not j.get("pending") and not j.get("running") and (cap is None or j.get("done", 0) < cap):
            out.append(j.get("job", "?"))
    return out


# ------------------------------------------------------------------------------------------------ orphaned disk scans (find / , du on a whole drive)
SCAN_NAMES = ("find", "du", "grep", "rg", "ls", "tail", "sed", "awk", "gawk")         # with or without .exe
AGE_NAMES = ("find", "du", "grep", "rg", "ls")          # alarm on age alone; tail/sed/awk watch things legitimately, they alarm only when orphaned
PIPE_NAMES = ("tail", "grep", "sed", "awk", "gawk")     # watcher pipelines: killed 2 min after their parent died
ORPHAN_MIN_AGE_S = 600          # a dead parent alone proves nothing: bash process substitution (exec 3< <(tail -F f)) leaves a LIVE tail with a dead parent pid,
                                # and a pipeline's short-lived members are re-parented as soon as the shell exits.  Alarm / kill only from this age.
FOLLOW_MIN_AGE_S = 1800         # tail -F / -f: nobody-is-reading cannot be tested on Windows (no pipe-handle owner query), so a following tail gets 30 min
SCAN_MAX_AGE_S = 600
_WRITING = re.compile(r"(^|\s)-(delete|exec|execdir|ok|okdir|fprint\w*|fls)\b")


def is_readonly_scan(name, cmd):
    """find (without -delete/-exec/-ok/-fprint), du, or ls -R: the only things auto-kill may ever touch."""
    n = name.lower().removesuffix(".exe")
    if n in PIPE_NAMES:                           # tail never writes; grep -r reads; sed -i, awk redirects / system() / -i inplace write
        return not re.search(r"(^|\s)(-\w*i\b|--in-place|-i\s*inplace)|>|system\s*\(|\bgetline\b.*\|", cmd) if n in ("sed", "awk", "gawk") else True
    if n == "find":
        return not _WRITING.search(cmd)
    if n == "du":
        return True
    if n == "ls":
        return bool(re.search(r"(^|\s)-\w*R", cmd)) or "--recursive" in cmd
    return False


def is_follow(name, cmd):
    return name.lower().removesuffix(".exe") == "tail" and bool(re.search(r"(^|\s)(-\w*[Ff]\b|--follow)", cmd))


def min_age(name, cmd):
    return FOLLOW_MIN_AGE_S if is_follow(name, cmd) else ORPHAN_MIN_AGE_S


def orphan_scans(procs, now):
    """procs: [{pid, name, cmd, create_time, parent_alive}] -> scans older than SCAN_MAX_AGE_S or whose parent is dead, with
    killable = parent dead AND read-only scan.  Pure."""
    out = []
    for p in procs:
        n = p["name"].lower().removesuffix(".exe")
        if n not in SCAN_NAMES:
            continue
        age, dead = now - p["create_time"], not p["parent_alive"]
        ripe = dead and age >= min_age(p["name"], p["cmd"])
        if (age > SCAN_MAX_AGE_S and n in AGE_NAMES) or ripe:
            ro = is_readonly_scan(p["name"], p["cmd"])
            out.append({"pid": p["pid"], "name": p["name"], "cmd": p["cmd"], "age_s": round(age), "parent_dead": dead, "create_time": p["create_time"],
                        "killable": ripe and ro})
    return out


def scan_procs():
    try:
        import psutil
    except ImportError:
        return []
    out = []
    for p in psutil.process_iter(["pid", "ppid", "name", "cmdline", "create_time"]):
        try:
            i = p.info
            if (i["name"] or "").lower().removesuffix(".exe") not in SCAN_NAMES:
                continue
            alive = False
            try:
                par = psutil.Process(i["ppid"])
                alive = par.is_running() and par.create_time() <= i["create_time"] + 1      # a recycled pid is not the parent
            except psutil.Error:
                pass
            out.append({"pid": i["pid"], "name": i["name"], "cmd": " ".join(i["cmdline"] or []), "create_time": i["create_time"], "parent_alive": alive})
        except psutil.Error:
            continue
    return out


def kill_exact(pid, create_time):
    """Kill exactly this process if it is still the one seen (same create time); nothing else."""
    import psutil
    try:
        p = psutil.Process(pid)
        if abs(p.create_time() - create_time) > 1:
            return False
        p.kill()
        return True
    except psutil.Error:
        return False


def conditions(s):
    """{alarm: bool} for one sample.  Keys of s: train gpu bl_gpu bl_host queue jobs_running result_age_s stale_n."""
    gpu = s.get("gpu")
    rw = s.get("resume_wait")
    return {
        "GPU-RESUME-WAIT": bool(rw) and rw["wait_s"] <= RESUME_WAIT_TIMEOUT_S,
        "GPU-RESUME-TIMEOUT": bool(rw) and rw["wait_s"] > RESUME_WAIT_TIMEOUT_S,
        "TRAIN-GAVE-UP": bool(s.get("gave_up")),
        "JOB-STUCK": bool(s.get("stuck_jobs")),
        "DISPATCH-DOWN": bool(s.get("dispatch_down")),
        "ORPHAN-SCAN": bool(s.get("orphan_scans")),
        "HOSTS-IDLE-WITH-JOBS": (s.get("dj_running") or 0) > 0 and host_totals(s)[0] == 0 and any(h.get("ok") for h in (s.get("hosts") or {}).values()),
        "GPU-UNDERUSED": bool(s.get("train")) and not rw and gpu is not None and gpu < GPU_LOW,
        "GPU-IDLE-WITH-BACKLOG": not s.get("train") and (s.get("bl_gpu") or 0) > 0,
        "HOSTS-UNDERUSED": hosts_under(s) and ((s.get("queue") or 0) > 0 or (s.get("bl_host") or 0) > 0),
        "NO-PROGRESS": ((bool(s.get("train")) and not rw) or (s.get("jobs_running") or 0) > (1 if s.get("train") and rw else 0)) and (s.get("result_age_s") or 0) > NO_PROGRESS_S,
        "STALE-WATCHERS": (s.get("stale_n") or 0) > 0,
    }


def describe(name, s, vals):
    rw = s.get("resume_wait") or {}
    if name == "GPU-RESUME-WAIT":
        return f"INFO training waits for commit room after a guard stop (GPU idle on purpose): {rw.get('reason')} | waiting {dur(rw.get('wait_s', 0))}"
    if name == "GPU-RESUME-TIMEOUT":
        return f"training resume wait {dur(rw.get('wait_s', 0))} exceeded {dur(RESUME_WAIT_TIMEOUT_S)} and the lock is still held: {rw.get('reason')}"
    if name == "ORPHAN-SCAN":
        return "ORPHAN SCAN " + "; ".join(
            f"pid {o['pid']} {o['name']} {dur(o['age_s'])}{' parent dead' if o['parent_dead'] else ''}{' KILLED' if o.get('killed') else ''}: {o['cmd'][:120]}"
            for o in s["orphan_scans"][:4])
    if name == "DISPATCH-DOWN":
        return "DISPATCH DOWN the dispatcher daemon does not answer (it was up within 24 h or host backlog items wait): restart python tools/dispatch_submit.py start"
    if name == "JOB-STUCK":
        return f"JOB STUCK dispatcher job(s) {','.join(s.get('stuck_jobs') or [])} state running with 0 pending and 0 running tasks (done below cap)"
    if name == "HOSTS-IDLE-WITH-JOBS":
        return f"HOSTS IDLE all hosts at 0 tasks while {s.get('dj_running')} dispatcher job(s) are running (queue {s.get('queue')})"
    if name == "TRAIN-GAVE-UP":
        return f"training run gave up: {s.get('gave_up')}"
    if name == "GPU-UNDERUSED":
        m = sum(vals) / len(vals) if vals else s.get("gpu")
        d = f" | launcher: {s['diag']}" if s.get("diag") else ""
        return f"GPU UNDERUSED mean {m:.0f}% (under {GPU_LOW:.0f}%) while a training job runs{d}"
    if name == "GPU-IDLE-WITH-BACKLOG":
        return f"GPU IDLE with {s.get('bl_gpu')} startable GPU backlog item(s) waiting"
    if name == "HOSTS-UNDERUSED":
        o, u = host_totals(s)
        return f"HOSTS UNDERUSED our slots {o:g} of usable {u:g} ({100 * o / max(u, 1e-9):.0f}%, under {HOST_LOW:.0%}), queue {s.get('queue')}, host backlog {s.get('bl_host')}"
    if name == "NO-PROGRESS":
        return f"NO PROGRESS no new result file for {dur(s.get('result_age_s') or 0)} while jobs claim to run"
    return f"STALE WATCHERS {s.get('stale_n')} watcher(s) older than {STALE_H:g} h (oldest {s.get('stale_max_h')} h), see tools/stale_watchers.ps1"


class AlarmEngine:
    """Feed one sample per minute to step(); returns [('RAISE'|'CLEAR', name, text)].  Once per episode: RAISE after the condition held for RULES[name]
    seconds, no repeat while it holds, CLEAR after CLEAR_AFTER false samples."""

    def __init__(self):
        self.since, self.active, self.false_n, self.vals, self.last_t = {}, {}, {}, {}, None

    def step(self, s):
        t, ev = s["t"], []
        if self.last_t is not None and t - self.last_t > GAP_RESET_S:
            self.since.clear()
        self.last_t = t
        for name, on in conditions(s).items():
            if on:
                self.false_n[name] = 0
                self.since.setdefault(name, t)
                if name == "GPU-UNDERUSED" and s.get("gpu") is not None:
                    self.vals.setdefault(name, []).append(s["gpu"])
                if name not in self.active and t - self.since[name] >= RULES[name]:
                    txt = describe(name, s, self.vals.get(name, [])) + f" for {dur(t - self.since[name])}"
                    self.active[name] = txt
                    ev.append(("NOTE" if name in INFO_ALARMS else "RAISE", name, txt))
            else:
                self.since.pop(name, None)
                self.vals.pop(name, None)
                if name in self.active:
                    self.false_n[name] = self.false_n.get(name, 0) + 1
                    if self.false_n[name] >= CLEAR_AFTER:
                        was = self.active.pop(name)
                        ev.append(("NOTE" if name in INFO_ALARMS else "CLEAR", name, f"(ended: {was})" if name in INFO_ALARMS else f"(was: {was})"))
        return ev


def causes(s):
    """Idle / underuse causes of one minute (for the report).  A list of short strings."""
    out = []
    if s.get("train") and s.get("resume_wait"):
        out.append("gpu: waiting for commit room after a guard stop (auto-resume)")
    elif s.get("train"):
        if s.get("gpu") is not None and s["gpu"] < GPU_LOW:
            out.append("gpu: training but under 70% (loader / CPU / memory)")
    elif (s.get("bl_gpu") or 0) > 0:
        out.append("gpu: idle, startable backlog item waiting (blocked)")
    else:
        out.append("gpu: idle, no GPU work queued")
    if hosts_under(s):
        if (s.get("queue") or 0) > 0:
            out.append("hosts: under 70% with dispatcher queue non-empty")
        elif (s.get("bl_host") or 0) > 0:
            out.append("hosts: under 70%, host backlog item waiting (blocked)")
        else:
            out.append("hosts: under 70%, nothing queued")
    return out


# ------------------------------------------------------------------------------------------------------------------------------- probes
def run(cmd, timeout=20):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL, creationflags=CREATE_NO_WINDOW)
        return r.returncode, r.stdout
    except Exception:
        return -1, ""


def gpu_probe(n=5, gap=0.5):
    """Mean GPU util over n quick nvidia-smi reads (one read is a snapshot of a bursty loop), last VRAM."""
    us, vu, vt = [], None, None
    for k in range(n):
        rc, out = run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"], 10)
        try:
            a, b, c = [float(x) for x in out.strip().splitlines()[0].split(",")]
            us.append(a)
            vu, vt = b, c
        except Exception:
            pass
        if k < n - 1:
            time.sleep(gap)
    return (round(sum(us) / len(us), 1) if us else None), vu, vt


def mem_probe():
    """(commit charge %, pages input/s) from one typeperf call (2 samples, 1 s apart)."""
    rc, out = run(["typeperf", r"\Memory\% Committed Bytes In Use", r"\Memory\Pages Input/sec", "-sc", "2"], 15)
    rows = [l for l in out.splitlines() if l.startswith('"') and re.match(r'^"\d', l)]
    if rows:
        try:
            p = [x.strip('"') for x in rows[-1].split('","')]
            return round(float(p[1]), 1), round(float(p[2]), 1)
        except Exception:
            pass
    return None, None


def pid_alive(pid, ctime=None):
    try:
        import psutil
        p = psutil.Process(pid)
        return p.is_running() and p.status() != psutil.STATUS_ZOMBIE and (ctime is None or abs(p.create_time() - ctime) < 3)
    except Exception:
        return False


def train_state():
    """(running, out dir, last launcher diagnosis) from gpu_train.lock (train_local.py's lock) and the run's summary."""
    try:
        j = json.load(open(GPU_LOCK))
    except Exception:
        return False, "", ""
    if not pid_alive(j.get("pid"), j.get("ctime")):
        return False, "", ""
    out, diag = j.get("out") or "", ""
    try:
        sm = json.load(open(os.path.join(out, "train_local_summary.json")))
        if sm.get("diagnoses"):
            diag = sm["diagnoses"][-1].get("text", "")
    except Exception:
        pass
    return True, out, diag


_last_out = {"out": "", "gave_up": ""}


def train_extra(running, out, now):
    """(resume_wait, gave_up) for the sample.  gave_up = stop_reason of the run that just ended when it gave up (kept for 30 min)."""
    if running:
        _last_out["out"] = out or _last_out["out"]
        try:
            return resume_wait_from_summary(json.load(open(os.path.join(out, "train_local_summary.json"))), now), ""
        except Exception:
            return None, ""
    p = os.path.join(_last_out["out"], "train_local_summary.json") if _last_out["out"] else ""
    try:
        if p and now - os.path.getmtime(p) < 1800:
            sr = json.load(open(p)).get("stop_reason") or ""
            if "gave up" in sr:
                return None, sr[:160]
    except Exception:
        pass
    return None, ""


def find_dispatch_state():
    env = os.environ.get("WARROOM_DISPATCH_STATE")
    if env:
        return env
    best, bt = os.path.join(os.path.dirname(ROOT), "WarRoom_v7_retrain", "logs", "dispatch"), 0
    for p in glob.glob(os.path.join(os.path.dirname(ROOT), "WarRoom*", "logs", "dispatch", "daemon.json")):
        if os.path.getmtime(p) > bt:
            best, bt = os.path.dirname(p), os.path.getmtime(p)
    return best


def daemon_status(state):
    """Read-only 'status' request to the dispatcher daemon (same JSON-lines protocol as bot/dispatch_daemon.call).  None when it is not up."""
    import socket
    try:
        port = json.load(open(os.path.join(state, "daemon.json")))["port"]
        with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
            s.sendall((json.dumps({"op": "status"}) + "\n").encode())
            s.settimeout(15)
            return json.loads(s.makefile().readline())
    except Exception:
        return None


def ssh_probe(host, out):
    try:
        src = open(os.path.join(HERE, "host_capacity.py"), "rb").read()
        b = base64.b64encode(src).decode()
        remote = (f"echo {b} | base64 -d > /tmp/.uc_$$.py; nice -n 19 python3 /tmp/.uc_$$.py --json --dt 2; rm -f /tmp/.uc_$$.py")
        rc, o = run(["ssh", "-x", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", f"{SSH_USER}@{host}.example.org", remote], 40)
        out[host] = json.loads(o.strip().splitlines()[-1]) if rc == 0 and o.strip() else None
    except Exception:
        out[host] = None


RESULT_GLOBS = (        # anything a finished game / decision / checkpoint leaves behind
    r"gate\*\res.jsonl", r"gate\*\*\res.jsonl", r"gate\*\*\*\res.jsonl", "gate_results.log", r"gpu_run_*\*.pt", r"gpu_run_*\log.jsonl",
    r"fastloop\*\*.pt", r"fastloop\*\log.jsonl", r"ladder\*\res.jsonl", r"eval\*\res.jsonl")


def newest_result(dispatch_state, extra=()):
    best = 0.0
    pats = [os.path.join(WRB, g) for g in RESULT_GLOBS] + [os.path.join(dispatch_state, "jobs", "*.log"), os.path.join(dispatch_state, "*.jsonl")] + list(extra)
    for pat in pats:
        for p in glob.glob(pat):
            if os.path.basename(p).startswith("daemon_"):
                continue
            try:
                best = max(best, os.path.getmtime(p))
            except OSError:
                pass
    return best


_stale_cache = {"t": 0, "n": 0, "max_h": 0.0}


def stale_probe(now, every=300):
    if now - _stale_cache["t"] < every:
        return _stale_cache["n"], _stale_cache["max_h"]
    rc, out = run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", os.path.join(HERE, "stale_watchers.ps1"), "-MinHours", str(STALE_H)], 60)
    if rc == 0:
        ages = [float(m.group(1)) for m in re.finditer(r"^\s*\d+\s+\S+\.exe\s+([\d.]+)\s", out, re.M)]
        m = re.search(r"(\d+) stale watcher", out)
        _stale_cache.update(t=now, n=int(m.group(1)) if m else len(ages), max_h=max(ages, default=0.0))
    return _stale_cache["n"], _stale_cache["max_h"]


# ------------------------------------------------------------------------------------------------------------------------------- monitor
def jwrite(path, rec):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def alert(kind, name, text, now=None):
    with open(ALERTS, "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%H:%M:%S', time.localtime(now))} {kind} {name} {text}\n")


class Monitor:
    def __init__(self, dispatch_state=None, hosts=HOSTS, probe_hosts=True):
        self.state = dispatch_state or find_dispatch_state()
        self.hosts, self.probe_hosts = hosts, probe_hosts
        self.engine = AlarmEngine()
        self.t_start = time.time()
        self.procs = {}              # backlog id -> Popen
        self.gpu_idle_n = 0
        self.last_start = 0.0
        self.warned = set()
        self.last_daemon_up = HB.read().get("last_daemon_up", 0.0)

    # --- sampling
    def sample(self, now):
        probes, th = {}, []
        if self.probe_hosts:
            for h in self.hosts:
                t = threading.Thread(target=ssh_probe, args=(h, probes), daemon=True)
                t.start()
                th.append(t)
        gpu, vu, vt = gpu_probe()
        commit, pin = mem_probe()
        train, out, diag = train_state()
        rwait, gave_up = train_extra(train, out, now)
        st = daemon_status(self.state)
        for t in th:
            t.join(timeout=45)
        hosts = {}
        for h in self.hosts:
            p = probes.get(h)
            rec = {"ok": False}
            if p:
                rec.update(ok=True, cores=p.get("nproc"), cores_ours=p.get("ours"), free=p.get("free_for_us"), other=p.get("other_normal"))
                rec.update(ours=p["ours"], usable=round(p["ours"] + p["free_for_us"], 2), src="probe")
            g = ((st or {}).get("hosts") or {}).get(h, {}).get("game")
            if g:                                   # the dispatcher's own measured-throughput slots beat core arithmetic
                rec.update(ok=True, ours=g["running"], usable=g["slots"], src="daemon")
            hosts[h] = rec
        jobs = [j for j in (st or {}).get("jobs", []) if j.get("state") == "running"]
        items = BL.load()
        pc = BL.pending_counts(items)
        newest = newest_result(self.state)
        n, mx = stale_probe(now)
        orphans = orphan_scans(scan_procs(), now)
        for o in orphans:
            if o["killable"] and kill_exact(o["pid"], o["create_time"]):
                o["killed"] = True
                alert("KILL", f"ORPHAN-SCAN-{o['pid']}", f"{o['name']} (parent dead, {dur(o['age_s'])}) killed by exact pid: {o['cmd'][:160]}", now)
                jwrite(EVENTS, {"t": now, "ev": "ORPHAN-KILL", "pid": o["pid"], "cmd": o["cmd"][:300], "age_s": o["age_s"]})
        if st is not None:
            self.last_daemon_up = now
        down = st is None and ((now - self.last_daemon_up) < 86400 or pc["host"] > 0)
        return {"t": round(now, 1), "ts": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)), "gpu": gpu, "vram_mb": vu, "vram_total_mb": vt,
                "commit_pct": commit, "pages_in_s": pin, "train": train, "train_out": out, "diag": diag, "resume_wait": rwait, "gave_up": gave_up, "daemon": st is not None, "hosts": hosts,
                "queue": sum(j.get("pending", 0) for j in jobs), "jobs_running": len(jobs) + (1 if train else 0), "dj_running": len(jobs), "dispatch_down": down, "orphan_scans": [{k: v for k, v in o.items() if k != "create_time"} for o in orphans], "stuck_jobs": stuck_jobs(jobs),
                "newest_result_t": round(newest, 1), "result_age_s": round(now - (newest or self.t_start)), "stale_n": n, "stale_max_h": mx,
                "bl_gpu": pc["gpu"], "bl_host": pc["host"], "bl_analysis": pc["analysis"]}

    # --- backlog
    def reap(self, now):
        for it in BL.load():
            if it.get("status") != "running":
                continue
            ev = None
            p = self.procs.get(it["id"])
            if it["type"] == "host_eval":
                st = daemon_status(self.state)
                row = next((j for j in (st or {}).get("jobs", []) if j["job"] == (it.get("job") or it.get("ref"))), None)
                if st is None:
                    continue
                if row is None and (it.get("requeued") or 0) < MAX_REQUEUE:
                    # the daemon restarted and lost the job (its table is in memory): put the item back, never count it as a failed experiment
                    BL.set_fields(it["id"], status="pending", ref="", requeued=(it.get("requeued") or 0) + 1, note="requeued: daemon lost the job")
                    jwrite(EVENTS, {"t": now, "ev": "BACKLOG-REQUEUE", "id": it["id"], "type": it["type"]})
                    continue
                if row is None or row["state"] != "running":
                    ev = ("done" if row and row["state"] == "done" else "failed")
            else:
                if p is not None:
                    rc = p.poll()
                    if rc is None:
                        lim = (it["spec"].get("max_minutes") or 30) * 60 + (300 if it["type"] == "gpu_local_short" else 0)
                        if now - (it.get("started") or now) > lim:
                            kill_tree(p.pid)
                        continue
                    ev = "done" if rc == 0 else "failed"
                    self.procs.pop(it["id"], None)
                elif not pid_alive(it.get("pid"), it.get("pid_ctime")):
                    ev = "failed"
            if ev:
                BL.set_fields(it["id"], status=ev, ended=now)
                jwrite(EVENTS, {"t": now, "ev": "BACKLOG-END", "id": it["id"], "type": it["type"], "status": ev, "iteration": it.get("iteration")})

    IDLE_REFILL_S = 600

    def refill_guard(self, s, now):
        """Every host idle with nothing queued for IDLE_REFILL_S and no startable host item: add the next pre-approved re-benchmark (BL.refill_item) so the
        hosts never sit idle (6 Nov: 03:09 on, no pending item).  Returns the new id or None."""
        idle = bool(s["daemon"]) and not s.get("stuck_jobs") and s["queue"] == 0 and hosts_under(s)
        if not idle:
            self.idle_since = None
            return None
        self.idle_since = self.idle_since if getattr(self, "idle_since", None) is not None else now
        if now - self.idle_since < self.IDLE_REFILL_S:
            return None
        items = BL.load()
        if any(i.get("type") == "host_eval" and (i.get("status") == "running" or BL.startable(i)) for i in items):
            return None
        r = BL.refill_item(items)
        if not r:
            return None
        spec, who, it_id, note = r
        new = BL.add("host_eval", spec, who, it_id, priority=0, note=note)
        jwrite(EVENTS, {"t": now, "ev": "BACKLOG-REFILL", "id": new, "note": note})
        self.idle_since = now
        return new

    def autostart(self, s, now):
        """Start at most one backlog item per tick on an idle resource.  Returns the id started or None."""
        self.refill_guard(s, now)
        if now - self.last_start < 180:
            return None
        items = BL.load()
        running = {BL.resource_of(i) for i in items if i.get("status") == "running"}
        self.gpu_idle_n = self.gpu_idle_n + 1 if (not s["train"] and (s["gpu"] or 0) < 30) else 0
        want = []
        if self.gpu_idle_n >= 2 and "gpu" not in running:
            want.append("gpu")
        healthy = s["daemon"] and not s.get("stuck_jobs")            # a wedged engine (jobs 'running' with no tasks) takes no new work
        if healthy and s["queue"] == 0 and hosts_under(s) and "host" not in running:
            want.append("host")
        if "analysis" not in running and (s["commit_pct"] or 0) < 75:
            want.append("analysis")
        for res in want:
            it = BL.pick(items, res)
            if it and not BL.forbidden_reason(it):
                try:
                    ref = self.start(it, now)
                except Exception as e:
                    ref = None
                    key = (it["id"], str(e)[:40])
                    if key not in self.warned:
                        self.warned.add(key)
                        jwrite(EVENTS, {"t": now, "ev": "BACKLOG-BLOCKED", "id": it["id"], "why": str(e)[:200]})
                if ref is not None:
                    self.last_start = now
                    return it["id"]
        return None

    def start(self, it, now):
        os.makedirs(os.path.join(UTIL_DIR, "runs"), exist_ok=True)
        sp, log = it["spec"], os.path.join(UTIL_DIR, "runs", it["id"] + ".log")
        fields = {"status": "running", "started": now}
        if it["type"] == "host_eval":
            live = find_live_job(daemon_status(self.state), sp)
            if live:                      # the daemon already runs this spec (by hand or before a monitor restart): adopt it, never submit a duplicate name
                BL.set_fields(it["id"], status="running", started=now, job=live, ref=live)
                jwrite(EVENTS, {"t": now, "ev": "BACKLOG-START", "id": it["id"], "type": it["type"], "iteration": it.get("iteration"),
                                "approved_by": it.get("approved_by"), "ref": live, "adopted": True})
                return live
            specf = os.path.join(UTIL_DIR, "runs", it["id"] + ".spec.json")
            json.dump({"argv": sp["argv"], "prio": sp.get("prio", 0), "weight": sp.get("weight", 1), "name": sp.get("name") or it["id"]}, open(specf, "w"))
            rc, out = run([sys.executable, os.path.join(HERE, "dispatch_submit.py"), "--state", self.state, "submit", "--spec", specf], 60)
            if rc != 0 or not out.strip():
                raise RuntimeError(f"dispatch_submit failed rc={rc}: {out.strip()[:100]}")
            fields["ref"] = fields["job"] = out.strip().splitlines()[-1]
        else:
            if it["type"] == "gpu_local_short":
                py = os.path.join(WRB, "venv", "Scripts", "python.exe")
                cmd = [py if os.path.isfile(py) else sys.executable, os.path.join(HERE, "train_local.py"), "--data", sp["data"], "--out", sp["out"],
                       "--max-minutes", str(sp["max_minutes"])]
                if sp.get("init"):
                    cmd += ["--init", sp["init"]]
                if sp.get("recipe"):
                    cmd += ["--recipe", sp["recipe"]]
                cmd += [str(x) for x in sp.get("extra", [])]
            else:
                cmd = [str(x) for x in sp["cmd"]]
            lf = open(log, "ab")
            kw = {"creationflags": 0x00000200 | 0x00004000 | CREATE_NO_WINDOW} if os.name == "nt" else {"start_new_session": True}      # new group, below-normal priority
            p = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=lf, stderr=lf, **kw)
            self.procs[it["id"]] = p
            fields.update(pid=p.pid, pid_ctime=_ctime(p.pid), ref=f"pid {p.pid}", log=log)
        BL.set_fields(it["id"], **fields)
        jwrite(EVENTS, {"t": now, "ev": "BACKLOG-START", "id": it["id"], "type": it["type"], "iteration": it.get("iteration"), "approved_by": it.get("approved_by"),
                        "ref": fields.get("ref")})
        return fields.get("ref", "")

    # --- one tick
    def tick(self, now=None):
        now = now or time.time()
        self.reap(now)
        s = self.sample(now)
        jwrite(SAMPLES, s)
        HB.write({"t": now, "pid": os.getpid(), "daemon_up": s["daemon"], "last_daemon_up": self.last_daemon_up})
        for kind, name, text in self.engine.step(s):
            alert(kind, name, text, now)
            jwrite(EVENTS, {"t": now, "ev": kind, "name": name, "text": text})
        started = self.autostart(s, now)
        if started:
            s["started"] = started
        return s


def _ctime(pid):
    try:
        import psutil
        return psutil.Process(pid).create_time()
    except Exception:
        return None


def find_live_job(st, spec):
    """Name of a running daemon job that is this spec (job == name/tag, or a suffixed variant such as tag_b), else ''."""
    argv = spec.get("argv") or []
    tag = argv[argv.index("--tag") + 1] if "--tag" in argv and argv.index("--tag") + 1 < len(argv) else ""
    for k in (spec.get("name"), tag):
        if not k:
            continue
        for j in (st or {}).get("jobs", []):
            if j.get("state") == "running" and (j["job"] == k or j["job"].startswith(k + "_")):
                return j["job"]
    return ""


def kill_tree(pid):
    try:
        import psutil
        p = psutil.Process(pid)
        kids = p.children(recursive=True)
        for c in kids + [p]:
            try:
                c.kill()
            except psutil.Error:
                pass
    except Exception:
        pass


class SingleInstance:
    """OS-level exclusive lock on util/monitor.lock, held for the process lifetime and dropped by the OS on any death (no stale lock)."""

    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.f = open(path, "a+")

    def acquire(self):
        try:
            if os.name == "nt":
                import msvcrt
                self.f.seek(0)
                msvcrt.locking(self.f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return False
        self.f.seek(0)
        self.f.truncate()
        self.f.write(str(os.getpid()))
        self.f.flush()
        return True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "once", "check"])
    ap.add_argument("--minutes", type=float, default=0, help="stop after N minutes (0 = until util/STOP)")
    ap.add_argument("--no-hosts", action="store_true", help="skip ssh probes")
    a = ap.parse_args(argv)
    if a.cmd == "check":
        print(HB.check() or "no change")
        return 0
    m = Monitor(probe_hosts=not a.no_hosts)
    if a.cmd == "once":
        print(json.dumps(m.sample(time.time()), indent=1))
        return 0
    lock = SingleInstance(os.path.join(UTIL_DIR, "monitor.lock"))
    if not lock.acquire():
        print("util_monitor already running (util/monitor.lock held)")
        return 3
    stop = os.path.join(UTIL_DIR, "STOP")
    if os.path.exists(stop):
        os.remove(stop)
    end = time.time() + a.minutes * 60 if a.minutes else None
    nxt = time.time()
    print(f"util_monitor up pid {os.getpid()}, dispatch state {m.state}", flush=True)
    while True:
        try:
            m.tick()
        except Exception as e:
            jwrite(EVENTS, {"t": time.time(), "ev": "ERROR", "text": repr(e)[:300]})
        nxt += TICK_S
        while time.time() < nxt:
            if os.path.exists(stop) or (end and time.time() >= end):
                return 0
            time.sleep(min(2.0, max(0.0, nxt - time.time())))
        if os.path.exists(stop) or (end and time.time() >= end):
            return 0


if __name__ == "__main__":
    sys.exit(main())
