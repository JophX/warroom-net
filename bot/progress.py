"""The status line: C:\\WarRoomBot\\progress.txt, rewritten every 3 s, which the terminal status line and the live
window (C:\\WarRoomBot\\progress_view.ps1) print. The status line only reads this file: it never waits on ssh.

    pythonw -m bot.progress         # started at logon (Startup\\WarRoomProgress.cmd); runs until stopped

A section a machine, the clock first:
  PC        the GPU (nvidia-smi: load, memory, which of our processes use it), the CPU (all of it, and ours: the
            project's processes and the games), RAM, games; then a line a job: every job in C:\\WarRoomBot\\jobs still
            running (bot/jobs.py: the one place a job reports, whoever started it), every run whose --run folder has a
            fresh progress.json, and every other project process, so nothing running is hidden;
  hosta,    one ssh a host every 30 s, in the background: our processes, games, cores (CPU time between two looks),
  hostb  the whole machine's use, RAM; a line a job with its progress and end time (gates and evals: games written of
            games planned; runs: progress.json and log.jsonl; jobs.py records), the jobs that run but do nothing, the
            Wine servers and X displays the games use, and what dead runs left with the cores and memory it still
            holds (workers whose parent died, zombie games, Wine servers and X displays no game uses);
  Modal     the apps running there (paid compute), when any.
1 Nov ("it is alot of noncense that is not cleaned, and it doesnot update"): it drew every record ever written,
finished or dead, and polled the 29 Oct extraction on hosta. 1 Nov ("I want what's happening on hostb, on
hosta ... how much processing power are we using ... estimated time"): the sections. Errors go to
C:\\WarRoomBot\\progress_errors.log and never stop the loop; a host that does not answer is shown as unreachable.
"""
from __future__ import annotations

import ctypes
import heapq
import json
import os
import posixpath
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
import traceback
from collections import defaultdict
from datetime import datetime

try:
    import psutil
except Exception:
    psutil = None

try:
    import msvcrt                 # the single-instance lock (Windows)
except ImportError:
    msvcrt = None

from bot import jobs

OUT = r"C:\WarRoomBot\progress.txt"
ERR = r"C:\WarRoomBot\progress_errors.log"
EVERY = 3.0                   # s between rewrites
HOSTS = os.environ.get("WARROOM_HOSTS", "user@compute-host.example.org user@build-host.example.org user@host-a.example.org user@host-b.example.org").split()
REMOTE_EVERY = 30.0           # s between looks at a host
REMOTE_KEEP = 600.0           # s a host that stops answering keeps its last look on show
ENDED_KEEP = 900.0            # s a job of a host that ended stays on show, with how it ended
NEW_PROC = 60.0               # s: a younger process gets no line of its own (one-off commands)
GPU_EVERY = 5.0               # s between nvidia-smi looks
OTHERS_EVERY = 15.0           # s between looks at every process on this PC (1 Nov, measured: a look costs 0.39 s)
BUSY = 0.5                    # cores: a process of no job of ours that used more is shown (an agent's build, a search)
MODAL_EVERY = 60.0            # s between looks at Modal's apps
IDLE = 0.05                   # cores: a job that used less between two looks is doing nothing
HELPERS = {"bot.outbox"}      # modules that serve a job (packing its games), with no progress of their own
OPEN_ENDED = 1000             # iterations still to go: a run meant to go until stopped (--iters 100000) has no end time
GAME = "warroomtrainer"       # the game's executable (WarRoomTrainer.exe; "WarRoomTrainer_" in Linux's ps)
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)      # (pythonw has no console: ssh would flash one)
# 1 Nov, measured: Windows' own ssh (System32\OpenSSH) leaves its sshd-session open on the host after every call, for up
# to 20 min (23 on hosta, 24 on hostb from these looks); Git's ssh closes it
GIT_SSH = r"C:\Program Files\Git\usr\bin\ssh.exe"
SSH = GIT_SSH if os.path.exists(GIT_SSH) else "ssh"
MODAL = r"C:\WarRoomBot\venv\Scripts\modal.exe"
LABEL = 9                     # the width of the machine's name column
WIDTH = 125                   # characters a list line may take after it before it wraps

# read only, at the lowest priority: who we are, the machine, our processes, then the progress files of what runs
# (the rows of each --out file, each --run folder's progress.json and the times of its last 3 iterations, the
# bot/jobs.py records in /scratch/$USER/jobs and in the jobs folder next to each of our Python processes).
# @@zrss: a zombie whose other threads still run keeps its memory, which ps shows as 0 (1 Nov, measured on hosta: 21
# games of rl/speed_w, main thread gone 14.7 h, one thread each still blocked in pipe_read, 104 MB each)
# @@out: a gate's own log (bot/refusal_count.py's stdout): the games that never started, which it does not play again,
# and why it stopped (1 Nov: a gate on hosta stopped 3 times on '8 failed starts in a row' while this line drew 0/36
# games). OUTS and LOGS (set ahead of the script): the files of jobs that ended in the last ENDED_KEEP s, read once more
SCRIPT =r"""renice -n 19 $$ >/dev/null 2>&1
echo "@@host $(hostname -s) $(nproc) $(cut -d' ' -f1 /proc/loadavg) $(date +%s) $$ $(cut -d' ' -f1 /proc/uptime)"
echo "@@cpu $(head -1 /proc/stat)"
echo "@@mem $(awk '/^MemTotal:/{t=$2} /^MemAvailable:/{a=$2} END{print t, a}' /proc/meminfo)"
echo @@ps
# (4 Nov: never cut these lines: a cut at 800 characters lost the --out of a gate and raised a false STALLED)
ps -u "$USER" -o pid=,ppid=,etimes=,times=,rss=,stat=,args=
for p in $(ps -u "$USER" -o pid=,stat= | awk '$2 ~ /^Z/ {print $1}'); do
  for t in /proc/"$p"/task/*; do
    [ "${t##*/}" != "$p" ] && echo "@@zrss $p $(awk '/^VmRSS:/{print $2}' "$t/status" 2>/dev/null)" && break
  done
done 2>/dev/null
echo @@files
{ ps -u "$USER" -o args= | grep -o -E -- '--(out|run)[ =][^ ]+' | sed 's/=/ /'; for f in "${OUTS[@]}"; do echo "--out $f"; done; } | sort -u | while read -r k f; do
  if [ "$k" = --out ]; then
    [ -f "$f" ] && echo "@@rows $(wc -l < "$f") $(stat -c %Y "$f") $f"
  elif [ -f "$f/progress.json" ]; then
    echo "@@prog $(stat -c %Y "$f/progress.json") $f $(head -c 600 "$f/progress.json" | tr -d '\n')"
    [ -f "$f/log.jsonl" ] && echo "@@log $f $(tail -n 3 "$f/log.jsonl" | grep -o -E '"(iter|play_s|learn_s)": [0-9]+' | tr -d '"' | tr '\n' ' ')"
  fi
done
# @@rollev: a rolling runner's events.jsonl (bot/roll.py): the games that ended in the last 30 min, and the earliest event
# of those (the window's start, so a runner that has run less than 30 min is measured over its own time). Numbers only.
for d in $(ps -u "$USER" -o args= | grep 'bot[.]online roll' | grep -o -E -- '--run [^ ]+' | sed 's/^--run //' | sort -u); do
  [ -f "$d/roll/events.jsonl" ] || continue
  echo "@@rollev $d $(awk -v lo=$(( $(date +%s) - 1800 )) -F'[:,]' '/"ev": "end"/ { if ($2+0 >= lo) n++ } $2+0 >= lo { if (f == "" || $2+0 < f) f = $2+0 } END { printf "%d %.2f", n+0, f+0 }' "$d/roll/events.jsonl" 2>/dev/null)"
done
{ for p in $(pgrep -u "$USER" -f 'bot[.]refusal_count'); do echo "$p $(readlink "/proc/$p/fd/1")"; done; for f in "${LOGS[@]}"; do echo "0 $f"; done; } 2>/dev/null | awk '$2 ~ /^\// && !n[$2]++' | while read -r p f; do
  [ -f "$f" ] && printf '@@out %s\t%s\t%s\t%s\n' "$p" "$f" "$(stat -c %Y "$f")" "$(awk '/launching batch|watchdog starting/{c=0;w="";s=""} /^\[[0-9]+\/[0-9]+\] failed start/{c++;w=$0;sub(/.*failed start: */,"",w);w=substr(w,1,100)} /^stopped: /{s=substr($0,1,100)} END{printf "%d\t%s\t%s",c,w,s}' "$f")"
done
for d in $( { echo "/scratch/$USER"; for p in $(pgrep -u "$USER" -x 'python[0-9.]*'); do readlink "/proc/$p/cwd"; done; } 2>/dev/null | sort -u); do
  for f in "$d"/jobs/*.json; do [ -f "$f" ] && echo "@@job $f $(head -c 1500 "$f" | tr -d '\n')"; done
done
# @@game: the games running now (a samples file written in the last 60 s): its path and its last line's t, the
# game's seconds; one command, read only, and only the numbers
now=$(date +%s)
for o in $(ps -u "$USER" -o args= | grep -o -E -- '--out /[^ ]+' | sort -u); do
  case "$o" in /*) ;; *) continue ;; esac
  echo "$(dirname "$o")"
  echo "$(dirname "$o")/work"
done | sort -u | while read -r d; do
  for f in "$d"/*.samples.jsonl; do
    [ -f "$f" ] || continue
    m=$(stat -c %Y "$f" 2>/dev/null) || continue
    [ $((now - m)) -le 60 ] || continue
    echo "@@game $f $(tail -n 1 "$f" | grep -o -E '"t":[0-9.]+' | cut -d: -f2)"
  done
done 2>/dev/null
echo @@end
"""

REMOTE: dict = {h: None for h in HOSTS}      # host -> {"snap": its last look, "ok": when, "fail": (since, why) | None}
STATE: dict = {"gpu": None, "modal": None, "games": []}    # the latest nvidia-smi, Modal and all-process looks
_CPU: dict = {}                              # pid -> psutil.Process: cpu_percent() measures since its last call
_HOST_ONLY = {"conhost.exe"}                 # Windows' console host of each console process: no process of the job's
_ODD: set = set()                            # hosts whose ps lines with an impossible age were left out (logged once)


def log(msg: str) -> None:
    try:
        if os.path.exists(ERR) and os.path.getsize(ERR) > 200_000:
            os.replace(ERR, ERR + ".old")
        with open(ERR, "a", encoding="utf-8") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg.rstrip() + "\n")
    except OSError:
        pass




def hhmm(t: float) -> str:
    return time.strftime("%H:%M", time.localtime(t))


def arg(args: str, k: str, default: str = "") -> str:
    m = re.search(rf"--{k}[ =](\S+)", args)
    return m.group(1) if m else default


def short(path: str) -> str:
    """'/scratch/user/gates_s/plan_a_it100/games.jsonl' -> 'gates_s/plan_a_it100': the last two folders."""
    parts = [p for p in path.replace("\\", "/").split("/") if p]
    if parts and "." in parts[-1]:
        parts = parts[:-1]                            # a file: its folder tells the job
    return "/".join(parts[-2:])






def n_of(n: int, one: str, many: str = "") -> str:
    """'1 game', '2 games', '1 process', '3 processes'."""
    return f"{n} {one if n == 1 else many or one + 's'}"


def gate_left(total: int, rows: int, workers: int, ages: list, durs: list, el: float) -> tuple[float, float] | None:
    """(seconds until a gate's last game ends, the seconds a game takes) or None (not known yet). A game's time: the
    median of the games seen ending (3 at least), else the workers' busy time a game written; then the games left go
    to the workers as they free up (1 Nov: the mean pace said "ends ~13:07" at 48/60 on 24 workers, and the last of
    the 12 games still to play ran past 13:15: the last games of a gate run on few workers). 0: every game still
    running is past a game's time."""
    left = total - rows
    if left <= 0 or workers <= 0:
        return None
    if len(durs) >= 3:
        d = sorted(durs)[len(durs) // 2]
    elif rows:
        d = max(60.0, (workers * el - sum(ages)) / rows)
    else:
        return None
    ends = sorted(max(0.0, d - a) for a in ages)
    if len(ends) >= left:
        return ends[left - 1], d
    free = ends + [0.0] * max(0, workers - len(ends))
    heapq.heapify(free)
    last = ends[-1] if ends else 0.0
    for _ in range(left - len(ends)):
        t = heapq.heappop(free) + d
        last = max(last, t)
        heapq.heappush(free, t)
    return last, d






# ---------------------------------------------------------------------------------------------------- hosta, hostb
def kind_of(p: dict) -> str:
    if p["stat"].startswith("Z"):
        return "zombie"
    low = p["args"].lower()
    if low.startswith("[") and low.endswith("]"):
        low = low[1:-1]       # no command line left: it is exiting (1 Nov: a closed ssh session showed as '[sshd-session]')
    if low.startswith("sshd"):
        return "session"
    first = low.split(None, 1)[0] if low.strip() else ""
    base = first.replace("\\", "/").rsplit("/", 1)[-1]
    if GAME in base:
        return "game"
    if base.startswith("xvfb"):
        return "xvfb"
    if base.startswith("wineserver"):
        return "wineserver"
    if first.startswith(("c:", "z:")) or base.endswith(".exe") or base.startswith("wine"):
        return "wine"
    if base.startswith("python"):
        return "worker" if "multiprocessing" in low else "python"
    return "shell" if base in ("bash", "sh", "dash", "zsh", "ksh") else "other"


def rdesc(args: str) -> str:
    """What a job on a host is, short: 'online train gpu_w/run_fast', 'refusal_count gates_s/x', 'rl/gate4.sh'."""
    t = args.split()
    if not t:
        return "?"
    base = t[0].rsplit("/", 1)[-1]
    if base.startswith("python"):
        if "-m" in t[:-1]:
            i = t.index("-m")
            mod, rest = t[i + 1], t[i + 2:]
            sub = rest[0] if rest and not rest[0].startswith("-") else ""
            loc = arg(args, "run") or arg(args, "out")
            return " ".join(x for x in (mod.removeprefix("bot."), sub, short(loc) if loc else "") if x)
        py = next((x for x in t[1:] if x.endswith(".py")), "")
        return posixpath.basename(py) if py else "python " + " ".join(t[1:3])
    if base in ("bash", "sh", "dash", "zsh", "ksh") and len(t) > 1:
        if t[1] == "-c":
            # what it runs, when it names a program (1 Nov: an agent's game started by hand drew as 'bash -c 'cd
            # /scratch/user…''): the program and the first file it is given, else the command's start
            w = [x.strip("'\";&|()") for x in t[2:]]
            k = next((i for i, x in enumerate(w) if re.search(r"\.(exe|py|sh)$", x, re.I)), None)
            if k is None and "-m" in w[:-1]:
                return f"{base} -c: python -m {w[w.index('-m') + 1]}"
            if k is not None:
                f = next((x for x in w[k + 1:] if re.search(r"[\\/]", x) and "." in x), "")
                return f"{base} -c: " + " ".join(re.split(r"[\\/]", x)[-1] for x in (w[k], f) if x)
            cmd = " ".join(t[2:])
            return f"{base} -c '{cmd[:18]}…'" if len(cmd) > 18 else f"{base} -c '{cmd}'"
        return t[1].removeprefix("./")
    return base


def look(host: str, prev: dict | None) -> dict:
    """One ssh: the host's state, with what each process used since the previous look (prev)."""
    t0 = time.time()
    was = (prev or {}).get("ended", [])
    pre = "".join(f"{name}=({' '.join(shlex.quote(e[k]) for e in was if e[k])})\n" for name, k in (("OUTS", "out"), ("LOGS", "log")))
    # the script goes in on stdin as bytes: no shell quoting to survive, and no \r (text mode would add them)
    r = subprocess.run([SSH, "-x", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", host, "bash -s"],
                       input=(pre + SCRIPT).encode(), capture_output=True, timeout=40, creationflags=NO_WINDOW)
    out = r.stdout.decode("utf-8", "replace")
    if "@@end" not in out:
        err = [x for x in r.stderr.decode("utf-8", "replace").strip().splitlines() if x.strip()]
        raise OSError((err[-1] if err else f"no answer (exit {r.returncode})")[:90])
    tags, rows, sec = defaultdict(list), [], None
    for line in out.splitlines():
        if line.startswith("@@"):
            tag, _, rest = line[2:].partition(" ")
            if tag in ("ps", "files"):
                sec = tag
            elif tag == "end":
                break
            else:
                tags[tag].append(rest)
        elif sec == "ps":
            rows.append(line)
    hf = tags["host"][0].split()
    name, ncpu, load, rnow, me = hf[:5]
    ncpu, rnow, me = int(ncpu), int(rnow), int(me)
    up = float(hf[5]) if len(hf) > 5 and re.fullmatch(r"[\d.]+", hf[5]) else float("inf")
    off = (t0 + time.time()) / 2 - rnow                # the host's clock to this PC's
    procs = {}
    for line in rows:
        p = line.split(None, 6)
        if len(p) == 7 and all(x.isdigit() for x in p[:5]):
            pid, ppid, el, cpu, rss = map(int, p[:5])
            if el > up + 60:            # 1 Nov: one look on hosta drew '-s 47721 d' (an age past the host's uptime)
                if host not in _ODD:    # (ps gives 4123168608 s to a process born during its scan: ~13 an hour on hosta)
                    _ODD.add(host)
                    log(f"{host}: a ps line older than the host's uptime ({up:.0f} s), left out (and further ones "
                        f"without a note until a restart): {line[:200]}")
                continue
            procs[pid] = {"ppid": ppid, "start": rnow - el, "cpu": cpu, "rss": rss, "stat": p[5], "args": p[6]}
    for x in tags["zrss"]:
        z = x.split()
        if len(z) == 2 and z[0].isdigit() and z[1].isdigit() and int(z[0]) in procs:
            procs[int(z[0])]["rss"] = int(z[1])         # a zombie's live threads still hold its memory
    # CPU: seconds used since the previous look; a process started since then used all of its own in the window
    win = rnow - prev["rnow"] if prev else 0
    for pid, p in procs.items():
        q = prev["procs"].get(pid) if prev else None
        if win <= 0:
            p["cores"] = None
        elif q and abs(q["start"] - p["start"]) <= 3:
            p["cores"] = max(0, p["cpu"] - q["cpu"]) / win
        else:
            p["cores"] = p["cpu"] / win if p["start"] >= prev["rnow"] - 3 else None
    ticks = [int(x) for x in tags["cpu"][0].split()[1:9]]           # user nice system idle iowait irq softirq steal
    busy = None
    if prev and len(prev["ticks"]) == len(ticks) == 8:
        d = [a - b for a, b in zip(ticks, prev["ticks"])]
        if sum(d) > 0:
            busy = (sum(d) - d[3] - d[4]) / sum(d) * ncpu
    mem = [int(x) for x in (tags["mem"][0].split() if tags["mem"] else []) if x.isdigit()]
    games = []                                            # (samples file, its game's t s) of the games running now
    for x in tags["game"]:
        f, _, t = x.rpartition(" ")
        if f and re.fullmatch(r"\d+(\.\d+)?", t):
            games.append((f, float(t)))
    speed = _track(host, games, (t0 + time.time()) / 2)  # the look's real time: the middle of its ssh
    gt, gsp = defaultdict(list), defaultdict(list)        # a folder -> the game times (s) of its games running now,
    for f, t in games:                                    # and each with its speed (game s per real s, None: not yet)
        gt[posixpath.dirname(f)].append(t)
        gsp[posixpath.dirname(f)].append((t, speed[f]))

    kids = defaultdict(list)
    for pid, p in procs.items():
        kids[p["ppid"]].append(pid)

    def tree(pid: int) -> list:
        out, stack, seen = [], [pid], set()
        while stack:
            q = stack.pop()
            if q not in seen and q in procs:
                seen.add(q)
                out.append(q)
                stack.extend(kids.get(q, ()))
        return out

    own = set(tree(me)) | {procs.get(me, {}).get("ppid")}               # this look itself, and its sshd-session
    for pid, p in procs.items():
        p["kind"] = kind_of(p)
    for pid in [q for q, p in procs.items() if "systemd --user" in p["args"]]:
        for q in tree(pid):
            procs[q]["kind"] = "session"                                 # the login session's own daemons
    live = {pid: p for pid, p in procs.items() if pid not in own and p["kind"] not in ("session", "zombie")}
    dead = [p for pid, p in procs.items() if pid not in own and p["kind"] == "zombie"]
    tot = {"n": len(live), "games": sum(p["kind"] == "game" for p in live.values()),
           "cores": None if win <= 0 else sum(p["cores"] or 0.0 for p in (*live.values(), *dead)),
           "rss": sum(p["rss"] for p in (*live.values(), *dead)), "zombies": len(dead)}
    for p in live.values():
        t = p["args"].split()
        p["mod"] = t[t.index("-m") + 1] if p["kind"] == "python" and "-m" in t[:-1] else ""

    def job(pid: int) -> dict:
        p, members = live[pid], [q for q in tree(pid) if q in live]
        # a game that exited and its worker has not collected is the job's (1 Nov: a gate on hosta, 0/36 games after
        # 5 min, 24 workers, each game of theirs a zombie within seconds of its start), not something a dead run left
        gone = [q for q in tree(pid) if procs[q]["kind"] == "zombie" and q not in own]
        return {"pid": pid, "ppid": p["ppid"], "args": p["args"], "desc": rdesc(p["args"]), "start": p["start"], "el": rnow - p["start"],
                "cores": None if win <= 0 else sum(live[q]["cores"] or 0.0 for q in members), "members": set(members),
                "games": sum(live[q]["kind"] == "game" for q in members), "gone": set(gone),
                "zgames": sum(GAME in procs[q]["args"].lower() for q in gone),
                "starts": [live[q]["start"] for q in members if live[q]["kind"] == "game"],
                "workers": sum(live[q]["kind"] in ("python", "worker") for q in members) - (p["kind"] == "python"),
                "run": arg(p["args"], "run"), "module": p["mod"]}

    # a job: each bot module whose parent is no bot module (so a script that starts two evals shows both), and each
    # other tree of ours with none in it; the rest has nothing of ours above it: Wine, X displays, orphans
    work = [job(pid) for pid, p in live.items() if p["mod"] and not live.get(p["ppid"], {}).get("mod")]
    taken = set().union(*(j["members"] for j in work)) if work else set()
    bg = defaultdict(lambda: [0, 0.0, 0])                  # group -> [processes, cores, RAM kB]
    for pid in [pid for pid, p in live.items() if p["ppid"] not in live]:
        members = [q for q in tree(pid) if q in live]
        if live[pid]["kind"] in ("python", "shell", "other"):
            if not taken & set(members):
                work.append(job(pid))
            continue
        for q in members:
            k = live[q]["kind"]
            b = bg["wine" if k == "wineserver" else "worker" if k == "python" else k]
            b[0] += k != "wine"                            # (Wine: its servers are counted, not their helpers)
            b[1] += live[q]["cores"] or 0.0
            b[2] += live[q]["rss"]
    held = set().union(*(j["gone"] for j in work)) if work else set()
    orphans = [p for pid, p in procs.items() if p["kind"] == "zombie" and pid not in own and pid not in held]
    if orphans:                                            # [processes, cores, RAM kB, games among them, the oldest's age]
        bg["zombie"] = [len(orphans), sum(p["cores"] or 0.0 for p in orphans), sum(p["rss"] for p in orphans),
                        sum(GAME in p["args"].lower() for p in orphans), max(rnow - p["start"] for p in orphans)]
    files = {"rows": {}, "prog": {}, "log": {}, "out": {}, "rollev": {}}
    for x in tags["out"]:                                 # pid, file, its time, failed starts, the last one's why, the stop
        v = x.split("\t")
        if len(v) == 6 and v[0].isdigit() and v[2].isdigit() and v[3].isdigit():
            files["out"][v[1]] = {"pid": int(v[0]), "mt": int(v[2]), "fails": int(v[3]), "why": v[4].strip(), "stop": v[5].strip()}
    for j in work:
        j["log"] = next((f for f, v in files["out"].items() if v["pid"] in j["members"]), "")
    for x in tags["rows"]:
        n, mt, f = (x.split(None, 2) + ["", "", ""])[:3]
        if n.isdigit() and mt.isdigit():
            files["rows"][f] = (int(n), int(mt))
    for x in tags["prog"]:
        mt, d, js = (x.split(None, 2) + ["", "", ""])[:3]
        if mt.isdigit():
            files["prog"][d] = (int(mt), js)
    for x in tags["rollev"]:                              # run folder, games ended in the window, the window's first event
        v = x.rsplit(" ", 2)
        if len(v) == 3 and v[1].isdigit():
            try:
                files["rollev"][v[0]] = (int(v[1]), float(v[2]))
            except ValueError:
                pass
    for x in tags["log"]:
        d, _, toks = x.partition(" ")
        files["log"][d] = toks
    # the rows its --out file had before it started are an earlier run's (refusal_count adds to the file, and plays
    # every game again): known when the first look at it finds the file older than it; carried over from look to look
    old = {q["pid"]: q for q in (prev or {}).get("work", [])}
    for j in work:
        n, mt = files["rows"].get(arg(j["args"], "out"), (0, 0))
        q = old.get(j["pid"])
        j["base"] = q.get("base", 0) if q and abs(q["start"] - j["start"]) <= 3 else (n if mt < j["start"] - 3 else 0)
    # how long a game of a gate takes here: of its games seen ending between two looks, as many as it wrote rows,
    # the longest (1 Nov: a gate's games died at their start for 10 min, some after more than a minute; they wrote
    # nothing), the last 50
    durs, mid, cur = {}, (prev["rnow"] + rnow) / 2 if prev else 0.0, {j["pid"]: j["start"] for j in work}
    for j in (prev or {}).get("work", []):
        if j["pid"] not in cur or abs(cur[j["pid"]] - j["start"]) > 3:
            continue                                       # that job has ended
        o = arg(j["args"], "out")
        new = files["rows"].get(o, (0, 0))[0] - prev["files"]["rows"].get(o, (0, 0))[0]
        ended = []
        for q in j["members"]:
            a, b = prev["procs"].get(q), procs.get(q)
            if a and a["kind"] == "game" and not (b and b["kind"] == "game" and abs(b["start"] - a["start"]) <= 3):
                ended.append(mid - a["start"])            # it ended since the previous look
        ds = list(prev.get("durs", {}).get(j["pid"], [])) + (sorted(ended)[-new:] if o and new > 0 else [])
        durs[j["pid"]] = ds[-50:]
    # a bot module's job that ended since the previous look stays on show for ENDED_KEEP s with what it last showed;
    # the next look reads its files once more (OUTS, LOGS): the rows its last games wrote, the line it stopped on.
    # A file written after the job ended is another run's
    over = [dict(e) for e in was if rnow - e["end"] < ENDED_KEEP]
    for j in (prev or {}).get("work", []):
        if j["module"] and j["el"] >= NEW_PROC and (j["pid"] not in cur or abs(cur[j["pid"]] - j["start"]) > 3):
            o, lg = arg(j["args"], "out"), prev["files"].get("out", {}).get(j.get("log", ""), {})
            over.append({"label": f"gate {short(o) if o else 'refusal_count'}" if j["module"] == "bot.refusal_count" else j["desc"],
                         "module": j["module"], "args": j["args"], "start": j["start"], "end": mid, "out": o,
                         "log": j.get("log", ""), "rows": prev["files"]["rows"].get(o, (0, 0))[0], "base": j.get("base", 0),
                         "fails": lg.get("fails", 0), "why": lg.get("why", ""), "stop": lg.get("stop", "")})
    for e in over:
        rw, lg = files["rows"].get(e["out"]), files["out"].get(e["log"])
        if rw and rw[1] <= e["end"] + 60:
            e["rows"] = max(e["rows"], rw[0])
        if lg and lg["mt"] <= e["end"] + 60:
            e.update(fails=lg["fails"], why=lg["why"], stop=lg["stop"])
    recs = []
    for x in tags["job"]:
        f, _, js = x.partition(" ")
        try:
            rec = json.loads(js)
            rec["name"] = posixpath.basename(f)[:-5]
            q = procs.get(int(rec.get("pid") or -1))
            if q and rec.get("pid_t") is not None and abs(q["start"] - float(rec["pid_t"])) <= 3:
                recs.append(rec)                                         # its writer still runs
        except (ValueError, TypeError):
            pass
    return {"name": name, "ncpu": ncpu, "load": load, "rnow": rnow, "off": off, "ticks": ticks, "busy": busy,
            "mem": mem, "procs": procs, "tot": tot, "work": work, "bg": dict(bg), "files": files, "recs": recs,
            "durs": durs, "ended": over, "gt": dict(gt), "gsp": dict(gsp)}


def watch_host(host: str) -> None:
    prev = None
    while True:
        try:
            snap = look(host, prev)
            prev = snap
            REMOTE[host] = {"snap": snap, "ok": time.time(), "fail": None}
        except Exception as e:
            why = "ssh timed out" if isinstance(e, subprocess.TimeoutExpired) else str(e) or type(e).__name__
            st = REMOTE.get(host) or {"snap": None, "ok": 0.0, "fail": None}
            REMOTE[host] = {"snap": st["snap"], "ok": st["ok"], "fail": ((st["fail"] or (time.time(),))[0], why)}
            log(f"{host}: {type(e).__name__}: {e}")
        time.sleep(REMOTE_EVERY)


def gate_total(a: str) -> int:
    """The games a refusal_count run plays: --games a level (or those of them in --only), every level."""
    games, levels, only = int(arg(a, "games", "12")), arg(a, "levels", "easy,hard"), arg(a, "only")
    n = len({int(x) for x in only.split(",") if x.isdigit()} & set(range(games))) if only else games
    return n * len(levels.split(","))










# ------------------------------------------------------------------------------------------------------------- the PC
def watch_gpu() -> None:
    exe, k = shutil.which("nvidia-smi"), 0
    if not exe:
        return
    while True:
        try:
            r = subprocess.run([exe, "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],   # wine-lint: not-wine (nvidia-smi)
                               capture_output=True, text=True, timeout=20, stdin=subprocess.DEVNULL, creationflags=NO_WINDOW)
            gpus = [[float(x) for x in line.split(",")] for line in r.stdout.strip().splitlines() if line.strip()]
            names, mem = (STATE["gpu"] or {}).get("names", {}), (STATE["gpu"] or {}).get("mem", {})
            if k % 3 == 0:     # which processes have a context on it (under Windows' WDDM every desktop program with a
                q = subprocess.run([exe, "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],   # wine-lint: not-wine (nvidia-smi)
                                   capture_output=True, text=True, timeout=20, stdin=subprocess.DEVNULL,   # window too);
                                   creationflags=NO_WINDOW)                  # used_memory is often [N/A] under WDDM
                names, mem = {}, {}
                for line in q.stdout.splitlines():
                    f = [x.strip() for x in line.split(",")]
                    if f and f[0].isdigit():
                        names[int(f[0])] = f[1] if len(f) > 1 else ""
                        m = re.match(r"(\d+)\s*MiB", f[2]) if len(f) > 2 else None
                        if m:
                            mem[int(f[0])] = int(m.group(1))
            STATE["gpu"] = {"t": time.time(), "gpus": gpus, "pids": set(names), "names": names, "mem": mem}
        except Exception as e:
            log(f"nvidia-smi: {type(e).__name__}: {e}")
        k += 1
        time.sleep(GPU_EVERY)




def watch_modal() -> None:
    while True:
        try:
            r = subprocess.run([MODAL, "app", "list", "--json"], capture_output=True, timeout=90,
                               stdin=subprocess.DEVNULL, creationflags=NO_WINDOW)
            apps = json.loads(r.stdout.decode("utf-8", "replace") or "[]")
            STATE["modal"] = {"t": time.time(), "apps": apps if isinstance(apps, list) else [], "fail": None}
        except Exception as e:
            st = STATE["modal"] or {"t": 0.0, "apps": []}
            STATE["modal"] = dict(st, fail=(st.get("fail") or (time.time(),))[0])
            log(f"modal: {type(e).__name__}: {e}")
        try:
            STATE["train"] = {"t": time.time(), "lines": train_fetch()}
        except Exception as e:      # the last good look stays on show for 5 MODAL_EVERY, then the app list's line
            log(f"train: {type(e).__name__}: {e}")
        busy = [a.get("app_id") for a in (STATE["modal"] or {}).get("apps", [])
                if isinstance(a, dict) and str(a.get("tasks") or 0).isdigit() and int(a.get("tasks") or 0) > 0]
        if busy:
            try:
                STATE["vol"] = {"t": time.time(), "lines": vol_fetch(busy[0])}
            except Exception as e:
                log(f"vol: {type(e).__name__}: {e}")
        else:
            STATE["vol"] = None
        time.sleep(MODAL_EVERY)




def scan() -> tuple[dict, dict, list, list]:
    """(pid -> parent pid of every process, the project processes {pid: (ppid, start, args, exe name)}, the games,
    the orphans: spawn children whose parent is gone, see find_orphans)."""
    if psutil is None:
        return {}, {}, [], []
    me, tree, procs, games, alive, cands = os.getpid(), {}, {}, [], {}, []
    for p in psutil.process_iter(["pid", "ppid", "name", "create_time"]):
        i = p.info
        name = (i["name"] or "").lower()
        if name not in _HOST_ONLY:
            tree[i["pid"]] = i["ppid"]
        if i["create_time"]:
            alive[i["pid"]] = i["create_time"]
        if name.startswith(GAME):
            games.append(i["pid"])
        if not name.startswith("python") or i["pid"] == me or not i["create_time"]:
            continue
        try:
            args = p.cmdline()
        except Exception:
            continue
        s = " ".join(args)
        mod = args[args.index("-m") + 1] if "-m" in args[:-1] else ""
        if "multiprocessing" in s:
            try:
                private = p.memory_info().private
            except Exception:
                private = 0.0
            cands.append((i["pid"], i["ppid"], i["create_time"], s, private))
        if "bot.progress" not in s and ("warroom" in s.lower() or mod.startswith("bot.")):
            procs[i["pid"]] = (i["ppid"], i["create_time"], args, name)
    return tree, procs, games, find_orphans(time.time(), cands, alive)


def describe(args: list) -> str:
    """'pc_side.py --run C:\\WarRoomBot\\gpu_run_fast ...' -> 'pc_side gpu_run_fast'."""
    rest = args[1:]
    if "-m" in rest[:-1]:
        i = rest.index("-m")
        what, rest = rest[i + 1], rest[i + 2:]
    else:
        i = next((k for k, x in enumerate(rest) if x.lower().endswith((".py", ".exe"))), None)
        if i is None:
            return "python " + " ".join(rest)[:60]
        what, rest = os.path.splitext(os.path.basename(rest[i]))[0], rest[i + 1:]
    where = next((os.path.basename(x.rstrip("/\\")) for x in rest if not x.startswith("-") and ("/" in x or "\\" in x)), "")
    return f"{what} {where}".strip()


def cores_of(pids) -> float:
    """Cores these processes used since the last frame (a process seen for the first time counts from now)."""
    n = 0.0
    for pid in pids:
        p = _CPU.get(pid)
        try:
            if p is None or not p.is_running():
                _CPU[pid] = psutil.Process(pid)
                _CPU[pid].cpu_percent(None)
            else:
                n += p.cpu_percent(None) / 100.0
        except Exception:
            _CPU.pop(pid, None)
    return n






# ------------------------------------------------------------------------------------------------------------ the display
# 1 Nov ("too cluttered"): a line a machine (what runs, how much of it is ours), then only the jobs that are
# running, each as a header and three lines: Progress (bar, done/total), Timing (elapsed, ETA, total), Resources. An ETA
# is always measured (items done over time, or the seconds an iteration took in log.jsonl), else "measuring".
BAR = 12                  # cells in a job's bar
MAX_LINES = 9             # progress.txt holds at most this many lines (the terminal status line shows them)
ALARM_LINES = 2           # alarm lines at most; when there are more, the last one ends with "+N more"
LABEL_W = 12              # the width of a machine's label column
LAST = r"C:\WarRoomBot\progress.last.txt"     # the last whole frame: the status line prints it while OUT is replaced
_LOGS: dict = {}          # a run's log.jsonl -> {"off": bytes read, "its": [(iter, play_s, learn_s)], "mt": its mtime}


def fmt(s: float) -> str:
    """'45s', '4m 12s', '1h 42m', '3d 5h'."""
    s = int(max(0, s))
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m {s % 60:02d}s"
    if s < 100 * 3600:
        return f"{s // 3600}h {s % 3600 // 60:02d}m"
    return f"{s // 86400}d {s % 86400 // 3600}h"


def read_log(d: str) -> dict:
    """The iterations a run's log.jsonl holds (play_s + learn_s: the iteration's wall time), read only as it grows."""
    path = os.path.join(d, "log.jsonl")
    st = _LOGS.setdefault(path, {"off": 0, "its": [], "mt": 0.0})
    try:
        size, st["mt"] = os.path.getsize(path), os.path.getmtime(path)
        if size < st["off"]:
            st["off"], st["its"] = 0, []
        if size > st["off"]:
            with open(path, "rb") as f:
                f.seek(st["off"])
                data = f.read(size - st["off"])
            end = data.rfind(b"\n")
            if end >= 0:
                for ln in data[:end].splitlines():
                    try:
                        r = json.loads(ln)
                        st["its"].append((int(r["iter"]), float(r["play_s"]), float(r["learn_s"])))
                    except (ValueError, KeyError, TypeError):
                        pass
                st["off"] += end + 1
                st["its"] = st["its"][-50:]
    except OSError:
        pass
    return st


def pace_of(its: list) -> float:
    """Seconds an iteration takes: the mean of the last 8 logged (0: none logged)."""
    s = [p + l for _, p, l in its[-8:]]
    return sum(s) / len(s) if s else 0.0


def pace_toks(toks: str) -> float:
    """The same from a host's tail of log.jsonl ('iter: 5 play_s: 900 learn_s: 300 ...')."""
    per, cur = [], {}
    for k, v in re.findall(r"(iter|play_s|learn_s)\"?: (\d+)", toks):
        if k == "iter" and cur:
            per.append(cur)
            cur = {}
        cur[k] = int(v)
    per.append(cur)
    s = [c["play_s"] + c["learn_s"] for c in per if "play_s" in c and "learn_s" in c]
    return sum(s) / len(s) if s else 0.0


def fmt_short(s: float) -> str:
    """'56s', '5m45s', '1h42m', '4d12h': an ETA's form."""
    s = int(max(0, s))
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m{s % 60:02d}s"
    if s < 100 * 3600:
        return f"{s // 3600}h{s % 3600 // 60:02d}m"
    return f"{s // 86400}d{s % 86400 // 3600}h"


def mkjob(host: str, title: str, el: float, count: str, frac: float | None = None, secs: float | None = None,
          detail: str = "", done=None, total=None, etxt: str | None = None, group: str | None = None,
          run: int | None = None) -> dict:
    """One job's line: its title, its count (in its own unit), the bar at frac (None: no bar), its detail, and its ETA:
    secs (seconds left; None: measuring) or etxt (the ETA's text, when it is not a time). group: jobs of one kind on
    one host become one line (their games summed)."""
    return {"host": host, "title": title, "el": el, "count": count, "frac": frac, "secs": secs, "detail": detail,
            "done": done, "total": total, "etxt": etxt, "group": group, "run": run}


def eta_txt(j: dict) -> str:
    if j["etxt"]:
        return j["etxt"]
    return "measuring" if j["secs"] is None else fmt_short(j["secs"])


def render_job(j: dict) -> str:
    """'GPU learner (run_k3)        it127/400 [██████░░░░░░] 31%  pulling games: 19/22 · ~24m/iter · ETA 4d12h'."""
    if j.get("line"):                                 # a line of its own (the host's roll)
        return j["line"]
    parts = [f"{j['title'][:40]:<24}"]
    if j["count"]:
        parts.append(j["count"])
    if j["frac"] is not None:
        f = max(0.0, min(1.0, j["frac"]))
        n = int(round(f * BAR))
        parts.append(f"[{'█' * n}{'░' * (BAR - n)}] {int(f * 100):>3}%")
    tail = [x for x in (j["detail"], f"ETA {eta_txt(j)}") if x]
    return " ".join(parts) + "  " + " · ".join(tail)


def merge_group(gs: list) -> dict:
    """The jobs of one kind on one host as one: games summed, the slowest ETA ('hosta eval: 2 batches, 0/2 games')."""
    if len(gs) == 1:
        return gs[0]
    done = sum(g["done"] or 0 for g in gs)
    total = sum(g["total"] or 0 for g in gs)
    secs = None if any(g["secs"] is None for g in gs) else max(g["secs"] for g in gs)
    if all(g["etxt"] == "done" for g in gs):
        etxt = "done"
    elif secs is None:
        etxt = next((g["etxt"] for g in gs if g["etxt"]), None)
    else:
        bound = any((g["etxt"] or "").startswith("≤") for g in gs)
        etxt = ("≤" if bound else "") + fmt_short(secs)
    run = sum(g["run"] or 0 for g in gs)
    host = gs[0]["host"]
    return mkjob(host, f"{host.lower()} eval: {len(gs)} batches", max(g["el"] for g in gs), f"{done}/{total} games",
                 done / total if total else 0.0, secs, f"{run} running" if run else "", done=done, total=total, etxt=etxt)


def merge_jobs(js: list) -> list:
    """Jobs with a group (the eval batches of a game or two on a host) become one line each; the others stay in order."""
    groups: dict = defaultdict(list)
    for j in js:
        if j.get("group"):
            groups[(j["host"], j["group"])].append(j)
    out, seen = [], set()
    for j in js:
        if not j.get("group"):
            out.append(j)
            continue
        key = (j["host"], j["group"])
        if key not in seen:
            seen.add(key)
            out.append(merge_group(groups[key]))
    return out


def res_text(cores, games: int = 0, workers: int = 0, extra: str = "") -> str:
    return " · ".join(x for x in (extra, f"{cores:.1f} cores" if cores is not None and cores >= IDLE else "",
                                  f"{games} active games" if games else "",
                                  f"{workers} worker processes" if workers else "") if x)


_SPEED: dict = {}                 # host -> {a game's samples file: {"last": (game s, real s), "rates": [game s per real s]}}
SPEED_MIN_REAL = 5.0              # s: a look this soon after the last one of a game is ignored
SPEED_LOOKS = 3                   # a game's speed is the mean of its last 3 measured rates


def _track(host: str, games: list, now: float) -> dict:
    """{samples file: its game's speed (game s per real s), or None before 2 looks}, from one look at a host. A look
    5 s or less after the game's last measured look, or with no game time since, is ignored; game time that went back
    is a new game in the same file."""
    st, out = _SPEED.setdefault(host, {}), {}
    for f, t in games:
        e = st.get(f)
        if e is None or t < e["last"][0]:
            e = st[f] = {"last": (t, now), "rates": []}
        else:
            dg, dr = t - e["last"][0], now - e["last"][1]
            if dg > 0 and dr >= SPEED_MIN_REAL:
                e["rates"] = (e["rates"] + [dg / dr])[-SPEED_LOOKS:]
                e["last"] = (t, now)
        out[f] = sum(e["rates"]) / len(e["rates"]) if e["rates"] else None
    for f in [f for f in st if f not in out]:          # no longer running
        del st[f]
    return out


def game_left(t: float, cap: float, speed: float) -> float:
    """Real seconds until a game at game time t reaches its cap, at its speed (game s per real s)."""
    return max(0.0, cap - t) / speed


def speed_eta(gs: list, left: int, slots: int, minutes: float | None, el: float) -> tuple[float | None, str, str]:
    """(seconds, its text, a hint) of a batch's ETA, an upper bound. gs: the games running now, (game s, speed or None);
    left: the games not played yet, the running ones included; slots: the games that run at once; minutes: the batch's
    --minutes cap. The slowest running game ends by its cap at its speed; the games not started then take
    ceil(n / slots) games of a cap each. Without the slots, that part is left out."""
    if left <= 0 and not gs:
        return 0.0, "done", "all played"
    if minutes is None:
        return None, "unknown", "no --minutes cap"
    if any(sp is None for _, sp in gs) or (not gs and slots <= 0):
        return None, "measuring", ""
    cap = minutes * 60
    unstarted = max(0, left - len(gs))
    extra = -(-unstarted // slots) * cap if unstarted and slots > 0 else 0.0
    if gs:
        t, sp = max(gs, key=lambda g: game_left(g[0], cap, g[1]))
        run, hint = game_left(t, cap, sp), f"slowest {sp:.1f}x"
    else:
        run, hint = 0.0, f"none running, {left} to play"
    eta = run + extra
    return eta, "≤" + fmt_short(eta), hint


def rec_job(r: dict, host: str, now: float, res: str = "") -> dict:
    """A job that reports through bot/jobs.py."""
    done, total, el = r["done"], r["total"], now - r["started"]
    made = done - r.get("done0", 0.0)
    eta = el / made * (total - done) if made > 0 and el > 10 and total > done else (0.0 if total and done >= total else None)
    unit = r.get("unit") or "items"
    frac = done / total if total else 0.0
    return mkjob(host, r.get("label", r.get("name", "job")), el, f"{done:,.0f}/{total:,.0f} {unit}", frac, eta, res,
                 etxt="done" if total and done >= total else None)


def what_short(what: str) -> str:
    """'pulling games: 19 of 22' -> 'pulling games: 19/22'."""
    return re.sub(r"(\d+) of (\d+)", r"\1/\2", what)


def iter_job(host: str, title: str, it: int, iters: int, pace: float, el: float, partial: float, what: str, res: str,
             quiet: float = 0.0) -> dict:
    """A run of iterations: `it` iterations done of `iters`, the next one `partial` s in; the ETA from the measured pace."""
    note = f"STALLED {int(quiet // 60)} min" if pace and quiet > max(jobs.STALL_MIN, 1.5 * pace) else ""
    per = f"~{pace / 60:.0f}m/iter" if pace else ""
    ph = what_short(what) if what and what != "stopped" else ""
    detail = " · ".join(x for x in (ph, note, per, res) if x)
    if iters - it > OPEN_ENDED:
        return mkjob(host, title, el, f"it{it} (no end set)", None, None, detail, etxt="none (open-ended)")
    left = max(0, iters - it)
    eta = (max(0, left - 1) * pace + max(0.0, pace - partial)) if pace else None
    return mkjob(host, title, el, f"it{it}/{iters}", it / iters if iters else 0.0, eta, detail)


def clock(s: float) -> str:
    """'9:40', '40:00' (minutes, then seconds)."""
    s = int(max(0, s))
    return f"{s // 60}:{s % 60:02d}"


def running_txt(ts: list, cap: float | None) -> str:
    """'15 running · game time median 9:40, max 10:30 of 40:00': the games running now (their game times, s) and the
    batch's --minutes cap (None: not known, then no 'of'). '' when none runs."""
    if not ts:
        return ""
    ts = sorted(ts)
    of = f" of {clock(cap * 60)}" if cap else ""
    return f"{len(ts)} running · game {clock(ts[len(ts) // 2])} median, {clock(ts[-1])} max{of}"


def cap_min(args: str) -> float | None:
    """The batch's --minutes (its games' cap), or None."""
    try:
        return float(arg(args, "minutes"))
    except ValueError:
        return None


# ---- hosta, hostb
def host_jobs(host: str, now: float, local: set) -> list[dict]:
    st = REMOTE.get(host)
    s = st["snap"] if st else None
    if not s or now - st["ok"] > REMOTE_KEEP:
        return []
    hn, out = host_name(host).upper(), []
    rolls = [j for j in s["work"] if is_roll(j)]        # rolling actors: one line for all of them, below
    for j in sorted(s["work"], key=lambda j: j["start"]):
        if j["module"] in HELPERS or (not j["module"] and j["el"] < NEW_PROC and not j["games"]) or is_roll(j):
            continue
        try:
            out += host_job(j, s, now, local, hn)
        except Exception:
            log(f"{host}: cannot draw {j['desc']}: {traceback.format_exc(limit=2)}")
    if rolls:
        try:
            out.append(roll_line(hn, s, now, rolls))
        except Exception:
            log(f"{host}: cannot draw the roll: {traceback.format_exc(limit=2)}")
    return out


def is_roll(j: dict) -> bool:
    """A process of `bot.online roll` (bot/roll.py's rolling actors): the runner, its forked games, or a dead runner's
    leftovers. Drawn as the host's one roll line, never one by one."""
    t = j["args"].split()
    return j["module"] == "bot.online" and "-m" in t and t[t.index("-m") + 2:t.index("-m") + 3] == ["roll"]


def roll_line(hn: str, s: dict, now: float, rolls: list) -> dict:
    """The host's rolling actors on one line: 'roll: 38 slots · 38 running · 66 games/h (last 30 min)'. The runner is the
    root whose parent is still ours; a root whose parent died is a dead runner's leftover (its games are counted apart).
    Slots and running from the runner's progress.json (roll.slots, roll.busy); games/h from its events.jsonl: the games
    that ended in the window, over the window (its span, when the runner has run less than 30 min)."""
    f = s["files"]
    live = [j for j in rolls if j["ppid"] in s["procs"]]
    gone = [j for j in rolls if j["ppid"] not in s["procs"]]
    dirs = {arg(j["args"], "run") for j in live}
    d = max(dirs, key=lambda x: f["prog"].get(x, (0,))[0]) if dirs else None
    nleft = sum(j["games"] for j in gone)
    left = f"{n_of(nleft, 'game')} adopted from the previous runner (still running)" if nleft else ""
    if d is None:
        text = "roll: no runner"
    elif d not in f["prog"]:
        text = "roll: running, no progress written"
    else:
        mt, js = f["prog"][d]
        try:
            r = json.loads(js)["roll"]
            slots, busy = int(r["slots"]), int(r["busy"])
        except (ValueError, KeyError, TypeError):
            slots = busy = None
        if slots is None:
            text = "roll: running, progress unreadable"
        elif s["rnow"] - mt > 120:
            text = f"roll: no progress since {hhmm(mt + s['off'])}"
        else:
            n, first = f["rollev"].get(d, (0, None))
            span = min(1800.0, s["rnow"] - first) if first is not None else 1800.0
            games = "?" if span < 60 else f"{n * 3600 / span:.0f}"
            win = "(last 30 min)" if span >= 1800 else f"(last {span / 60:.0f} min)"
            text = f"roll: {slots} slots · {busy} running · {games} games/h {win}"
    if left:
        text = f"{text} · {left}"
    j = mkjob(hn, hn.lower(), 0.0, "", None, None, "")
    j["line"] = f"{hn.lower():<24}{text}"
    return j


ROLL_LOG: dict = {}              # log.jsonl -> ((mtime, size), its last 3 rolling iterations)


def roll_iters(d: str) -> list:
    """(iter, iter_s) of a rolling learner's last 3 iterations in d/log.jsonl. bot/roll.py's rec_fields writes iter_s (the
    wall time between two batches) on rolling iterations only: the barrier learner's records have none. Read from the
    log's tail, again only when the file changed."""
    path = os.path.join(d, "log.jsonl")
    try:
        st = os.stat(path)
    except OSError:
        return []
    key = (st.st_mtime, st.st_size)
    if path in ROLL_LOG and ROLL_LOG[path][0] == key:
        return ROLL_LOG[path][1]
    try:
        with open(path, "rb") as f:
            f.seek(max(0, st.st_size - 2_000_000))
            lines = f.read().splitlines()
    except OSError:
        return []
    if st.st_size > 2_000_000:
        lines = lines[1:]                          # (cut at its start)
    out = []
    for ln in lines:
        if b'"iter_s"' not in ln:
            continue
        try:
            r = json.loads(ln)
            out.append((int(r["iter"]), float(r["iter_s"])))
        except (ValueError, KeyError, TypeError):
            pass
    out = out[-3:]
    ROLL_LOG[path] = (key, out)
    return out


def learner_line(now: float) -> dict | None:
    """The PC's learner in rolling mode (its progress.json has 'roll'): iteration N/400, the mean wall time of its last 3
    iterations (measured, from log.jsonl: never the barrier timing), the ETA from that mean, and whether it is collecting
    games or learning. None: not a rolling learner (or no progress.json)."""
    p = os.path.join(LEARNER_DIR, "progress.json")
    try:
        with open(p, encoding="utf-8") as fh:
            pj = json.load(fh)
        mt = os.path.getmtime(p)
    except (OSError, ValueError):
        return None
    if "roll" not in pj:
        return None
    it, iters, what = int(pj["iter"]), int(pj["iters"]), str(pj.get("what", ""))
    its = roll_iters(LEARNER_DIR)
    if len(its) >= 3:
        mean = sum(x[1] for x in its) / 3
        per = f"{fmt_short(mean)}/iter (mean of last 3)"
        secs = max(0, iters - it) * mean
    else:
        per = f"measuring: {len(its)} of 3 rolling iterations"
        secs = None
    low = what.lower()
    if low.startswith("waiting for games"):
        ph = "collecting: " + what_short(what.split(":", 1)[1].strip())
    elif low.startswith("learning"):
        ph = "learning: " + (what.split(",", 1)[1].strip() if "," in what else "")
    else:
        ph = what
    note = f"no progress since {hhmm(mt)}" if now - mt > 300 else ""
    detail = " · ".join(x for x in (note, ph.rstrip(": "), per) if x)
    return mkjob("PC", "learner gpu_run_k3", 0.0, f"it{it}/{iters}", it / iters if iters else 0.0, secs, detail)


def host_job(j: dict, s: dict, now: float, local: set, hn: str) -> list[dict]:
    off, f = s["off"], s["files"]
    res = res_text(j["cores"])                       # (the games running are in the job's own detail)
    recs = [r for r in s["recs"] if int(r.get("pid") or -1) in j["members"]]
    if recs:                                         # it reports through bot/jobs.py
        return [rec_job(dict(r, started=r["started"] + off, t=r["t"] + off), hn, now, res) for r in recs]
    if j["module"] == "bot.refusal_count":           # a gate or an eval: games written of games planned
        o = arg(j["args"], "out")
        where = short(o) if o else "refusal_count"
        if any(nm.endswith(where.replace("/", "_")) for nm in local):
            return []                                # a ladder on this PC draws it already
        rows, _ = f["rows"].get(o, (0, 0))
        rows -= min(j.get("base", 0), rows)          # (an earlier run's rows in the same file)
        total = gate_total(j["args"])
        lg = f.get("out", {}).get(j.get("log", ""), {})
        fails = lg.get("fails", 0)
        can = total - fails                          # the games it can still write
        name = posixpath.basename(posixpath.dirname(o)) if o else "gate"
        wd = posixpath.join(posixpath.dirname(o), "work") if o else ""   # the games running now: the --out's folder, plus work/
        prog = running_txt(s["gt"].get(wd, []), cap_min(j["args"])) if o else ""
        if fails:
            prog = " · ".join(x for x in (n_of(fails, "failed start"), prog) if x)
        gs = s["gsp"].get(wd, [])
        # (2 Nov) the tail filler (hosta/hostb filler/filler.py) runs one game per refusal_count process (--only G) and pauses
        # them with SIGSTOP while training runs: a stopped job (every member in ps state T) or a one-game batch is not stalled
        stopped = bool(j["members"]) and all(s["procs"].get(q, {}).get("stat", "T").startswith("T") for q in j["members"])
        one_game = len([x for x in (arg(j["args"], "only") or "").split(",") if x.strip()]) == 1
        # the games running: the game processes in this job's own tree (1 Nov/4 Nov: a Medium or Hard game runs up to 2400 s
        # and writes its samples rarely, so 'a samples file fresh in 60 s' counted 0 running while 118 trainers ran)
        n_run = max(len(gs), j["games"])
        st = None if (stopped or one_game) else stall_for(now, f"{hn}|{wd}", rows, can, n_run)
        if st is not None:
            CUR[f"STALLED-{hn}-{where}"] = (f"STALLED BATCH {hn} {where}: {rows} of {can} games, none finished for "
                                            f"{fmt(st)}, {n_run} running")
        secs, etxt, hint = (0.0, "done", "") if rows >= can else speed_eta(
            gs, can - rows, j["workers"], cap_min(j["args"]), j["el"])
        det = " · ".join(x for x in (prog, hint, res) if x)
        return [mkjob(hn, f"{hn.lower()} eval {name}", j["el"], f"{rows}/{total} games", rows / total if total else 0.0,
                      secs, det, done=rows, total=total, etxt=etxt, group="eval", run=n_run)]
    d = j["run"]
    if d in f["prog"] and f["prog"][d][0] >= j["start"] - 5:     # a run, and its progress.json is this run's
        try:
            p = json.loads(f["prog"][d][1])
            it, iters, what = int(p["iter"]), int(p["iters"]), str(p.get("what", ""))
        except (ValueError, KeyError, TypeError):
            it = None
        if it is not None:
            m = re.search(r"(\d+) of (\d+) games", what)
            if m:                                    # an iteration's games being played
                done, total = int(m.group(1)), int(m.group(2))
                n = arg(j["args"], "it") or str(it)
                # its games' folder: <run>/work/it<NNNN> (1 Nov, hosta: run_k3's it0127 holds one samples file a game)
                gd = posixpath.join(d, "work", f"it{int(n):04d}") if n.isdigit() else ""
                gs = s["gsp"].get(gd, [])
                st = stall_for(now, f"{hn}|{gd}", done, total, len(gs)) if gd else None
                if st is not None:
                    CUR[f"STALLED-{hn}-iteration-{n}"] = (f"STALLED BATCH {hn} Rollout Workers (Iteration {n}): {done} of "
                                                          f"{total} games, none finished for {fmt(st)}, {len(gs)} running")
                secs, etxt, hint = (0.0, "done", "") if done >= total else speed_eta(
                    gs, total - done, j["workers"], cap_min(j["args"]), j["el"])
                run_t = running_txt(s["gt"].get(gd, []), cap_min(j["args"])) if gd else ""
                det = " · ".join(x for x in (run_t, hint, res) if x)
                return [mkjob(hn, f"{hn.lower()} rollout it{n}", j["el"], f"{done}/{total} games",
                              done / total if total else 0.0, secs, det, done=done, total=total, etxt=etxt, run=len(gs))]
            if iters > 0:
                return [iter_job(hn, j["desc"], it, iters, pace_toks(f["log"].get(d, "")), j["el"], 0.0, "", res,
                                 now - (f["prog"][d][0] + off))]
    if (j["cores"] or 0.0) >= 1.0 or j["games"]:
        return [mkjob(hn, j["desc"], j["el"], "", None, None, " · ".join(x for x in ("running, no progress reported", res) if x),
                      etxt="unknown")]
    return []


# ---- the PC
def pc_run_job(ct: float, args: list, now: float, team: set, cores: float, g) -> dict | None:
    """A run on this PC from its --run folder (progress.json, and log.jsonl for the iteration time)."""
    d = next((x.split("=", 1)[1] for x in args if x.startswith("--run=")), None)
    if d is None and "--run" in args[:-1]:
        d = args[args.index("--run") + 1]
    p = os.path.join(d or "", "progress.json")
    if not d or not os.path.exists(p) or os.path.getmtime(p) < ct - 5:
        return None                                   # none, or the previous run's
    with open(p, encoding="utf-8") as fh:
        pj = json.load(fh)
    it, iters, what = int(pj["iter"]), int(pj["iters"]), str(pj.get("what", ""))
    lg = read_log(d)
    pace = pace_of(lg["its"])
    if lg["its"] and abs(it - (lg["its"][-1][0] + 1)) <= 2:
        # progress.json is written by two phases at once (pulling iteration N+1's games while N is learned, so its
        # iter flips between the two): the iterations done are the ones in log.jsonl
        it = lg["its"][-1][0] + 1
    last = max(lg["mt"], ct)                          # the iteration under way began when the last was logged, or the run started
    quiet = now - max(os.path.getmtime(p), last)
    on_gpu = bool(g and g["pids"] & team)
    vram = sum(g.get("mem", {}).get(x, 0) for x in team) if g else 0
    ext = ""
    if on_gpu:
        ext = f"{vram / 1024:.1f} GB VRAM" if vram else (f"{g['gpus'][0][1] / 1024:.1f} GB VRAM (card)" if g["gpus"] else "GPU")
    name = os.path.basename(d.rstrip("/\\")).removeprefix("gpu_")
    jb = iter_job("PC", f"{'GPU learner' if on_gpu else 'run'} ({name})", it, iters, pace, now - ct, now - last, what,
                  res_text(cores, 0, 0, ext), quiet)
    jb["dir"] = os.path.basename(d.rstrip("/\\"))
    return jb


def pc_part(now: float, recs: list, tree: dict, procs: dict, games: list) -> tuple[list, list]:
    """(the PC's machine segments [GPU, RAM, commit], its jobs)."""
    kids = defaultdict(list)
    for pid, pp in tree.items():
        if pp != pid:
            kids[pp].append(pid)

    def members(pid: int) -> list:
        out, stack, seen = [], [pid], set()
        while stack:
            q = stack.pop()
            if q not in seen:
                seen.add(q)
                out.append(q)
                stack.extend(kids.get(q, ()))
        return out

    roots = [pid for pid, (ppid, _, _, _) in procs.items() if ppid not in procs]
    team = {r: members(r) for r in roots}
    used = {r: cores_of(m) for r, m in team.items()}
    loose = [x for x in games if not any(x in m for m in team.values())]
    cores_of(loose)                               # (measured every frame: the next look's cores are since this one)
    alive = set().union(*team.values(), loose) if team or loose else set()
    for pid in [p for p in _CPU if p not in alive]:
        del _CPU[pid]
    STATE["games"] = games
    g = STATE["gpu"]
    g = g if g and now - g["t"] < 30 else None
    segs = []                                     # the PC's line: GPU, RAM, commit
    if g and g["gpus"]:
        segs.append(f"GPU {g['gpus'][0][0]:.0f}%")
    elif shutil.which("nvidia-smi"):
        segs.append("GPU ?")
    vm = psutil.virtual_memory()
    segs.append(f"RAM {vm.used / 2**30:.1f}/{vm.total / 2**30:.1f} GB")
    ci = commit_info()
    if ci:
        segs.append(f"commit {ci[0]:.0f}/{ci[1]:.0f} GB")
    out, owned, runs = [], set(), []              # runs: (the run folder's name, when its process started)
    try:
        lj = learner_line(now)                    # the learner in rolling mode: its own line, measured
    except Exception:
        lj = None
        log(f"cannot read the learner: {traceback.format_exc(limit=2)}")
    if lj:
        out.append(lj)
    lname = os.path.basename(LEARNER_DIR.rstrip("\\/"))
    for pid in sorted(roots, key=lambda r: procs[r][1]):
        ppid, ct, args, name = procs[pid]
        if name.startswith("pythonw") or now - ct < NEW_PROC:
            continue                                  # a daemon, or just started
        try:
            jb = pc_run_job(ct, args, now, set(team[pid]), used.get(pid, 0.0), g)
        except Exception:
            jb = None
            log(f"cannot read the run of {pid}: {traceback.format_exc(limit=2)}")
        if jb and lj and jb.get("dir") == lname:
            continue                                  # the learner's rolling line above is this run
        if jb:
            out.append(jb)
            owned.add(pid)
            runs.append((jb["dir"], ct))
    for r in recs:                                    # every other job that reports through bot/jobs.py
        if lj and lname in r.get("label", ""):
            continue                                  # the learner's line above is this record
        chain, p, seen = [], r.get("pid"), 0
        while p and seen < 64:
            chain.append(p)
            p, seen = tree.get(p), seen + 1
        own = next((c for c in chain if c in team), None)
        if own in owned or any(d in r.get("label", "") or (r.get("pid") is None and ct <= r["t"] + 2) for d, ct in runs):
            continue                                  # the run above is this job (a record of an older copy of jobs.py has no writer)
        if own is not None:
            owned.add(own)
        try:
            out.append(rec_job(r, "PC", now, res_text(used.get(own) if own else None)))
        except Exception:
            log(f"cannot draw {r.get('name')}: {traceback.format_exc(limit=2)}")
    for pid in sorted(roots, key=lambda r: procs[r][1]):          # a heavy project process that reports nothing
        ppid, ct, args, name = procs[pid]
        if pid in owned or name.startswith("pythonw") or now - ct < NEW_PROC or used.get(pid, 0.0) < 1.0:
            continue
        out.append(mkjob("PC", describe(args), now - ct, "", None, None,
                         " · ".join(x for x in ("running, no progress reported", res_text(used.get(pid))) if x),
                         etxt="unknown"))
    return segs, out


def host_name(h: str) -> str:
    """'user@compute-host.example.org' -> 'hosta'; an address stays whole."""
    a = h.split("@")[-1]
    return a if re.fullmatch(r"[\d.]+", a) else a.split(".")[0]


def host_machine(host: str, now: float) -> str:
    """The host's line: 'CPU 69% busy · ours 4.5 cores · others 83.3 cores · RAM 25.2/378 GB (7%)'."""
    st = REMOTE.get(host)
    if st is None:
        return "checking..."
    s, fail = st["snap"], st["fail"]
    if s is None or now - st["ok"] > REMOTE_KEEP:
        return f"unreachable since {hhmm(fail[0])} ({fail[1]})" if fail else "unreachable"
    t, n = s["tot"], s["ncpu"]
    ours = f"{t['cores']:.1f} cores" if t["cores"] is not None else "? cores"
    if s["busy"] is not None:
        other = f"{max(0.0, s['busy'] - t['cores']):.1f} cores" if t["cores"] is not None else "? cores"
        cpu = f"CPU {100 * s['busy'] / n:.0f}% busy · ours {ours} · others {other}"
    else:
        cpu = f"CPU ? busy · ours {ours} · others ?"
    segs = [cpu]
    if len(s["mem"]) == 2:
        tot, av = s["mem"][0] / 2**20, s["mem"][1] / 2**20
        segs.append(f"RAM {tot - av:.1f}/{tot:.0f} GB ({100 * (tot - av) / tot:.0f}%)")
    if fail:
        segs.append(f"no answer since {hhmm(fail[0])}")
    return " · ".join(segs)


# 2 Nov (the [MODAL] line said only "ephemeral (detached), 1 container"): the trainings on hostb are read from
# its chain.log and each run's client log, one ssh call per MODAL_EVERY (watch_modal). Read only, 20 s at most.
TRAIN_HOST = "user@build-host.example.org"
TRAIN_TIMEOUT = 20.0          # s: the ssh call is killed after this
TRAIN_STALE = 900.0           # s: a running training whose client log is not written this long is marked
TRAIN_TS = "%Y-%m-%d %H:%M:%S"
TRAIN_START = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) (\S+) start: modal run")
TRAIN_DONE = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) (\S+) (OK|FAILED|client exit)")
TRAIN_PROG = re.compile(r"epoch (\d+): (\d+)/(\d+) files")
TRAIN_SUM = re.compile(r"epoch (\d+)/(\d+) \([\d.]+ s\): type ([\d.]+)")
# run on hostb: the clock, chain.log, then for the 2 newest client logs: its mtime, its --epochs (from the run log's
# first line) and its last 60 epoch lines. Single quotes only: the command goes through Windows' argument quoting.
TRAIN_CMD = (r"cd /scratch/user/bc6v/v10run || exit 1; echo @@now $(date '+%Y-%m-%d %H:%M:%S') $(date +%s); "
             r"tail -n 400 chain.log; "
             r"for f in $(ls -t *.client.log 2>/dev/null | head -n 2); do n=${f%.client.log}; "
             r"echo @@client $n $(stat -c %Y $f); grep -o -m1 -e '--epochs [0-9]*' $n.run.log 2>/dev/null; "
             r"tail -c 20000 $f | tr '\r' '\n' | grep -E 'epoch [0-9]+' | tail -n 60; done")


def _el(s: float) -> str:
    s = int(max(0, s))
    if s < 60:
        return f"{s}s"
    m, s = divmod(s, 60)
    if m < 60:
        return f"{m}m {s}s"
    h, m = divmod(m, 60)
    return f"{h}h {m}m"


def train_text(out: str) -> list[str]:
    """The [MODAL] text(s) from TRAIN_CMD's output: one per running training, else the idle line. Raises ValueError
    when the output has no chain.log (the caller keeps the last good look or the app list's line)."""
    now_s, now_epoch, chain, clients, cur = None, 0.0, [], {}, None
    for ln in out.splitlines():
        if ln.startswith("@@now "):
            p = ln.split()
            now_s, now_epoch = f"{p[1]} {p[2]}", float(p[3])
        elif ln.startswith("@@client "):
            _, cname, mt = ln.split()
            cur = clients[cname] = {"mtime": float(mt), "epochs": None, "lines": []}
        elif cur is None:
            chain.append(ln.rstrip())
        elif ln.startswith("--epochs "):
            cur["epochs"] = int(ln.split()[1])
        else:
            cur["lines"].append(ln.rstrip())
    if now_s is None or not chain:
        raise ValueError("no chain.log in the output")
    now = datetime.strptime(now_s, TRAIN_TS)
    running, done = {}, None                       # name -> its start time; the last OK/FAILED line
    for ln in chain:
        m = TRAIN_START.match(ln)
        if m:
            running[m.group(2)] = m.group(1)
            continue
        m = TRAIN_DONE.match(ln)
        if m:
            running.pop(m.group(2), None)
            if m.group(3) != "client exit":
                done = (m.group(2), m.group(3), m.group(1))
    if not running:
        if done is None:
            return ["idle"]
        return [f"idle (last: {done[0]} {done[1]} at {done[2][11:16]})"]
    texts = []
    for name, start in sorted(running.items(), key=lambda kv: kv[1]):
        c = clients.get(name)
        el = (now - datetime.strptime(start, TRAIN_TS)).total_seconds()
        epochs = c["epochs"] if c else None
        last, typ = None, None
        for ln in (c["lines"] if c else []):
            s = TRAIN_SUM.search(ln)
            if s:
                last, typ = ("sum", int(s.group(1)), int(s.group(2))), s.group(3)
                epochs = epochs or last[2]
                continue
            p = TRAIN_PROG.search(ln)
            if p:
                last = ("prog", int(p.group(1)), int(p.group(2)), int(p.group(3)))
        of = f"/{epochs}" if epochs else ""
        if c is None:
            seg = "no client log yet"
        elif last is None:
            seg = "starting"
        elif last[0] == "prog":
            seg = f"epoch {last[1]}{of} · {last[2]}/{last[3]} files"
        elif epochs and last[1] >= epochs:
            seg = f"epoch {epochs}{of} · finishing"
        else:
            seg = f"epoch {last[1] + 1}{of} · starting"
        parts = [name, seg, f"{_el(el)} in"]
        if typ is not None:
            parts.append(f"last held-out type {typ}")
        if c and now_epoch - c["mtime"] > TRAIN_STALE:
            parts.append(f"no log write for {_el(now_epoch - c['mtime'])}")
        texts.append(" · ".join(parts))
    return texts


def train_fetch() -> list[str]:
    """One ssh call to hostb (read only), then train_text on its output. Raises on failure."""
    r = subprocess.run([SSH, "-x", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", TRAIN_HOST, TRAIN_CMD],
                       capture_output=True, timeout=TRAIN_TIMEOUT, stdin=subprocess.DEVNULL, creationflags=NO_WINDOW)
    if not r.stdout:
        raise RuntimeError(f"ssh exit {r.returncode}: {r.stderr.decode('utf-8', 'replace').strip()[:200]}")
    return train_text(r.stdout.decode("utf-8", "replace"))


# 3 Nov ("i dont see progress for it?" — a run launched from the PC has no chain.log on hostb): the newest
# run folder on the volume and its run.log (the container commits it every 5 min). Read only, 2 modal calls.
VOL = "warroom-data"


def vol_text(log: str, name: str, mtime: float, now: float) -> str:
    """The [MODAL] text of a run from its run.log: the last '$ ' block only (run.log is appended across launches)."""
    lines = log.replace("\r", "\n").splitlines()
    k = max((i for i, ln in enumerate(lines) if ln.startswith("$ ")), default=0)
    lines = lines[k:]
    m = re.search(r"--epochs (\d+)", lines[0]) if lines else None
    epochs = int(m.group(1)) if m else None
    last, typ, err = None, None, None
    pass_s, pts = [], []             # whole-pass seconds (training + eval); (files, s into the pass) of the current pass
    for ln in lines:
        if ln.startswith("Traceback"):
            err = "crashed"
        elif err and re.match(r"^\w+(Error|Exception)", ln):
            err = ln.strip()[:80]
        s = TRAIN_SUM.search(ln)
        if s:
            last, typ, err = ("sum", int(s.group(1)), int(s.group(2))), s.group(3), None
            epochs = epochs or last[2]
            d = re.search(r"\(([\d.]+) s\)", ln)
            if d:
                pass_s.append(float(d.group(1)))
            pts = []
            continue
        p = TRAIN_PROG.search(ln)
        if p:
            if last and last[0] == "prog" and int(p.group(1)) != last[1]:
                pts = []
            last, err = ("prog", int(p.group(1)), int(p.group(2)), int(p.group(3))), None
            t = re.search(r", (\d+) s\b", ln)
            if t:
                pts.append((int(p.group(2)), int(t.group(1))))
    # ETA from measured speed only: whole passes once one is done, else the files rate within this pass
    eta = None
    if epochs and last and last[0] == "prog" and len(pts) >= 2 and pts[-1][1] > pts[0][1]:
        rate = (pts[-1][0] - pts[0][0]) / (pts[-1][1] - pts[0][1])          # files/s
        left_now = (last[3] - last[2]) / rate
        per_pass = sum(pass_s) / len(pass_s) if pass_s else last[3] / rate
        eta = left_now + (epochs - last[1]) * per_pass
    elif epochs and last and last[0] == "sum" and pass_s:
        eta = (epochs - last[1]) * sum(pass_s) / len(pass_s)
    # the same look as the local training row (render_job): 'training X, pass 2/8 3,922/27,120 files [██░░] 14%  ETA 3h05m'
    head = f"training {name}"
    if err:
        return f"{head}  ⚠ {err}"
    if last is None:
        return f"{head}  loading data"
    total = last[3] if last[0] == "prog" else None
    if last[0] == "prog" and epochs:
        done = (last[1] - 1) * total + last[2]
        f = done / (epochs * total)
        n = int(round(f * BAR))
        line = (f"{head}, pass {last[1]}/{epochs} {done:,}/{epochs * total:,} files "
                f"[{'█' * n}{'░' * (BAR - n)}] {int(f * 100):>3}%")
    else:
        line = f"{head}, pass {last[1]}" + (f"/{epochs}" if epochs else "") + " done, evaluating"
    tail = []
    if typ is not None:
        tail.append(f"held-out type {typ}")
    if eta is not None:
        tail.append(f"ETA {fmt_short(eta)}")
    # stalled: the same progress for 10 min (the live log has no clocks: the viewer remembers when it last moved)
    key = (name, last)
    seen = _VOL_MOVED.get(name)
    if seen is None or seen[0] != key:
        _VOL_MOVED[name] = (key, now)
    elif now - seen[1] > 600:
        tail.append(f"⚠ no progress for {_el(now - seen[1])}")
    return line + ("  " + " · ".join(tail) if tail else "")


_VOL_MOVED: dict = {}


def app_log(app_id: str) -> str:
    """The app's live stdout so far: `modal app logs` streams forever, so it is cut after 20 s and what came is kept."""
    try:
        r = subprocess.run([MODAL, "app", "logs", app_id], capture_output=True, timeout=20, stdin=subprocess.DEVNULL,
                           env=dict(os.environ, PYTHONIOENCODING="utf-8"), creationflags=NO_WINDOW)
        out = r.stdout
    except subprocess.TimeoutExpired as e:
        out = e.stdout or b""
    return out.decode("utf-8", "replace")


def vol_fetch(app_id: str | None = None) -> list[str]:
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    r = subprocess.run([MODAL, "volume", "ls", VOL, "/runs", "--json"], capture_output=True, timeout=60, env=env,
                       stdin=subprocess.DEVNULL, creationflags=NO_WINDOW)
    runs = [d for d in json.loads(r.stdout.decode("utf-8", "replace") or "[]") if d.get("type") == "dir"]
    if not runs:
        raise ValueError("no runs on the volume")
    newest = max(runs, key=lambda d: d.get("created_modified", ""))
    name = newest["filename"].split("/")[-1]
    r = subprocess.run([MODAL, "volume", "ls", VOL, f"/runs/{name}", "--json"], capture_output=True, timeout=60,
                       env=env, stdin=subprocess.DEVNULL, creationflags=NO_WINDOW)
    files = {d["filename"].split("/")[-1]: d for d in json.loads(r.stdout.decode("utf-8", "replace") or "[]")}
    if "run.log" not in files:
        return [f"{name} · no run.log yet"]
    mt = datetime.fromisoformat(files["run.log"]["created_modified"]).timestamp()
    tmp = os.path.join(os.environ.get("TEMP", "."), "warroom_modal_run.log")
    subprocess.run([MODAL, "volume", "get", "--force", VOL, f"/runs/{name}/run.log", tmp], capture_output=True,
                   timeout=90, env=env, stdin=subprocess.DEVNULL, creationflags=NO_WINDOW)
    with open(tmp, encoding="utf-8", errors="replace") as f:
        text = f.read()
    if app_id:                       # live lines after the volume's copy (the parser keeps the last of each kind)
        live = app_log(app_id)
        if live.strip():
            text, mt = text + "\n" + live, time.time()
    return [vol_text(text, name, mt, time.time())]


def modal_lines(now: float) -> list[str]:
    tr = STATE.get("train")
    if tr and now - tr["t"] < 5 * MODAL_EVERY and not (tr["lines"] and tr["lines"][0].startswith("idle")):
        return tr["lines"]
    vl = STATE.get("vol")
    if vl and now - vl["t"] < 5 * MODAL_EVERY:
        return vl["lines"]
    if tr and now - tr["t"] < 5 * MODAL_EVERY:
        return tr["lines"]
    st = STATE["modal"]
    if not st:
        return []
    if st.get("fail") and now - st["t"] > 5 * MODAL_EVERY:
        return [f"no answer since {hhmm(st['fail'])}"]
    out = []
    for a in st["apps"]:
        g = {str(k).lower(): v for k, v in a.items()} if isinstance(a, dict) else {}
        state, tasks = str(g.get("state", "")).lower(), g.get("tasks", 0)
        tasks = int(tasks) if str(tasks).isdigit() else 0
        if tasks > 0 or state not in ("", "stopped", "stopping", "deployed", "disabled"):
            what = g.get("description") or g.get("name") or g.get("app id") or "?"
            out.append(f"{what}: {state or 'running'}, {n_of(tasks, 'container')}")
    return out


# ------------------------------------------------------------------------------------------------------------- alarms
# 1 Nov (the learner crashed at 21:22, out of memory, and nothing showed it for 13 min): the alarms come first
# in progress.txt, one '⚠' line each while active, and each raise and clear is one line in C:\WarRoomBot\alerts.log.
ALERTS_LOG = r"C:\WarRoomBot\alerts.log"
LEARNER_DIR = r"C:\WarRoomBot\gpu_run_k3"
PC_ERR = os.path.join(LEARNER_DIR, "pc_side.err")
LEARNER_STALE = 600.0             # s: no progress.json write for this long, and the learner is down
ERR_FOR = 600.0                   # s a crash line in pc_side.err stays an alarm
IDLE_FOR = 300.0                  # s a resource sits unused before its alarm
STALL_FOR = 300.0                 # s a batch sits with no game finished, at most one game running, before its alarm
RAM_MAX = 90.0                    # % of the PC's RAM in use
COMMIT_FREE_MIN = 3.0             # GB of the PC's commit limit still free (4 Nov: the margin a training job needs, see train_local.py)
COMMIT_CLEAR_GB = 0.5             # GB more free than COMMIT_FREE_MIN before the PC-COMMIT alarm clears
HOST_RAM_MAX = 85.0               # % of a host's RAM in use (A4 on hosta and hostb)
ORPHAN_FOR = 120.0                # s a spawn child of a dead parent stays alive before its alarm (A6)
LOCK = r"C:\WarRoomBot\progress.lock"     # held for the process's life: a second copy exits at once
_HELD: list = []                  # the lock's file descriptor
HOLD_FOR = 30.0                   # s a threshold alarm must stay over its limit before it is raised (hysteresis)
CLEAR_BELOW = 5.0                 # points under its limit a threshold alarm must fall before it clears
_HYST: dict = {}                  # alarm code -> {"since": when it went over, "on": raised}
ALERTS: dict = {}                 # code -> text: the alarms active now
CUR: dict = {}                    # code -> text: the alarms this frame's checks found
IDLE_STATE = r"C:\WarRoomBot\progress_idle.json"      # A3's idle clocks survive a restart of this daemon (1 Nov: two restarts
                                                      # within 5 min reset them and hostb sat idle with no alarm)
try:
    with open(IDLE_STATE, encoding="utf-8") as _f:
        _IDLE: dict = {k: float(v) for k, v in json.load(_f).items()}   # key -> when its resource went idle
except (OSError, ValueError, AttributeError):
    _IDLE = {}
_BATCH: dict = {}                 # key -> {"done", "done_t", "low_t", "seen"}
_ERR: dict = {"off": None, "last": "", "t": 0.0}     # pc_side.err: the byte it was read to, its last error line and when


def hms(t: float) -> str:
    return time.strftime("%H:%M:%S", time.localtime(t))


def last_err(path: str) -> str:
    """The last line with an error in it, from the log's last 16 KB ('' when none)."""
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 16384))
            lines = f.read().decode("utf-8", "replace").splitlines()
    except OSError:
        return ""
    hits = [ln.strip() for ln in lines if re.search(r"Traceback|Error", ln)]
    return hits[-1][:200] if hits else ""


def learner_alarm(now: float, running: bool | None, prog_mt: float | None, err_path: str) -> str | None:
    """A1: the learner is down when no pc_side_k.py process runs (running False; None: not known, no alarm for that) or
    its progress.json was not written for LEARNER_STALE s."""
    if os.path.exists(r"C:\WarRoomBot\RL_PAUSED"):  # RL paused on purpose (e.g. an imitation retrain): no learner alarm
        return None
    stale = prog_mt is None or now - prog_mt > LEARNER_STALE
    if running is not False and not stale:
        return None
    why = []
    if running is False:
        why.append("no pc_side_k.py process")
    if stale:
        why.append("no progress.json" if prog_mt is None else f"progress.json last written {hms(prog_mt)}")
    err = last_err(err_path)
    return f"LEARNER DOWN since {hhmm(prog_mt or now)} ({'; '.join(why)}{f'; pc_side.err: {err}' if err else ''})"


def crash_alarm(now: float, path: str | None = None) -> str | None:
    """A2: a line with Traceback or Error that pc_side.err gained since the last look (the first look only marks where the
    file ends, so an old crash is A1's). It stays an alarm for ERR_FOR s, with the file's last such line."""
    path = path or PC_ERR
    try:
        size = os.path.getsize(path)
    except OSError:
        return None
    if _ERR["off"] is None:
        _ERR["off"] = size
    if size < _ERR["off"]:                        # the file was started again
        _ERR["off"] = 0
    if size > _ERR["off"]:
        with open(path, "rb") as f:
            f.seek(_ERR["off"])
            data = f.read(size - _ERR["off"])
        _ERR["off"] = size
        for ln in data.decode("utf-8", "replace").splitlines():
            if re.search(r"Traceback|Error", ln):
                _ERR["last"], _ERR["t"] = ln.strip()[:200], now
    if _ERR["last"] and now - _ERR["t"] < ERR_FOR:
        return f"CRASH pc_side.err {hhmm(_ERR['t'])}: {_ERR['last']}"
    return None


def hyst(code: str, now: float, over: bool, under: bool) -> bool:
    """Hysteresis for a threshold alarm: raised once it has been over its limit for HOLD_FOR s, and cleared only when
    it is under (its limit less CLEAR_BELOW). True while the alarm is raised."""
    st = _HYST.setdefault(code, {"since": None, "on": False})
    if st["on"]:
        if under:
            st["on"], st["since"] = False, None
    elif over:
        if st["since"] is None:
            st["since"] = now
        if now - st["since"] >= HOLD_FOR:
            st["on"] = True
    else:
        st["since"] = None
    return st["on"]


def ram_alarm(pct: float, now: float) -> str | None:
    """A4: the PC's RAM above RAM_MAX (raised after HOLD_FOR s, cleared below RAM_MAX - CLEAR_BELOW)."""
    on = hyst("PC-RAM", now, pct > RAM_MAX, pct < RAM_MAX - CLEAR_BELOW)
    return f"PC RAM {pct:.0f}% used (over {RAM_MAX:.0f}%)" if on else None


class _MemStatus(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def commit_info() -> tuple[float, float, float] | None:
    """(commit charge GB, commit limit GB, % used): Windows' commit. Its limit and free part are the same counters as
    Win32_OperatingSystem's TotalVirtualMemorySize and FreeVirtualMemory (GlobalMemoryStatusEx's page file fields),
    read directly so no WMI query runs every 3 s. None when it cannot be read."""
    try:
        st = _MemStatus()
        st.dwLength = ctypes.sizeof(_MemStatus)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return None
    except Exception:
        return None
    limit = st.ullTotalPageFile
    used = limit - st.ullAvailPageFile
    return used / 2**30, limit / 2**30, (100.0 * used / limit if limit else 0.0)


def top_private(n: int = 3) -> list[str]:
    """The n processes with the most private bytes (commit), as 'name pid X.X GB'. Empty when psutil is missing."""
    if psutil is None:
        return []
    rows = []
    for p in psutil.process_iter(["name"]):
        try:
            rows.append((p.memory_info().private, p.pid, p.info["name"] or "?"))
        except psutil.Error:
            continue                                      # gone, or access denied (system processes)
    rows.sort(reverse=True)
    return [f"{name} {pid} {b / 2**30:.1f} GB" for b, pid, name in rows[:n]]


def commit_alarm(ci: tuple[float, float, float] | None, now: float) -> str | None:
    """A4 (4 Nov: margin rule): the PC's free commit (limit less used) under COMMIT_FREE_MIN GB. Training jobs need
    their measured max jump plus 1 GB free (tools/train_local.py). Raised after HOLD_FOR s under, cleared once free is
    COMMIT_FREE_MIN + COMMIT_CLEAR_GB or more. The text names the top 3 processes by private bytes."""
    if ci is None:
        return None
    free = ci[1] - ci[0]
    on = hyst("PC-COMMIT", now, free < COMMIT_FREE_MIN, free >= COMMIT_FREE_MIN + COMMIT_CLEAR_GB)
    if not on:
        return None
    top = "; ".join(top_private(3)) or "no process list"
    return (f"PC COMMIT free {free:.1f} GB (used {ci[0]:.1f} / limit {ci[1]:.0f} GB, under {COMMIT_FREE_MIN:.0f} GB free); "
            f"top private: {top}")


def host_ram_alarm(host: str, now: float) -> str | None:
    """A4 for a host: its RAM used (MemTotal less MemAvailable, the 'available' column of free) above HOST_RAM_MAX,
    from a look at most 2 REMOTE_EVERY old."""
    st = REMOTE.get(host)
    s = st["snap"] if st else None
    code = f"RAM-{host_name(host).upper()}"
    if not s or now - st["ok"] > 2 * REMOTE_EVERY or len(s["mem"]) != 2 or not s["mem"][0]:
        _HYST.pop(code, None)                             # no recent look: not known, so not raised
        return None
    tot, av = s["mem"][0], s["mem"][1]
    pct = 100.0 * (tot - av) / tot
    if not hyst(code, now, pct > HOST_RAM_MAX, pct < HOST_RAM_MAX - CLEAR_BELOW):
        return None
    return (f"{host_name(host).upper()} RAM {(tot - av) / 2**20:.1f} / {tot / 2**20:.0f} GB ({pct:.0f}%, "
            f"over {HOST_RAM_MAX:.0f}%)")


ORPHAN_SKIP = ("browser-use", "claude-account-tracker")      # not multiprocessing children; never judged


def find_orphans(now: float, cands: list, alive: dict) -> list:
    """A6's orphans. cands: (pid, parent pid, start, command line, private bytes) of every python process whose command
    line has multiprocessing; alive: pid -> start of every process now. An orphan's parent is gone, or its PID now
    belongs to a process started after the child (the PID was reused); it is alive over ORPHAN_FOR s. Each is
    {pid, ppid, gb, age}. Only alarmed: nothing is killed."""
    out = []
    for pid, ppid, ct, args, private in cands:
        if "multiprocessing" not in args or any(x in args.lower() for x in ORPHAN_SKIP):
            continue
        pct = alive.get(ppid)
        if pct is not None and pct <= ct:
            continue                                      # its parent is alive and started before it
        if now - ct > ORPHAN_FOR:
            out.append({"pid": pid, "ppid": ppid, "gb": private / 2**30, "age": now - ct})
    return out


def orphan_alarm(orphans: list) -> str | None:
    """A6: the spawn children whose parent is dead, their PIDs and total private GB."""
    if not orphans:
        return None
    gb = sum(o["gb"] for o in orphans)
    pids = ", ".join(str(o["pid"]) for o in orphans[:20]) + (" ..." if len(orphans) > 20 else "")
    n = len(orphans)
    return (f"ORPHANS {n} multiprocessing {'process' if n == 1 else 'processes'} whose parent is dead, alive over "
            f"{ORPHAN_FOR:.0f} s, {gb:.1f} GB private: PIDs {pids}")


def idle_since(now: float, key: str, cond: bool) -> float | None:
    """When a resource that has been unused for IDLE_FOR s (cond held all that time) went idle; None otherwise."""
    before = dict(_IDLE)
    if not cond:
        _IDLE.pop(key, None)
        since = None
    else:
        since = _IDLE.setdefault(key, now)
    if _IDLE != before:
        try:
            with open(IDLE_STATE + ".tmp", "w", encoding="utf-8") as f:
                json.dump(_IDLE, f)
            os.replace(IDLE_STATE + ".tmp", IDLE_STATE)
        except OSError:
            log(f"cannot write {IDLE_STATE}")
    return since if since is not None and now - since >= IDLE_FOR else None


def stall_for(now: float, key: str, done: int, total: int, running: int) -> float | None:
    """A5: how long (s) a batch has been stalled, when its done count has not risen for STALL_FOR s and at most one of
    its games has run for STALL_FOR s; None otherwise."""
    b = _BATCH.get(key)
    if b is None or done < b["done"]:
        b = _BATCH[key] = {"done": done, "done_t": now, "low_t": None, "seen": now}
    elif done > b["done"]:
        b["done"], b["done_t"] = done, now
    b["seen"] = now
    if running <= 1 and done < total:
        if b["low_t"] is None:
            b["low_t"] = now
    else:
        b["low_t"] = None
    if b["low_t"] is None:
        return None
    stalled = min(now - b["done_t"], now - b["low_t"])
    return stalled if stalled >= STALL_FOR else None


def update_alerts(now: float, cur: dict, path: str | None = None) -> None:
    """Raises the alarms new in cur and clears those that left it, one alerts.log line each; the shown text follows cur."""
    path = path or ALERTS_LOG
    lines = []
    for code, text in cur.items():
        if code not in ALERTS:
            lines.append(f"{hms(now)} RAISE {code} {text}")
        ALERTS[code] = text
    for code in [c for c in ALERTS if c not in cur]:
        lines.append(f"{hms(now)} CLEAR {code} (was: {ALERTS.pop(code)})")
    if lines:
        try:
            with open(path, "a", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
        except OSError:
            log(f"cannot write {path}")


def close_stale_alerts(now: float, path: str | None = None) -> None:
    """(2 Nov) A restart empties ALERTS, so a RAISE with no CLEAR in alerts.log would stay open for good. At start, every code
    whose last line is a RAISE gets a CLEAR line ('daemon restarted'); one still true is raised again by the first frame."""
    path = path or ALERTS_LOG
    last = {}
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for ln in f:
                m = re.match(r"\S+ (RAISE|CLEAR) (\S+)", ln)
                if m:
                    last[m.group(2)] = m.group(1)
    except OSError:
        return
    lines = [f"{hms(now)} CLEAR {c} (was open when the monitor restarted; raised again if still true)"
             for c, k in last.items() if k == "RAISE"]
    if lines:
        with open(path, "a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")


def kill_orphans(now: float, orphans: list, path: str | None = None) -> list:
    """A6 (user's rule, 1 Nov: ghost processes must never exist): kill each orphan by its exact PID, after checking again
    right before the kill that it is the same process (python, a multiprocessing spawn child, parent gone or started
    after it). A dead parent means the child can never do useful work. Returns the orphans that are still alive."""
    if psutil is None:
        return list(orphans)
    left, lines = [], []
    for o in orphans:
        try:
            p = psutil.Process(o["pid"])
            args = " ".join(p.cmdline())
            ok = (p.name().lower() in ("python.exe", "pythonw.exe") and "spawn_main" in args
                  and not any(x in args.lower() for x in ORPHAN_SKIP))
            try:
                par = psutil.Process(p.ppid())
                ok = ok and par.create_time() > p.create_time()      # the PID was reused by a newer process
            except psutil.NoSuchProcess:
                pass                                                   # the parent is gone
            if not ok:
                left.append(o)
                continue
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(o["pid"])], capture_output=True, timeout=20)
            lines.append(f"{hms(now)} KILL A6 pid={o['pid']} {o['gb']:.2f} GB private (parent {o['ppid']} dead)")
        except psutil.NoSuchProcess:
            continue
        except Exception as e:                                         # never let a kill break the monitor
            log(f"A6 kill {o['pid']}: {e}")
            left.append(o)
    if lines:
        try:
            with open(path or ALERTS_LOG, "a", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
        except OSError:
            log("cannot write alerts.log")
    return left


def pc_alarms(now: float, procs: dict, orphans: list = ()) -> None:
    """A1, A2, A4, A6 and the PC GPU's part of A3, into CUR."""
    orphans = kill_orphans(now, list(orphans))
    running = None if psutil is None else any("pc_side_k.py" in " ".join(v[2]) for v in procs.values())
    pj = os.path.join(LEARNER_DIR, "progress.json")
    prog_mt = os.path.getmtime(pj) if os.path.exists(pj) else None
    what, roll = "", None
    if prog_mt is not None:
        try:
            with open(pj, encoding="utf-8") as fh:
                pdat = json.load(fh)
            what = str(pdat.get("what", ""))
            roll = pdat.get("roll") if isinstance(pdat.get("roll"), dict) else None
        except (OSError, ValueError):
            pass                                     # (being written: the next look reads it)
    play = any(w in what.lower() for w in ("playing", "pulling"))
    # rolling actors (remote10): the learner collects games while it waits for 22 per level, and a low GPU is expected
    # then. Only when the finished games are all there (have >= need) and it still does not learn is the GPU idle a fault.
    collecting, ready = False, False
    if roll is not None and what.lower().startswith("waiting for games"):
        have, need = roll.get("have") or {}, roll.get("need") or {}
        ready = bool(need) and all(int(have.get(L, 0)) >= int(q) for L, q in need.items())
        collecting = not ready
    for code, text in (("LEARNER-DOWN", learner_alarm(now, running, prog_mt, PC_ERR)),
                       ("CRASH", crash_alarm(now)),
                       ("PC-RAM", ram_alarm(psutil.virtual_memory().percent, now) if psutil is not None else None),
                       ("PC-COMMIT", commit_alarm(commit_info(), now)),
                       ("ORPHANS", orphan_alarm(list(orphans)))):
        if text:
            CUR[code] = text
    g = STATE["gpu"]
    gu = g["gpus"][0][0] if g and g["gpus"] and now - g["t"] < 30 else None
    if ready:
        since = idle_since(now, "PC-GPU", gu is not None and gu < 10)
        why = "the learner has its games and is not learning"
    else:
        since = idle_since(now, "PC-GPU", gu is not None and gu < 10 and not play and not collecting)
        why = "the learner is not in a play phase"
    if since is not None:
        CUR["IDLE-PC-GPU"] = f"IDLE PC GPU {gu:.0f}% for {fmt(now - since)} ({why})"


def host_idle(now: float, host: str) -> None:
    """A3 for a host: our jobs below 2 cores, for IDLE_FOR s (no look that is recent: not idle, nothing to measure).
    Also A4 for the host's RAM."""
    ram = host_ram_alarm(host, now)
    if ram:
        CUR[f"RAM-{host_name(host).upper()}"] = ram
    st = REMOTE.get(host)
    s = st["snap"] if st else None
    if not s or now - st["ok"] > REMOTE_KEEP:
        idle_since(now, host, False)
        return
    c = s["tot"]["cores"]
    since = idle_since(now, host, c is not None and c < 2)
    if since is not None:
        name = host_name(host).upper()
        CUR[f"IDLE-{name}"] = f"IDLE {name} our jobs {c:.1f} cores (under 2) for {fmt(now - since)}"


def assemble(alarms: list, mach: list, modal: list, js: list) -> str:
    """progress.txt's text, at most MAX_LINES lines: the alarms (ALARM_LINES at most; the last one ends with '+N more'),
    a line a machine (mach: (label, text)), the modal line, then the jobs, merged, and folded into a '+N more' line
    when they do not fit."""
    idle = {}                                         # idle alarms go on their machine's own line, not an alarm line
    for a in alarms:
        m = re.match(r"IDLE (\S+)( GPU)? .* for (.+?)(?: \(.*\))?$", a)
        if m:
            dur = re.sub(r" \d+s$", "", m.group(3))
            idle[m.group(1)] = ("GPU " if m.group(2) else "") + "IDLE " + dur
    if idle:
        alarms = [a for a in alarms if not a.startswith("IDLE ")]
        mach = [(lab, f"⏸ {idle[lab]} · {text}" if lab in idle else text) for lab, text in mach]
    if len(alarms) <= ALARM_LINES:
        head = [f"⚠ {a}" for a in alarms]
    else:
        head = [f"⚠ {a}" for a in alarms[:ALARM_LINES - 1]] + [f"⚠ {alarms[ALARM_LINES - 1]}  +{len(alarms) - ALARM_LINES} more"]
    body = [f"{'[' + lab + ']':<{LABEL_W}}{text}" for lab, text in mach]
    net = [m for m in modal if m.startswith("NET ")]
    modal = [m for m in modal if not m.startswith("NET ")]
    if modal:
        body.append(f"{'[MODAL]':<{LABEL_W}}" + " · ".join(modal))
    if net:
        body.append(f"{'[NET]':<{LABEL_W}}" + net[0][4:])
    js = merge_jobs(js)
    room = MAX_LINES - len(head) - len(body)
    tail = None
    if len(js) > room:                                # the jobs with nothing measured (no bar) are the ones folded
        js = sorted(js, key=lambda j: 0 if j["frac"] is not None else (1 if j.get("line") else 2))   # bars, then the roll lines
        keep = max(0, room - 1)
        more = js[keep:]
        js = js[:keep]
        tail = f"+{len(more)} more: " + " · ".join(" ".join(x for x in (j["title"][:30], j["count"]) if x) for j in more)
    lines = []
    for j in js:
        try:
            lines.append(render_job(j))
        except Exception:
            log(traceback.format_exc())
            lines.append(f"{j.get('title', 'job')} (cannot draw, see {ERR})")
    if tail:
        lines.append(tail[:160])
    return "\n".join((head + body + lines)[:MAX_LINES])


def frame(now: float) -> str:
    CUR.clear()
    mach, joblist = [], []                            # mach: (label, the machine's line)
    recs, names = [], set()
    try:
        tree, procs, games, orphans = scan()
        recs = jobs.live(now, [p[1] for p in procs.values()] if psutil is not None else None)
        names = {r["name"] for r in recs}
        segs, js = pc_part(now, recs, tree, procs, games)
        mach.append(("PC", " · ".join(segs) + f"  ·  {hhmm(now)}"))
        joblist += js
        try:
            pc_alarms(now, procs, orphans)
        except Exception:
            log(f"alarms of this PC: {traceback.format_exc(limit=2)}")
    except Exception:
        log(traceback.format_exc())
        mach.append(("PC", "cannot read this PC, see " + ERR))
    for h in HOSTS:
        try:
            mach.append((host_name(h).upper(), host_machine(h, now)))
            try:
                host_idle(now, h)
            except Exception:
                log(f"alarms of {h}: {traceback.format_exc(limit=2)}")
            joblist += host_jobs(h, now, names)
        except Exception:
            log(traceback.format_exc())
            mach.append((host_name(h).upper(), "cannot draw, see " + ERR))
    modal = []
    try:
        modal = modal_lines(now)
    except Exception:
        log(traceback.format_exc())
    try:
        from bot import netbudget                     # the daily byte budget's line (bot/netbudget.py meter writes it)
        nl = netbudget.net_line()
        if nl:
            modal.append(nl)
    except Exception:
        log(traceback.format_exc())
    try:
        for k in [k for k, b in _BATCH.items() if now - b["seen"] > 120]:
            del _BATCH[k]
        update_alerts(now, CUR)
    except Exception:
        log(traceback.format_exc())
    return assemble([ALERTS[c] for c in sorted(ALERTS)], mach, modal, joblist)


def _replace(path: str, text: str) -> None:
    """Writes path whole: the text goes to path + '.tmp' first, then os.replace swaps it in, so a reader gets the old
    copy or the new one. Windows refuses the swap for an instant while a reader holds the file or the old copy is being
    deleted: retried."""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    for _ in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.1)
    raise PermissionError(f"{path} stayed locked")


def write(text: str) -> None:
    """progress.txt, then the same frame as progress.last.txt. An empty frame is never written: the last good one stays."""
    if not text.strip():
        raise ValueError("empty frame, not written")
    _replace(OUT, text)
    try:
        _replace(LAST, text)
    except OSError:
        log(f"cannot write {LAST}")


def acquire_lock(path: str) -> bool:
    """Takes an exclusive lock on path (msvcrt, one byte) for the life of this process. False when another copy holds
    it. Nothing is written to the file."""
    if msvcrt is None:
        return True
    try:
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    except OSError:
        return False
    try:
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
    except OSError:
        os.close(fd)
        return False
    _HELD.append(fd)
    return True


def main():
    if not acquire_lock(LOCK):
        return                                        # another copy runs: this one exits at once, having written nothing
    try:
        close_stale_alerts(time.time())
    except Exception:
        log(traceback.format_exc())
    for h in HOSTS:
        threading.Thread(target=watch_host, args=(h,), daemon=True).start()
    threading.Thread(target=watch_gpu, daemon=True).start()
    if os.path.exists(MODAL):
        threading.Thread(target=watch_modal, daemon=True).start()
    if psutil is not None:
        psutil.cpu_percent(None)                      # (the first call has nothing to measure against)
    hb_t = 0.0
    t0 = time.time()
    while None in REMOTE.values() and time.time() - t0 < 10:
        time.sleep(0.2)                               # (a restart must not drop the hosts for a frame)
    while True:
        try:
            text = frame(time.time())
        except Exception:
            log(traceback.format_exc())
            text = hhmm(time.time()) + " progress: error, see " + ERR
        try:
            write(text)
        except Exception:
            log(traceback.format_exc())
        try:                                          # util_monitor's heartbeat: MONITOR-DOWN into alerts.log when it stops (tools/util_heartbeat.py)
            if time.time() - hb_t >= 60:
                hb_t = time.time()
                sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
                import util_heartbeat
                util_heartbeat.check()
        except Exception:
            log(traceback.format_exc())
        time.sleep(EVERY)


if __name__ == "__main__":
    main()
