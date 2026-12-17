"""Rolling actors (remote10, 1 Nov; spec: docs/DESIGN_NOTES "rolling actors instead of round barriers").

Round barriers left the slots ~66% busy: the next round started only when all 44 games of this one were in (mean game 1500-1700 s of game time,
the longest at the 2400 s cap). Here every slot starts its next game the moment its game ends, and the learner takes the first 22 finished
games of each level, whenever they finished. The loss math is untouched: the PPO ratio is against the log-probability the game was played with.

HOST side (`python -m bot.online roll`, started by start_roll.sh next to `bot.outbox watch --roll`):
  run_host(a)   N slots; a free slot plays the level furthest below its share of the slots (the share follows each level's mean wall time per game over the last 44 finished games, event "split"; an even split until 6 games per level are in) for ever. A game ends -> the next one starts at once (polled each second)
                with the newest <run>/roll/weights/now_<v>.pt present. Weights are read once per game, at its launch. Per game: weights version v and
                md5, global game index g (seed = engine seed 7000+g, plan rng, start seat g%2 are all from g), level, slot, host.
                <run>/roll/work/g<g>.pkl + g<g>.done.json (the result, written after the pickle) -> the watcher packs them into work/outbox/.
                <run>/roll/events.jsonl: launch / end / fail lines with idle_s (seconds the slot sat empty since its last game's t_done).
                <run>/roll/STOP: no new games, drain, exit 0.  Exit 71: 3 x slots games in a row failed.
                A pause (event "paused") when the outbox holds more than --max-backlog unlearned games (the learner is away; disk).
LEARNER side (bot.online train --roll 1 --gpu-learner --fast-transport):
  RollPool      one pull thread per host (bot.outbox serve --roll over ssh), tapes recorded as games arrive, take() = the first quota games of
                each level by finish time, commit() after last.pt is saved (the learned set lives in last.pt as learned_g), acks the hosts' files,
                weights pushed to both hosts the moment a checkpoint is saved. ckpts/v<v>.pt = the exact bytes pushed (replay check, md5 per version).
"""
from __future__ import annotations

import copy
import hashlib
import json
import multiprocessing as mp
import os
import re
import subprocess
import sys
import threading
import time
import traceback
from collections import Counter

NOW = re.compile(r"^now_(\d+)\.pt$")
STALE_MAX = 6                 # a game played with weights more than this many versions old is "too stale" (logged; > 10% of a batch is an alarm)
STALE_ALARM = 0.10
KEEP_CKPTS = 8                # versions the learner keeps for the replay check with each game's own weights


def read_slot_limit(roll: str) -> int:
    """<roll>/SLOTS (written by the learner's SlotController): the games the runner may keep running. Missing or unreadable: no limit."""
    try:
        with open(os.path.join(roll, "SLOTS"), encoding="utf-8") as f:
            return max(1, int(f.read().strip()))
    except (OSError, ValueError):
        return 1 << 30


def atomic_json(path: str, obj) -> None:
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


_MD5: dict = {}


def md5_file(path: str) -> str:
    st = os.stat(path)
    key = (path, st.st_size, st.st_mtime_ns)
    if key not in _MD5:
        h = hashlib.md5()
        with open(path, "rb") as f:
            for blk in iter(lambda: f.read(1 << 20), b""):
                h.update(blk)
        _MD5[key] = h.hexdigest()
    return _MD5[key]


# ================================================================== host

def newest_weights(wd: str):
    best = None
    for n in os.listdir(wd):
        m = NOW.match(n)                  # a push in progress is now_<v>.pt.part: not matched
        if m and (best is None or int(m.group(1)) > best[0]):
            best = (int(m.group(1)), os.path.join(wd, n))
    return best


def prune_weights(wd: str, keep: int = 4, age: float = 600.0) -> None:
    files = sorted((int(NOW.match(n).group(1)), n) for n in os.listdir(wd) if NOW.match(n))
    for _, n in files[:-keep]:
        p = os.path.join(wd, n)
        try:
            if time.time() - os.path.getmtime(p) > age:      # a game that was just launched may still be loading it
                os.remove(p)
        except OSError:
            pass


def clean_game(work: str, g: int, pkl: bool = True) -> None:
    mine = re.compile(rf"^(g{g}\.(pkl|done\.json)|ol\d+_{g}\..*)$")
    for n in os.listdir(work):
        if mine.match(n) and (pkl or not n.endswith(".pkl")):
            try:
                os.remove(os.path.join(work, n))
            except OSError:
                pass


_LOCK_FD = None


def _child(a, slot: int, lvl: str, g: int, v: int, wpath: str, md5: str, work: str, prefix: str = "") -> None:
    """One game in its own process (forked from the runner's main thread): the same play() as the rounds used."""
    code = 1
    try:
        if _LOCK_FD is not None:
            os.close(_LOCK_FD)      # the runner's lock is the runner's, not the game's: a dead runner must be replaceable while its games live on
        if prefix:
            os.environ["WINEPREFIX"] = prefix      # one Wine server per prefix: at most 88 games each
        from bot import online as O
        a2 = copy.copy(a)
        a2.level, a2.it = lvl, v      # play(): tag ol<v>_<g>, level of this slot only
        t0 = time.time()
        r = O.play((a2, wpath, g, os.path.join(work, f"g{g}.pkl")))
        r.update(g=g, v=v, md5=md5, slot=slot, host=a.host_tag or "i", t_start=t0, t_done=time.time())
        atomic_json(os.path.join(work, f"g{g}.done.json"), r)      # after the pickle: the watcher packs it
        code = 0
    except BaseException:
        traceback.print_exc()
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)


# ------------------------------------------------------------------ slot sizing (measured, not fixed)

def _proc_stat():
    with open("/proc/stat") as f:
        v = [int(x) for x in f.readline().split()[1:]]
    return sum(v) - v[3] - v[4], sum(v)      # busy (all but idle, iowait), total jiffies


def _mine(prefixes: list) -> dict:
    """pid -> (cpu jiffies, rss bytes) of this user's processes whose WINEPREFIX is one of ours: our games, wine and all."""
    keys = [("WINEPREFIX=" + p).encode() + b"\0" for p in prefixes]
    out, page = {}, os.sysconf("SC_PAGE_SIZE")
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open(f"/proc/{d}/environ", "rb") as f:
                env = f.read()
            if not any(k in env for k in keys):
                continue
            with open(f"/proc/{d}/stat", "rb") as f:
                st = f.read().rsplit(b")", 1)[1].split()
            out[int(d)] = (int(st[11]) + int(st[12]), int(st[21]) * page)
        except (OSError, IndexError, ValueError):
            continue
    return out


def measure_host(prefixes: list, window: float = 3.0) -> dict:
    """What the other users leave free on this host, measured over `window` s: cores busy in total minus cores our games use, and the same for memory."""
    tck = os.sysconf("SC_CLK_TCK")
    b0, t0 = _proc_stat()
    m0 = _mine(prefixes)
    time.sleep(window)
    b1, t1 = _proc_stat()
    m1 = _mine(prefixes)
    ncpu = os.cpu_count() or 1
    busy = (b1 - b0) / max(1, t1 - t0) * ncpu
    mine_cpu = sum(max(0, c - m0[p][0]) for p, (c, _) in m1.items() if p in m0) / tck / window
    mem = {}
    with open("/proc/meminfo") as f:
        for ln in f:
            k, v = ln.split(":")
            mem[k] = int(v.split()[0]) * 1024
    mine_rss = sum(r for _, r in m1.values())
    used = mem["MemTotal"] - mem["MemAvailable"]
    return {"ncpu": ncpu, "busy": round(busy, 1), "mine_cpu": round(mine_cpu, 1), "others_cpu": round(max(0.0, busy - mine_cpu), 1),
            "mem_total": mem["MemTotal"], "others_mem": max(0, used - mine_rss), "mine_rss": mine_rss, "mine_procs": len(m1)}


def size_slots(m: dict, a, nlev: int, ceiling: int, n_live: int) -> tuple:
    """Slots to play: core_frac of the cores the others leave free / cores per game, and ram_frac of the RAM the others leave / RSS per game;
    a multiple of the number of levels, at most `ceiling` (at most per_server x prefixes: one Wine server takes at most 88 games)."""
    by_cpu = int(a.core_frac * max(0.0, m["ncpu"] - m["others_cpu"]) / a.cores_per_game)
    rss = a.mb_per_game * 1e6
    if n_live >= 8 and m["mine_rss"] > 0:      # measured per-game RSS beats the default once enough games run
        rss = max(rss * 0.5, m["mine_rss"] / n_live)
    by_ram = int(max(0.0, a.ram_frac * m["mem_total"] - m["others_mem"]) / rss)
    t = min(by_cpu, by_ram, ceiling)
    lo = max(nlev, a.min_slots)
    t = max(lo, t - t % nlev)
    return t, {"by_cpu": by_cpu, "by_ram": by_ram, "rss_mb": round(rss / 1e6)}


def _pid_game_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return b"bot.online" in f.read()
    except (OSError, ValueError):
        return False


def run_host(a) -> int:
    roll = os.path.join(a.run, "roll")
    wd = getattr(a, "weights_dir", None) or os.path.join(roll, "weights")
    work = os.path.join(roll, "work")
    out = os.path.join(work, "outbox")
    for d in (wd, work, out):
        os.makedirs(d, exist_ok=True)
    levels = a.level.split(",")
    N = a.slots
    if N <= 0 or N % len(levels):
        sys.exit(f"--slots {N} must be a positive multiple of the number of levels ({len(levels)}): every level gets the same number of slots")
    global _LOCK_FD
    import fcntl
    _LOCK_FD = os.open(os.path.join(roll, "runner.lock"), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(_LOCK_FD, fcntl.LOCK_EX | fcntl.LOCK_NB)      # one runner per run, whatever the start scripts do (two runners = the same g twice)
    except OSError:
        print("roll: another runner holds roll/runner.lock; adopted, exiting", flush=True)
        return 72
    prefixes = [x for x in (getattr(a, "prefixes", "") or "").split(",") if x]
    per_server = getattr(a, "per_server", 88)
    if prefixes and N > per_server * len(prefixes):
        print(f"roll: --slots {N} > {per_server} x {len(prefixes)} prefixes: ceiling lowered", flush=True)
        N = per_server * len(prefixes) // len(levels) * len(levels)
    if not prefixes and N > per_server:
        print(f"roll: --slots {N} > {per_server} games on one Wine server and no --prefixes: ceiling lowered", flush=True)
        N = per_server // len(levels) * len(levels)
    stop_f, state_f = os.path.join(roll, "STOP"), os.path.join(roll, "next_g.json")
    try:
        with open(state_f, encoding="utf-8") as f:
            st = json.load(f)
    except (OSError, ValueError):
        st = {"next": a.g_base, "cnt": {}}
    ev_f = open(os.path.join(roll, "events.jsonl"), "a", encoding="utf-8")

    def ev(d: dict) -> None:
        ev_f.write(json.dumps({"t": round(time.time(), 2), **d}) + "\n")
        ev_f.flush()

    def alloc(li: int) -> int:
        """A fresh game index. Seat/start is g%2: skip one index when needed so each level alternates seats, whatever finishes when."""
        n, c = st["next"], st["cnt"].get(str(li), 0)
        if n % 2 != c % 2:
            n += 1
        st["next"], st["cnt"][str(li)] = n + 1, c + 1
        atomic_json(state_f, st)      # before the launch: a crash never reuses an index
        return n

    ctx = mp.get_context("fork")
    slots: list = [None] * N
    last_end: list = [None] * N
    backoff = [0.0] * N
    held: dict = {}      # slot -> since when it waits for a reason that is not the runner's (no weights yet, outbox backlog)
    # games that were running when an earlier runner died go on (they are not children of this one): their slots stay taken until they end
    for s in range(N):
        lf = os.path.join(roll, f"live_{s}.json")
        try:
            with open(lf, encoding="utf-8") as f:
                e = json.load(f)
        except (OSError, ValueError):
            continue
        if _pid_game_alive(e["pid"]):
            e["proc"] = None
            slots[s] = e
            ev({"ev": "adopt", "slot": s, "g": e["g"], "v": e["v"], "pid": e["pid"]})
        else:
            os.remove(lf)
            if not os.path.exists(os.path.join(work, f"g{e['g']}.done.json")):
                clean_game(work, e["g"])
    with open(os.path.join(roll, "runner.pid"), "w") as f:
        f.write(str(os.getpid()))
    ev({"ev": "start", "slots": N, "levels": levels, "g_next": st["next"], "pid": os.getpid()})
    fails, n_done, last_prog, last_backlog, backlog, warned = 0, 0, 0.0, 0.0, 0, {}
    target, last_size, sized = N, 0.0, None      # slots played now (<= N), re-measured every --autosize-s when --autosize
    lives = {l: [] for l in levels}      # level -> wall seconds of this host's last 2 x 22 finished games (the split below follows their mean)
    split_last = None

    def level_split(n_slots: int) -> list:
        """Slots per level in proportion to the level's mean wall time per game, so both levels reach their quota together (a slower level gets
        more slots). Fewer than 6 finished games in a level: an even split. Largest-remainder rounding, at least one slot per level."""
        nl = len(levels)
        ms = [sum(lives[l]) / len(lives[l]) if len(lives[l]) >= 6 else None for l in levels]
        if n_slots < nl or any(m is None for m in ms) or sum(ms) <= 0:
            base = [n_slots // nl + (1 if i < n_slots % nl else 0) for i in range(nl)]
            return base
        raw = [n_slots * m / sum(ms) for m in ms]
        out = [max(1, int(r)) for r in raw]
        for i in sorted(range(nl), key=lambda i: raw[i] - int(raw[i]), reverse=True):
            if sum(out) >= n_slots:
                break
            out[i] += 1
        while sum(out) > n_slots:
            out[max(range(nl), key=lambda i: out[i])] -= 1
        return out
    while True:
        now = time.time()
        stopping = os.path.exists(stop_f)
        if getattr(a, "autosize", 0) and not stopping and now - last_size >= (a.autosize_s if sized else 0):
            try:
                m = measure_host(prefixes or [os.environ.get("WINEPREFIX", "")])
                nt, why = size_slots(m, a, len(levels), N, sum(e is not None for e in slots))
                if sized is None or nt != target:
                    ev({"ev": "autosize", "from": target if sized else None, "to": nt, "ceiling": N, **why, **m})
                target, sized = nt, m
            except Exception as e:      # a /proc surprise must not stop the games: keep the last size
                ev({"ev": "autosize_failed", "why": repr(e)[:200]})
            last_size = time.time()
            now = last_size
        cap = a.max_backlog or 4 * target
        for s, e in enumerate(slots):
            if e is None:
                continue
            p = e.get("proc")
            if (p.is_alive() if p is not None else _pid_game_alive(e["pid"])):
                continue
            rc = None
            if p is not None:
                p.join(0)
                rc = p.exitcode
            done_f = os.path.join(work, f"g{e['g']}.done.json")
            rec = None
            try:
                with open(done_f, encoding="utf-8") as f:
                    rec = json.load(f)
            except (OSError, ValueError):
                pass
            t_end = rec["t_done"] if rec else time.time()
            life = t_end - e["t0"]
            slots[s], last_end[s] = None, t_end
            try:
                os.remove(os.path.join(roll, f"live_{s}.json"))
            except OSError:
                pass
            if rec is None:
                clean_game(work, e["g"])      # the watcher never sees a game without a marker
            bad = rec is None or bool(rec.get("no_samples")) or (not rec.get("path") and life < 60)
            if not bad and e["level"] in lives:
                lives[e["level"]].append(life)
                del lives[e["level"]][:-44]
            ev({"ev": "end" if rec is not None else "fail", "slot": s, "g": e["g"], "v": e["v"], "level": e["level"], "rc": rc, "life_s": round(life, 1),
                "won": rec.get("won") if rec else None, "no_samples": rec.get("no_samples") if rec else None, "path": bool(rec and rec.get("path"))})
            if bad:
                fails += 1
                backoff[s] = now + (30.0 if life < 60 else 0.0)
            else:
                fails, n_done = 0, n_done + 1
        if fails >= 3 * N:
            ev({"ev": "exit", "why": f"{fails} games in a row failed"})
            print(f"roll: {fails} games in a row failed: exiting 71", flush=True)
            return 71
        if not stopping:
            if now - last_backlog > 5:
                last_backlog = now
                try:
                    backlog = sum(1 for n in os.listdir(out) if n.endswith(".json"))
                except OSError:
                    backlog = 0
            w = newest_weights(wd)
            eff = min(target, read_slot_limit(roll))      # the learner's slot controller (SlotController): games above it are not started; none is killed
            want = level_split(eff)
            if want != split_last:
                split_last = want
                ev({"ev": "split", "target": target, "eff": eff, "slots": dict(zip(levels, want)), "mean_life_s": {l: (round(sum(v) / len(v), 1) if v else None) for l, v in lives.items()},
                    "n": {l: len(v) for l, v in lives.items()}})
            running = [sum(1 for e in slots if e is not None and e["level"] == l) for l in levels]
            live_now = sum(e is not None for e in slots)
            for s in range(target):
                if slots[s] is not None or now < backoff[s]:
                    continue
                if live_now >= eff:      # enough games run for the learner's rate: this slot rests
                    break
                if w is None or backlog >= cap:
                    for s2 in range(target):
                        if slots[s2] is None:
                            held.setdefault(s2, now)
                    why = "no weights" if w is None else f"backlog {backlog} >= {cap}"
                    if now - warned.get(why[:6], 0) > 60:
                        warned[why[:6]] = now
                        ev({"ev": "paused", "why": why})
                    break
                v, wp = w
                md5 = md5_file(wp)
                li = max(range(len(levels)), key=lambda i: (want[i] - running[i], -i))      # the level furthest below its share of the slots
                running[li] += 1
                live_now += 1
                g = alloc(li)
                proc = ctx.Process(target=_child, args=(a, s, levels[li], g, v, wp, md5, work, prefixes[s // per_server] if prefixes else ""))
                proc.start()
                e = {"proc": proc, "pid": proc.pid, "slot": s, "g": g, "v": v, "md5": md5, "level": levels[li], "t0": time.time()}
                slots[s] = e
                atomic_json(os.path.join(roll, f"live_{s}.json"), {k: x for k, x in e.items() if k != "proc"})
                ev({"ev": "launch", "slot": s, "g": g, "v": v, "md5": md5, "level": levels[li], "pid": proc.pid,
                    "idle_s": None if last_end[s] is None else round(e["t0"] - last_end[s], 2),
                    "held_s": round(e["t0"] - held.pop(s), 2) if s in held else 0.0})      # idle_s - held_s = what the runner itself took
            prune_weights(wd) if int(now) % 30 == 0 else None
        live = sum(e is not None for e in slots)
        if stopping and not live:
            ev({"ev": "exit", "why": "STOP, drained"})
            return 0
        if now - last_prog > 5:
            last_prog = now
            w = newest_weights(wd)
            atomic_json(os.path.join(a.run, "progress.json"), {"iter": w[0] if w else -1, "iters": 0, "done": 0.0, "t": now,
                                                               "what": f"rolling: {live} of {min(target, read_slot_limit(roll))} slots busy, {n_done} finished, weights v{w[0] if w else '-'}",
                                                               "roll": {"slots": target, "slots_limit": read_slot_limit(roll), "ceiling": N, "busy": live, "finished": n_done, "v": w[0] if w else None, "backlog": backlog}})
        time.sleep(1.0)


# ================================================================== learner

def load_played(run: str, v: int):
    """The weights version v as the actors played them (ckpts/v<v>.pt, fp16 back to float: exact), with the md5 of the file, or (None, None)."""
    p = os.path.join(run, "ckpts", f"v{v:04d}.pt")
    if not os.path.exists(p):
        return None, None
    import torch
    sd = torch.load(p, map_location="cpu", weights_only=False)
    back = lambda d: {k: (x.float() if x.dtype == torch.float16 else x) for k, x in d.items()}
    ck = {"cfg": sd["cfg"], "state": back(sd["state"])}
    if "value" in sd:
        ck["value"] = back(sd["value"])
    return ck, md5_file(p)


class HostFeed(threading.Thread):
    """Pulls one host's finished games for ever; reconnects with what it has."""

    def __init__(self, pool, h):
        super().__init__(daemon=True)
        self.pool, self.h, self.proc, self.have = pool, h, None, set()      # have: file names received and not yet deleted on the host
        self.err = None

    def run(self) -> None:
        from bot import transport
        h, pool = self.h, self.pool
        while not pool.halt:
            cmd = (f"cd {h.remote_tree} && PYTHONPATH={h.remote_tree} nice -n 19 {h.remote_python} -m bot.outbox serve --roll --stdin-guard "
                   f"--out {h.remote_run}/roll/work/outbox --poll 2" + (f" --have {','.join(sorted(self.have.copy()))}" if self.have else ""))
            try:
                p = subprocess.Popen(transport.SSH + [h.remote, cmd], stdout=subprocess.PIPE, stdin=subprocess.PIPE)      # stdin stays open: its EOF tells serve that this learner is gone
                self.proc = p
                while not pool.halt:
                    line = p.stdout.readline()
                    if not line:
                        break
                    hd = json.loads(line)
                    data = b""
                    while len(data) < hd["size"]:
                        more = p.stdout.read(hd["size"] - len(data))
                        if not more:
                            break
                        data += more
                    if len(data) != hd["size"] or hashlib.sha256(data).hexdigest() != hd["sha256"]:
                        break                    # cut stream: reconnect and resume with what is complete
                    self._got(hd["name"], data)
            except Exception as e:      # the feed never dies; the learner sees the games stop and says so
                self.err = repr(e)[:200]
                traceback.print_exc()
            finally:
                try:
                    self.proc.kill()
                    self.proc.wait(timeout=10)
                except Exception:
                    pass
            if not pool.halt:
                time.sleep(5)

    def _got(self, name: str, data: bytes) -> None:
        pool = self.pool
        g = int(re.match(r"^g(\d+)\.", name).group(1))
        if name.endswith(".wrp"):
            dst = os.path.join(pool.inc, name)
            with open(dst + ".tmp", "wb") as f:
                f.write(data)
            os.replace(dst + ".tmp", dst)
            self.have.add(name)
        elif name.endswith(".tape.z"):      # the host's tape (checked when it is loaded, bot/transport.py load_tape_or_build)
            with pool.cv:
                gone = g in pool.learned
            self.have.add(name)
            if not gone:
                dst = os.path.join(pool.inc, name)
                with open(dst + ".tmp", "wb") as f:
                    f.write(data)
                os.replace(dst + ".tmp", dst)
                pool.tape_arrived(g)
        else:
            self.have.add(name)
            pool.arrive(self.h, g, json.loads(data))


class SlotController:
    """Matches the games the actors finish per iteration to the games the learner learns (DESIGN_NOTES 3 Nov, "staleness = match actors to the
    learner"; the actor/learner balance of IMPALA, Espeholt et al. 2018). Pure arithmetic on measured values, no I/O.

    Per iteration it is given: n_learned (games learned: taken minus the staleness cap's drops), learn_s (seconds the learner worked on them) and the wall
    seconds of the games taken, per host. The learner's rate is R = n_learned / learn_s games per second (learn_s, not the iteration time: the
    iteration time includes waiting for too few games, which would lock in a low rate). Little's law: a host with `s` busy slots whose games take W_h
    seconds on average finishes s / W_h games per second (the MEAN wall time: the median of a 5-40 min mix under-provisions). The host's capacity is
    cap_h = ceiling_h / W_h. Games are spread over hosts in proportion to capacity, i.e. every host runs the same fraction f = R / sum(cap_h) of its
    ceiling (the slots of the faster hosts count for more because W_h is theirs); slots_h = clamp(round(f * ceiling_h), 1, ceiling_h).

    Smoothing: W_h and f are exponential moving averages with alpha = 2 / (N + 1), N = W / iter_s + 1, measured: a changed slot count shows in the
    finished games only W seconds later, i.e. after W / iter_s iterations (+1 for the iteration in which it is taken), so the average runs over just
    the iterations in which the wall time can be considered stable. No other constant.
    Until every host has finished a game the targets are the ceilings (nothing is held back on a guess)."""

    def __init__(self, ceilings: dict):
        self.ceil = {h: int(c) for h, c in ceilings.items()}
        self.wall: dict = {}        # host -> EMA of the mean wall seconds per game
        self.f = None               # EMA of the fraction of the ceilings that is needed
        self.last: dict = {}

    def update(self, n_learned: int, learn_s: float, iter_s: float, walls: dict, stale_dropped: int = 0, arrivals: int = 0) -> dict:
        """walls: host -> wall seconds of the games taken this iteration. Returns {host: slots}; self.last has the log fields."""
        ws = [w for v in self.wall.values() for w in [v]]
        n_it = (sum(ws) / len(ws)) / iter_s + 1.0 if ws and iter_s > 0 else 1.0
        alpha = 2.0 / (n_it + 1.0)
        for h, v in walls.items():
            v = [x for x in v if x is not None and x > 0]
            if h in self.ceil and v:
                m = sum(v) / len(v)
                self.wall[h] = m if h not in self.wall else self.wall[h] + alpha * (m - self.wall[h])
        info = {"n_learned": int(n_learned), "stale_dropped": int(stale_dropped), "arrivals": int(arrivals), "alpha": round(alpha, 3)}
        if len(self.wall) < len(self.ceil) or n_learned <= 0 or learn_s <= 0:
            tgt = dict(self.ceil) if self.f is None else self._targets()
        else:
            rate = n_learned / learn_s
            cap = sum(self.ceil[h] / self.wall[h] for h in self.ceil)
            f = min(1.0, rate / cap)
            self.f = f if self.f is None else self.f + alpha * (f - self.f)
            tgt = self._targets()
            info["rate"], info["capacity"] = round(rate, 5), round(cap, 5)
        info["wall_mean"] = {h: round(w, 1) for h, w in self.wall.items()}
        info["slots_target"] = dict(tgt)
        self.last = info
        return tgt

    def _targets(self) -> dict:
        return {h: max(1, min(c, int(round(self.f * c)))) for h, c in self.ceil.items()}


class RollPool:
    def __init__(self, a, learner, cfg: dict, it0: int, learned):
        from bot import online as O
        self.a, self.learner, self.cfg, self.it0 = a, learner, cfg, it0
        self.levels = a.level.split(",")
        cnt = Counter(self.levels)
        self.quota = {L: a.envs * c // len(self.levels) for L, c in cnt.items()}
        if any(a.envs * c % len(self.levels) for c in cnt.values()):
            raise SystemExit(f"--envs {a.envs} does not split over the levels {self.levels}")
        self.hosts = [O._host(a, 1, False)]
        self.hosts[0].slots, self.hosts[0].g_base, self.hosts[0].roll_flags = a.slots, a.seed + it0 * a.envs, a.roll_flags
        if getattr(a, "remote2", None):
            h2 = O._host(a, 2, False)
            h2.slots, h2.g_base, h2.roll_flags = a.remote2_slots, self.hosts[0].g_base + 5_000_000, a.remote2_roll_flags
            self.hosts.append(h2)
        # more hosts (hostc, hostd, ...): --roll-hosts <json file>, a list of {"tag","remote","run","play","tree","slots","flags","env","python"}; tags are unique, not "" and not "s"
        specs = []
        if getattr(a, "roll_hosts", ""):
            with open(a.roll_hosts, encoding="utf-8") as f:
                specs = json.load(f)
        seen_tags = {h.host_tag for h in self.hosts}
        for k, sp in enumerate(specs, start=2):
            if sp["tag"] in seen_tags or not sp["tag"]:
                raise SystemExit(f"--roll-hosts: tag {sp['tag']!r} is empty or used twice")
            seen_tags.add(sp["tag"])
            for key in ("run", "play", "tree"):
                if not sp[key].startswith("/"):
                    raise SystemExit(f"--roll-hosts: {sp['tag']} {key} must be a POSIX absolute path")
            hx = O._host(a, 2, False)
            hx.remote, hx.remote_run, hx.remote_play, hx.remote_tree = sp["remote"], sp["run"], sp["play"], sp["tree"]
            hx.remote_python = sp.get("python") or a.remote_python
            hx.host_tag, hx.host_env = sp["tag"], sp.get("env", "")
            hx.slots, hx.g_base, hx.roll_flags = int(sp["slots"]), self.hosts[0].g_base + 5_000_000 * k, sp.get("flags", "")
            self.hosts.append(hx)
        for h in self.hosts:
            if h.slots % len(self.levels):
                raise SystemExit(f"slots per host ({h.slots}) must be a multiple of the number of levels ({len(self.levels)})")
        self.cv = threading.Condition()
        self.learned, self.seen, self.finished, self.dead = set(int(g) for g in learned), set(), [], Counter()
        self.t_prev, self.t_full = time.time(), None      # collect_s / iter_s: from the previous batch's selection (or the start) to the next batch complete / selected
        self.arrived, self.arrived_total = Counter(), Counter()
        self.halt, self.latest, self.pushed = False, None, {}
        self.todel = {h.host_tag: set() for h in self.hosts}
        self.run = a.run
        self.inc, self.ckdir = os.path.join(a.run, "roll_in"), os.path.join(a.run, "ckpts")
        os.makedirs(self.ckdir, exist_ok=True)
        os.makedirs(self.inc, exist_ok=True)
        for n in os.listdir(self.inc):          # everything not learned is pulled again from the hosts (they keep their files until acked)
            os.remove(os.path.join(self.inc, n))
        self.feeds = [HostFeed(self, h) for h in self.hosts]
        self.last_ensure = 0.0
        self.refused: dict = {}      # host_tag -> the FAIL lines of that host's run preflight (its start script refused; its slots stay stopped)
        self.last_refusal_check = 0.0
        self.threads = []
        self.slot_ctl = SlotController({h.host_tag or "i": h.slots for h in self.hosts}) if getattr(a, "slot_control", True) else None
        self.slots_active: dict = {}

    def slot_update(self, it: int, results: list, n_learned: int, learn_s: float, stale_dropped: int) -> dict:
        """After the update of iteration `it`: re-size the slots the hosts may run (--slot-control). Returns the log fields."""
        if self.slot_ctl is None:
            return {}
        walls: dict = {}
        for r in results:
            if r.get("t_done") is not None and r.get("t_start") is not None:
                walls.setdefault(r.get("host"), []).append(float(r["t_done"]) - float(r["t_start"]))
        tgt = self.slot_ctl.update(n_learned, learn_s, getattr(self, "iter_s", 0.0), walls, stale_dropped, len(results))
        by_tag = {(h.host_tag or "i"): h for h in self.hosts}
        for tag, n in tgt.items():
            threading.Thread(target=self._push_slots, args=(by_tag[tag], tag, n), daemon=True).start()
        return {"slot_ctl": {**self.slot_ctl.last, "slots_active": dict(self.slots_active)}}

    def _push_slots(self, h, tag: str, n: int) -> None:
        """roll/SLOTS on the host = the games its runner may keep running (it starts no game above it, kills none); reads back how many run."""
        from bot import transport
        try:
            r = transport._ssh(h, f"printf %s {int(n)} > {h.remote_run}/roll/SLOTS.tmp && mv -f {h.remote_run}/roll/SLOTS.tmp {h.remote_run}/roll/SLOTS; cat {h.remote_run}/progress.json 2>/dev/null", timeout=40)
            d = json.loads(r.stdout.decode("utf-8", "replace").strip() or "{}")
            self.slots_active[tag] = d.get("roll", {}).get("busy")
        except Exception as e:
            print(f"slot control: {tag} SLOTS not written: {repr(e)[:100]}", flush=True)

    # ---- weights
    def publish(self, ck: dict, v: int) -> str:
        """Version v: quantize as the rounds did, keep the exact bytes in ckpts/v<v>.pt, push them to every host. Returns the file's md5."""
        import torch
        from bot import transport
        send, _ = transport.quantize(ck, bool(getattr(self.a, "weights_fp16", 0)))
        p = os.path.join(self.ckdir, f"v{v:04d}.pt")
        keep = False
        if os.path.exists(p):      # the bytes the actors already hold stay the bytes (their md5 is in the games' results)
            try:
                keep = transport.fingerprint(torch.load(p, map_location="cpu", weights_only=False)) == transport.fingerprint(send)
            except Exception:
                keep = False
        if not keep:
            torch.save(send, p + ".tmp")
            os.replace(p + ".tmp", p)
        for n in os.listdir(self.ckdir):
            m = re.match(r"^v(\d+)\.pt$", n)
            if m and int(m.group(1)) < v - KEEP_CKPTS:
                os.remove(os.path.join(self.ckdir, n))
        with self.cv:
            self.latest = v
            self.cv.notify_all()
        print(f"weights v{v} saved ({os.path.getsize(p) / 1e6:.1f} MB, md5 {md5_file(p)[:8]}), pushing to {len(self.hosts)} host(s)", flush=True)
        return md5_file(p)

    def _pusher(self, h) -> None:
        from bot import transport
        while not self.halt:
            with self.cv:
                while not self.halt and (self.latest is None or self.pushed.get(h.host_tag) == self.latest):
                    self.cv.wait(timeout=5)
                v = self.latest
            if self.halt or v is None:
                return
            local, remote = os.path.join(self.ckdir, f"v{v:04d}.pt"), f"{h.remote_run}/roll/weights/now_{v:04d}.pt"
            try:
                t0 = time.time()
                have = transport._ssh(h, f"md5sum {remote} 2>/dev/null | cut -d' ' -f1").stdout.decode().split()
                if have != [md5_file(local)]:
                    transport._push_file(h, local, remote)
                    print(f"v{v} pushed to {h.remote} in {time.time() - t0:.1f}s", flush=True)
                self.pushed[h.host_tag] = v
            except Exception as e:
                print(f"push of v{v} to {h.remote} failed, retrying:", repr(e)[:150], flush=True)
                time.sleep(10)

    # ---- runners
    def ship_code_ref(self) -> None:
        """Run preflight, PC side (3 Nov): the md5 of the PC's bot/*.py tree goes to every host's tree as code_ref.json; the host's start script compares its own
        tree to it before any game. $WARROOM_CODE_REF (made by pc_side_k) or a fresh one in the run dir. The start script FAILS without the file (fail closed)."""
        from bot import preflight as PF, transport
        ref = os.environ.get("WARROOM_CODE_REF") or os.path.join(self.run, "code_ref.json")
        if not os.environ.get("WARROOM_CODE_REF"):
            PF.write_code_ref(PF.HERE, ref)
        for h in self.hosts:
            try:
                transport._push_file(h, ref, f"{h.remote_tree}/code_ref.json")
            except Exception as e:
                print(f"code_ref.json not shipped to {h.remote}: {repr(e)[:150]}", flush=True)

    def check_refusals(self, force: bool = False) -> None:
        """A host whose start script refused (run preflight FAIL, exit 78) leaves <run>/roll/PREFLIGHT_REFUSED. The learner reads it, prints the FAIL lines,
        stops ensure_runners() for that host (its slots stay stopped) and goes on with the others; every host refused = the run stops."""
        from bot import online as O
        if not force and time.time() - self.last_refusal_check < 60:
            return
        self.last_refusal_check = time.time()
        for h in self.hosts:
            tag = h.host_tag
            if tag in self.refused:
                continue
            txt = O.ssh(h, f"cat {h.remote_run}/roll/PREFLIGHT_REFUSED 2>/dev/null", timeout=40).strip()
            if txt:
                self.refused[tag] = txt
                print(f"PREFLIGHT REFUSED on host {h.remote} (tag {tag!r}): its slots are stopped, the other hosts go on\n{txt}", flush=True)
        if len(self.refused) >= len(self.hosts):
            raise RuntimeError("every roll host refused to start (run preflight FAIL): " + " | ".join(f"{t!r}: {x[:300]}" for t, x in self.refused.items()))

    def exe_env(self) -> str:
        """(3 Nov) the play engine follows the policy: a cfg-btn model (v6) reads the engine's live button line, which only e1x sends (start_roll*.sh: WR_EXE;
        the host's preflight checks that exe's name and md5, online.game_env refuses a btn model on any other exe)."""
        from bot import preflight as PF
        return f"WR_EXE={PF.BTN_ENGINE}" if self.cfg.get("btn") else ""

    def ship_tape_model(self) -> None:
        """(3 Nov) the host tape builders (bot.outbox watch --tape-model) record with exactly the learner's --model and pol args: both are shipped to
        <run>/roll/tape_model.pt and tape_pol.json before the runners start, so a host can never build with a hard-coded or stale model (run v6demo:
        outbox.py defaulted to pass_18). The PC still checks every tape's model md5 and pol (transport.load_tape_or_build) and falls back on a mismatch."""
        from bot import transport
        pol = os.path.join(self.run, "tape_pol.json")
        with open(pol, "w", encoding="utf-8") as f:
            json.dump(self.learner.pol_args, f, sort_keys=True)

        def one(h):
            try:
                transport._push_file(h, self.a.model, f"{h.remote_run}/roll/tape_model.pt")
                transport._push_file(h, pol, f"{h.remote_run}/roll/tape_pol.json")
                print(f"tape model {os.path.basename(self.a.model)} (md5 {transport._md5_path(self.a.model)[:8]}) shipped to {h.remote}", flush=True)
            except Exception as e:
                print(f"tape model not shipped to {h.remote}: {repr(e)[:150]} (its watcher builds no tapes; the PC builds them)", flush=True)
        ts = [threading.Thread(target=one, args=(h,), daemon=True) for h in self.hosts]
        for t in ts:
            t.start()
        for t in ts:
            t.join()

    def ensure_runners(self, first: bool = False) -> None:
        from bot import online as O
        for h in self.hosts:
            if h.host_tag in self.refused:
                continue
            wd = f"{h.remote_run}/roll/weights"
            # a weights file newer than what this learner holds (an older last.pt was restored) would be played with: gone
            pre = (f"for f in {wd}/now_*.pt; do [ -e \"$f\" ] || continue; n=$(echo \"$f\" | sed 's/.*now_0*//; s/[.]pt$//'); [ \"${{n:-0}}\" -gt {self.it0} ] && rm -f \"$f\"; done; ") if first else ""
            # the whole start is detached from the ssh session (stdout/stderr to /dev/null), so ssh returns at once instead of at its timeout
            O.ssh(h, f"mkdir -p {wd} && {pre}{{ cd {h.remote_run} && rm -f {h.remote_run}/roll/STOP && {h.host_env} {self.exe_env()} GPU_RUN={h.remote_run} ENVS={h.slots} MINUTES={self.a.minutes} "
                     f"setsid nohup bash {h.remote_play} --level {self.a.level} --hopeless {self.a.hopeless} --g-base {h.g_base} {h.roll_flags} "
                     f">> {h.remote_run}/roll_start.log 2>&1 < /dev/null; }} > /dev/null 2>&1 < /dev/null &", timeout=40)
        self.last_ensure = time.time()

    def start(self, ck: dict) -> None:
        """Version it0 saved and pushed, runners started (or adopted), pull and push threads running."""
        self.publish(ck, self.it0)
        for h in self.hosts:
            t = threading.Thread(target=self._pusher, args=(h,), daemon=True)
            t.start()
            self.threads.append(t)
        # weights are on the way; the runner waits for the first file. A runner that already plays is adopted (its games go on)
        self.ship_code_ref()
        self.ship_tape_model()
        self.ensure_runners(first=True)
        for f in self.feeds:
            f.start()
        t = threading.Thread(target=self._reaper, daemon=True)
        t.start()
        self.threads.append(t)

    # ---- games
    def arrive(self, h, g: int, r: dict) -> None:
        tag = h.host_tag or "i"
        with self.cv:
            if g in self.seen:
                return
            if g in self.learned:
                self.seen.add(g)
                self.todel[h.host_tag].add(g)      # learned in an earlier run, the ack did not get through
                return
            self.seen.add(g)
            r["host"], r["recv_t"] = tag, time.time()
            self.arrived[tag] += 1
            self.arrived_total[tag] += 1
            if not r.get("path") or r.get("no_samples"):      # a failed game: nothing to learn, nothing to wait for
                self.dead[tag] += 1
                self.learned.add(g)
                self.todel[h.host_tag].add(g)
                self.cv.notify_all()
                return
            r["path"] = os.path.join(self.inc, f"g{g}.pkl")      # the tape's key; the pickle itself stays on the host
            r["_wrp"] = os.path.join(self.inc, f"g{g}.wrp")
            r["_tape"] = os.path.join(self.inc, f"g{g}.tape.z")
            r["_h"] = h.host_tag
            self.finished.append(r)
            if self.t_full is None and self._select() is not None:
                self.t_full = time.time()      # the moment the next batch was complete: collect_s
            if os.path.exists(r["_tape"]) and self._room():      # a game without its host tape waits (the host builds the oldest games' tapes); take() builds it here if it is still missing
                self._submit(r)
            self.cv.notify_all()

    def _room(self) -> bool:
        return sum(1 for x in self.finished if x.get("_sub")) < (getattr(self.a, "roll_tape_ahead", 0) or 2 * self.a.envs)

    def tape_arrived(self, g: int) -> None:
        """A host tape came after its game's json: load it now if there is room (the oldest games first, they are the ones the hosts build)."""
        with self.cv:
            for r in sorted(self.finished, key=lambda x: (x["t_done"], x["g"])):
                if r["g"] == g and not r.get("_sub") and self._room():
                    self._submit(r)
                    self.cv.notify_all()
                    return

    def _submit(self, r: dict) -> None:
        """Queue the game's tape in the pool: the host's, checked (format, game, wrp md5, model md5, pol_args, code md5), else built here from the wrp."""
        from bot import gpu_learner as G, transport
        if not hasattr(self, "model_md5"):
            self.model_md5, self.code_md5 = transport._md5_path(self.a.model), transport.tape_code_md5()
        r["_sub"] = True
        tf = r["_tape"] if os.path.exists(r["_tape"]) else None
        G.PRE[r["path"]] = transport._pool(getattr(self.a, "tape_procs", 3)).submit(
            transport.load_tape_or_build, (r["_wrp"], tf, r["path"], r["g"], self.a.model, self.learner.pol_args, self.model_md5, self.code_md5))

    def _select(self, grow: bool = False):
        """The next batch: the quota of each level, oldest first. grow (take()): every finished game up to --roll-batch-max, in the
        quota's level mix, so a learner slower than its actors learns all fresh games in one larger update instead of letting them go
        stale (OpenAI Five, Berner et al. 2019: batch size scaled with the rollout workers; McCandlish et al. 2018: RL's critical
        batch size is large). The staleness cap stays as the guard."""
        by: dict = {}
        for r in self.finished:
            by.setdefault(r.get("level"), []).append(r)
        if any(len(by.get(L, [])) < q for L, q in self.quota.items()):
            return None
        mx = int(getattr(self.a, "roll_batch_max", 0) or 0)
        m = 1.0
        if grow and mx > self.a.envs:
            m = min(min(len(by[L]) / q for L, q in self.quota.items() if q > 0), mx / self.a.envs)
        sel = []
        for L, q in self.quota.items():
            sel += sorted(by[L], key=lambda r: (r["t_done"], r["g"]))[:max(q, int(m * q))]
        return sorted(sel, key=lambda r: (r["t_done"], r["g"]))

    def have_counts(self) -> dict:
        c = Counter(r.get("level") for r in self.finished)
        return {L: min(c.get(L, 0), q) for L, q in self.quota.items()}

    def take(self, it: int) -> list:
        """Blocks until every level has its quota of finished, unlearned games; returns them in finish order (they stay 'pending' until commit)."""
        from bot import online as O
        t0 = last = time.time()
        while True:
            with self.cv:
                sel = self._select(grow=True)
                if sel is not None:
                    gs = set(r["g"] for r in sel)
                    self.finished = [r for r in self.finished if r["g"] not in gs]
                    t_sel = time.time()
                    self.collect_s = (self.t_full or t_sel) - self.t_prev
                    self.iter_s = t_sel - self.t_prev
                    self.t_prev = t_sel
                    self.t_full = t_sel if self._select() is not None else None      # the games left may already make the next batch
                    break
                self.cv.wait(timeout=5)
            have = self.have_counts()
            self.a.progress_extra = {"roll": {"have": have, "need": self.quota, "arrived": dict(self.arrived_total), "dead": dict(self.dead)}}
            O.progress(self.a, it, "waiting for games: " + ", ".join(f"{L} {have[L]}/{q}" for L, q in self.quota.items()), sum(have.values()) / max(1, sum(self.quota.values())))
            self.check_refusals()
            if time.time() - self.last_ensure > 120:      # a runner that quit (71) or never started comes back; one that plays is adopted
                self.ensure_runners()
            if time.time() - last > 600:
                last = time.time()
                print(f"iteration {it}: still waiting for games after {time.time() - t0:.0f}s: have {have}, need {self.quota}, feeds {[f.err for f in self.feeds]}", flush=True)
        tw = float(getattr(self.a, "roll_tape_wait", 0) or 0)      # a host tape is usually seconds away (median build 7-10 s, 3 Nov):
        t_w = time.time()                                           # wait for it a little before the PC builds the tape itself
        while tw > 0 and time.time() - t_w < tw and any(not r.get("_sub") and not os.path.exists(r["_tape"]) for r in sel):
            for r in sel:
                if not r.get("_sub") and os.path.exists(r["_tape"]):
                    self._submit(r)
            time.sleep(1)
        for r in sel:      # the tape of a game that arrived while the prefetch was full (or whose host tape is still missing: built here)
            if not r.get("_sub"):
                self._submit(r)
        self.a.progress_extra = None
        self.wait_s = time.time() - t0
        return sel

    def rec_fields(self, it: int, results: list, dropped=None) -> dict:
        """Per-iteration log fields: the staleness (it - v) histogram, too_stale (> the limit), per-host games, what is still waiting.
        The alarm counts the games KEPT (the staleness cap's drops are logged as stale_dropped): its limit is --max-staleness, STALE_MAX when the cap is off."""
        st = Counter(it - r["v"] for r in results if r.get("v") is not None)
        cap = int(getattr(self.a, "max_staleness", 2))
        lim = cap if cap >= 0 else STALE_MAX
        kept = [r for r in results if not (dropped and r.get("path") in dropped)]
        too = sum(1 for r in kept if r.get("v") is not None and it - r["v"] > lim)
        alarm = too > STALE_ALARM * max(1, len(kept))
        if alarm:
            print(f"ALARM iteration {it}: {too} of {len(kept)} learned games ({too / max(1, len(kept)):.0%}) are more than {lim} versions stale", flush=True)
        with self.cv:
            left = Counter(r.get("level") for r in self.finished)
            fin = dict(self.arrived)
            self.arrived = Counter()
        by_host: dict = {}
        for r in kept:
            if r.get("v") is not None:
                by_host.setdefault(r.get("host"), Counter())[it - r["v"]] += 1
        return {"roll": True, "stale_hist": {str(k): n for k, n in sorted(st.items())},
                "stale_by_host": {h: {"hist": {str(k): n for k, n in sorted(c.items())}, "mean": round(sum(k * n for k, n in c.items()) / sum(c.values()), 3),
                                      "too_stale": sum(n for k, n in c.items() if k > lim)} for h, c in by_host.items()}, "stale_mean": round(sum(k * n for k, n in st.items()) / max(1, sum(st.values())), 3),
                "too_stale": too, "stale_alarm": alarm, "host_batch": dict(Counter(r.get("host") for r in results)), "host_finished": fin,
                "dead_total": dict(self.dead), "preflight_refused": dict(self.refused), "queue_left": dict(left), "wait_s": round(getattr(self, "wait_s", 0.0), 1),
                "collect_s": round(getattr(self, "collect_s", 0.0), 1), "iter_s": round(getattr(self, "iter_s", 0.0), 1),
                "games": [r["g"] for r in results], "versions": [r.get("v") for r in results]}

    def learned_with(self, results: list) -> list:
        with self.cv:
            return sorted(self.learned | {r["g"] for r in results})

    def commit(self, results: list) -> None:
        """last.pt (with learned_g) is saved: the games are learned; their files go from here and from the hosts."""
        with self.cv:
            for r in results:
                self.learned.add(r["g"])
                self.todel[r["_h"]].add(r["g"])
        for r in results:
            for k in ("_wrp", "_tape"):
                try:
                    os.remove(r[k])
                except OSError:
                    pass

    def _reaper(self) -> None:
        """Deletes learned games' files on the hosts (a failed ssh is retried)."""
        from bot import transport
        while not self.halt:
            time.sleep(5)
            with self.cv:      # safety: a game in the next batch whose host tape has not come in 150 s is built here (a host without its tape builder)
                now, head = time.time(), sorted(self.finished, key=lambda x: (x["t_done"], x["g"]))[:sum(self.quota.values())]
                for r in head:
                    if not r.get("_sub") and now - r["recv_t"] > 150 and self._room():
                        self._submit(r)
            for h, f in zip(self.hosts, self.feeds):
                with self.cv:
                    gs = sorted(self.todel[h.host_tag])[:100]
                if not gs:
                    continue
                o = f"{h.remote_run}/roll/work/outbox"
                try:
                    r = transport._ssh(h, "rm -f " + " ".join(f"{o}/g{g}.wrp {o}/g{g}.tape.z {o}/g{g}.json" for g in gs), timeout=60)
                    if r.returncode == 0:
                        with self.cv:
                            self.todel[h.host_tag] -= set(gs)
                        for g in gs:
                            f.have.discard(f"g{g}.wrp")
                            f.have.discard(f"g{g}.tape.z")
                            f.have.discard(f"g{g}.json")
                except Exception as e:
                    print("ack failed, retrying:", repr(e)[:100], flush=True)

    def stop(self, drain: bool = True) -> None:
        """The run is over: no new games on the hosts (running ones finish and are left in the outbox)."""
        from bot import online as O
        if drain:
            for h in self.hosts:
                O.ssh(h, f"touch {h.remote_run}/roll/STOP", timeout=30)
        time.sleep(6)      # one reaper round for the last acks
        self.halt = True
        for f in self.feeds:
            try:
                f.proc.kill()
            except Exception:
                pass
