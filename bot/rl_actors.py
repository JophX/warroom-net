"""System 3's actors as ONE job of the central dispatcher (system 2, bot/dispatch.py; docs/RL_PIPELINE.md): a task = one game
(tools/rl/actor_task.sh -> bot/rl_actor.py) whose decisions stream to the learner as segments while it plays; a finished task is replaced
at once (on_final), so the job's slots stay full until it is stopped. Slots per host move only by measured throughput (the dispatcher's
BBR-style controller); a host joins or leaves like any other. Under the dispatch daemon the tasks go into its ONE shared pool (D.SHARED:
fair share with the gate's jobs, `dispatch_submit submit -- rl_actors run ...`); alone, the job runs the same engine in its own process.

    python -m bot.rl_actors prep  --name NAME --hosts hostc,hostd,hosta,hostb [--sha HEAD]
        the commit's tree on every host (v7_gate.push_tree, import-checked), the plan libraries, the run's Wine prefix and X server :76
    python -m bot.rl_actors run   --name NAME --hosts ... --minutes 9 [--T 64] [--levels easy,medium_nocheat+oil,hard_nocheat+oil] [--max-backlog 200]
        the games, until --minutes, <PC run>/STOP_ACTORS or a cancel; then the running games are killed by their process groups. (5 Nov)
        Not <PC run>/STOP: that is the learner's, and train_local's memory guard writes it (21:31 and 22:33 it stopped the actors too).
        <PC run>/actors_status.json every 5 s: games, the backlog, the slot controller's heartbeat, the ssh layer's counts
    python -m bot.rl_actors clean --name NAME --hosts ...
        this run's stream servers, anything left of its games and the RL X server on every host, by exact pids (nothing else is touched)
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import shlex
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bot import broadcast as BC  # noqa: E402
from bot import dispatch as D  # noqa: E402

RL_HOME = "/scratch/user/rl"
WRB = os.environ.get("WARROOM_BOT_DIR", r"C:\WarRoomBot")
PC_RL = os.path.join(WRB, "rl")
ALERTS = os.path.join(WRB, "alerts.log")          # tools/util_monitor.py's alarm log (RAISE / CLEAR lines)
STALE_WINDOW_S = 60.0                             # the learner's stale share is measured over this much of its recent screening
SPOOL_EVERY_S = 30.0                              # with no learner running, the hosts' spools are counted this often (the cap's fallback)
SMOKE_START = {"hosta": 12, "hostb": 8, "hostc": 6, "hostd": 6}       # starting slots only; the controller moves them by throughput
XDISP = 76
LANE_HOSTS = ("hosta",)                   # (7 Nov) hosts with a second lane (own Wine prefix, X server, trainer dir), chosen per game in tools/rl/actor_task.sh
XDISP1 = 77
WINE1 = "/scratch/user/.wine_rl2"
RL_LEAN1 = "/scratch/user/rl/lean2"
RL_LEAN = "/scratch/user/rl/lean"       # the actors' own trainer dir (prep): never the gates' angplay/lean, see tools/rl/actor_task.sh


def rroot(name: str) -> str:
    return f"{RL_HOME}/{name}"


def _par(fn, hosts) -> dict:
    out = {}

    def one(h):
        try:
            out[h] = fn(h)
        except Exception as e:
            out[h] = f"ERROR {type(e).__name__}: {e}"[:400]
    th = [threading.Thread(target=one, args=(h,)) for h in hosts]
    for t in th:
        t.start()
    for t in th:
        t.join(1800)
    return out


# ---------------------------------------------------------------- prep
def _xvfb_block(disp: int) -> str:
    """Shell: the RL X server :disp, started once per host (its pid in RL_HOME; clean kills it by that pid, whichever run started it)."""
    return f"""# a socket left by an Xvfb killed hard (no Xvfb :{disp} of anyone runs, the socket is ours): the games would fail on "cannot open display"
if [ -e /tmp/.X11-unix/X{disp} ] && [ -O /tmp/.X11-unix/X{disp} ] && ! pgrep -f "Xvfb :{disp} " > /dev/null; then rm -f /tmp/.X11-unix/X{disp} /tmp/.X{disp}-lock; fi
if [ ! -e /tmp/.X11-unix/X{disp} ]; then
  setsid nohup nice -n 19 Xvfb :{disp} -nolisten tcp -maxclients 1024 -screen 0 1024x768x24 > {RL_HOME}/xvfb{disp}.log 2>&1 < /dev/null &
  echo $! > {RL_HOME}/xvfb{disp}.pid
  sleep 3
fi
[ -e /tmp/.X11-unix/X{disp} ] || {{ echo "no X server :{disp}"; exit 1; }}
"""


def _lane1_block() -> str:
    """Shell (hosta only, idempotent): lane 1's own Wine prefix (a copy of lane 0's), trainer dir (lean without Replays: replays are named by
    Wine pid, unique per wineserver only) and X server, see tools/rl/actor_task.sh."""
    return f"""[ -d {WINE1} ] || {{ rm -rf {WINE1}.tmp; cp -a /scratch/user/.wine90 {WINE1}.tmp && mv {WINE1}.tmp {WINE1}; }}
L1={RL_LEAN1}
if [ ! -d $L1/UserData/Replays ]; then
  rm -rf $L1.tmp; mkdir -p $L1.tmp
  (cd /scratch/user/angplay/lean && tar cf - --exclude=./UserData/Replays .) | (cd $L1.tmp && tar xf -)
  mkdir -p $L1.tmp/UserData/Replays && rm -rf $L1 && mv $L1.tmp $L1
fi
test -e $L1/UserData/Maps && test -d $L1/UserData/Replays && test -d {WINE1}
{_xvfb_block(XDISP1)}"""


def prep(name: str, hosts: list, sha: str = "HEAD", runner=None) -> dict:
    from bot import v7_gate as V
    runner = runner or D.SSHRunner()
    R = rroot(name)
    full, tar, base, want = V.build_tree(sha)
    tree = V.push_tree(hosts, full, tar, want)
    libs = V.plan_libs()
    for lib, (path, _m) in libs.items():
        res = BC.push(hosts, path, f"{R}/plans/{lib}")
        bad = {h: r["err"] for h, r in res.items() if not r["ok"]}
        if bad:
            raise RuntimeError(f"plan library {lib} did not arrive: {bad}")

    def host(h):
        script = f"""set -e
R={R}; mkdir -p $R/weights $R/work $R/jobs $R/spool_{h}/in
cd {tree} && PYTHONPATH={tree} {V.HOST_PY} -c 'import bot.rl_actor, bot.stream, bot.segment, bot.impala; print("rl imports ok")'
[ -d /scratch/user/.wine_rl ] || cp -a /scratch/user/.wine90 /scratch/user/.wine_rl
# (5 Nov) the actors' own trainer dir: angplay/lean (the gates') with its own UserData, its Replays empty; one shared Replays folder let a
# gate game and an actor game of the same Wine pid (two wineservers) write one replay file
L={RL_LEAN}
if [ ! -d $L/UserData/Replays ]; then
  rm -rf $L.tmp; mkdir -p $L.tmp
  (cd /scratch/user/angplay/lean && tar cf - --exclude=./UserData/Replays .) | (cd $L.tmp && tar xf -)
  mkdir -p $L.tmp/UserData/Replays && mv $L.tmp $L
fi
test -e $L/UserData/Maps && test -d $L/UserData/Replays
{_xvfb_block(XDISP)}{_lane1_block() if h in LANE_HOSTS else ""}echo '{json.dumps({"tree": tree, "sha": full})}' > $R/run.json
echo "prep ok $(hostname -s)"
"""
        rc, out = runner.quick(h, script, 1800)
        return out.strip().splitlines()[-1] if rc == 0 and out.strip() else f"FAILED rc={rc}: {out[-300:]}"
    res = _par(host, hosts)
    return {"tree": tree, "sha": full, "hosts": res}


# ---------------------------------------------------------------- run
class ActorJob:
    def __init__(self, name: str, hosts: list, tree: str, T: int = 64, levels=("easy",), minutes: float = 0.0, g0: int = 0, runner=None,
                 log=print, extra: str = "", timeout: float = 3600.0, max_backlog: int = 200, status_path: str = "", exe: str = "",
                 cap_factor: float = 2.0, spool_cap: bool = False):
        self.name, self.hosts, self.tree, self.T, self.levels = name, list(hosts), tree, int(T), list(levels)
        self.exe, self.cap_factor = exe, float(cap_factor)      # the play exe (WARROOM_PLAY_EXE, as the gates; '' = e1x); slot cap = factor x start
        self.R = rroot(name)
        self.minutes, self.log, self.extra, self.timeout = minutes, log, extra, timeout
        self.runner = runner or D.SSHRunner()
        self.g = itertools.count(g0)
        self.stopped = False
        self.lock = threading.Lock()
        self.n_ok = self.n_failed = 0
        self.t0 = time.time()
        # slots matched to the learner: a game cannot wait for the learner (the engine plays on), so backpressure stops at the spool and only
        # the number of games can follow the learner. While more than max_backlog segments wait for it (its queue + the hosts' unsent
        # spools, its status.json), a finished game is not replaced (at least as many games as hosts keep running); run() tops them up when
        # it falls below 0.8 of the cap
        self.max_backlog, self.held, self.live = int(max_backlog), 0, 0
        self.status_path = status_path or os.path.join(PC_RL, name, "status.json")
        self.backlog_samples = []
        self.screen_hist = []                  # (PC time, the learner's stale_dropped, learned_segments): its recent stale share
        self.last_backlog = (None, None, None)
        self.alarms = {}
        # (5 Nov) no learner running (block 2's actors started while the GPU was busy): the cap counts this job's own segments that wait
        # in the hosts' spools instead (spool_n, host -> count, by _spool_loop); without it a job with no learner had no cap at all
        self.spool_cap, self.spool_n, self.spool_lock = bool(spool_cap), {}, threading.Lock()
        # (6 Nov) per host: host -> the fresh segments of that host waiting for the learner (the learner's status hosts[h]["fresh"]: queued
        # + unsent inside the policy window, lag <= --max-lag; with no learner, this job's spool counts), None = no per-host numbers. A host
        # over its share of max_backlog gets no new game; a game is held only when every host is over (block 2 began with 3166 segments
        # waiting, block 1's leftovers in front, and the total held 80 of 86 games on every host)
        self.host_fresh = None
        self.share = {h: 1.0 / max(1, len(self.hosts)) for h in self.hosts}

    def host_cap(self, h: str) -> float:
        return self.max_backlog * self.share.get(h, 0.0)

    def hosts_over(self):
        """The hosts whose fresh backlog is over their cap, or None (no per-host numbers: the total decides)."""
        hf = self.host_fresh
        if hf is None:
            return None
        return {h for h in self.hosts if (hf.get(h) or 0) > self.host_cap(h)}

    def _status_stale(self) -> bool:
        try:
            return time.time() - os.path.getmtime(self.status_path) > 120
        except OSError:
            return True

    def spool_backlog(self):
        """With no learner: the segments THIS job wrote that wait in the hosts' spools (<R>/spool_<host>/in/*.seg newer than the job's
        start), the data a learner that starts now reads (played by the version it starts from). An earlier job's unsent files are not
        counted (the learner's own screening learns or drops them by lag). None before the first count or with spool_cap off: no cap."""
        if not self.spool_cap:
            return None
        with self.spool_lock:
            known = [n for n in self.spool_n.values() if n is not None]
        return sum(known) if known else None

    def count_spools(self) -> None:
        """One count per host, in parallel (a host that does not answer keeps its last count)."""
        def one(h):
            rc, out = self.runner.quick(h, f"find {self.R}/spool_{h}/in -maxdepth 1 -name '*.seg' -newermt @{int(self.t0)} 2>/dev/null | wc -l", 60)
            try:
                n = int(out.strip().splitlines()[-1]) if rc == 0 else None
            except (ValueError, IndexError, AttributeError):
                n = None
            if n is not None:
                with self.spool_lock:
                    self.spool_n[h] = n
        ths = [threading.Thread(target=one, args=(h,), daemon=True) for h in self.hosts]
        for t in ths:
            t.start()
        for t in ths:
            t.join(90)

    def _spool_loop(self) -> None:
        while not self.stopped:
            if self._status_stale():
                self.count_spools()
            time.sleep(SPOOL_EVERY_S)

    def _no_learner(self):
        n = self.spool_backlog()
        if n is not None:
            self.last_backlog = (n, n, None)
            with self.spool_lock:
                self.host_fresh = {h: c for h, c in self.spool_n.items() if c is not None}
        else:
            self.host_fresh = None
        return n

    def learner_backlog(self):
        """FRESH segments waiting for the learner, or None (no status, or one older than 2 min: no cap from it). (5 Nov) The cap counts
        only what the learner will learn: its queue + the hosts' unsent, times 1 - the stale share of what it screened in the last
        STALE_WINDOW_S (stale = over --max-lag, dropped unread), so stale data (rlnp0's warm-up backlog: 8800 segments, 4802 of them
        dropped stale) never holds the games that would make fresh data. A learner that reports backlog_fresh itself is taken as is.
        No status, or one older than 2 min (no learner running): spool_backlog() (None with spool_cap off: then no cap)."""
        if self._status_stale():
            return self._no_learner()
        try:
            with open(self.status_path) as f:
                st = json.load(f)
            raw = int(st.get("queue_n") or 0) + sum(int((x or {}).get("unsent") or 0) for x in (st.get("hosts") or {}).values())
            hs = st.get("hosts") or {}
            per = {h: int(x["fresh"]) for h, x in hs.items() if isinstance(x, dict) and x.get("fresh") is not None}
            self.host_fresh = per if per else None   # (6 Nov) the learner counts each host's fresh segments (bot/impala.py status)
            if st.get("backlog_fresh") is not None:
                fresh = int(st["backlog_fresh"])
                self.last_backlog = (fresh, raw, None)
                return fresh
            c = st.get("counts") or {}
            now = (time.time(), int(c.get("stale_dropped") or 0), int(c.get("learned_segments") or st.get("learned_segments") or 0))
            h = self.screen_hist
            if h and (now[1] < h[-1][1] or now[2] < h[-1][2]):
                del h[:]                       # a new learner: its counters started again
            h.append(now)
            while len(h) > 2 and h[1][0] <= now[0] - STALE_WINDOW_S:
                del h[0]
            d_stale, d_learned = now[1] - h[0][1], now[2] - h[0][2]
            frac = d_stale / (d_stale + d_learned) if d_stale + d_learned >= 16 else 0.0
            fresh = int(round(raw * (1.0 - frac)))
            self.last_backlog = (fresh, raw, round(frac, 3))
            return fresh
        except (OSError, ValueError, TypeError, AttributeError):
            self.host_fresh = None
            return None

    def _alarm(self, name: str, on: bool, text: str) -> None:
        """RAISE / CLEAR lines in util_monitor's alerts.log on a change only."""
        if bool(self.alarms.get(name)) == on:
            return
        was = self.alarms.get(name)
        self.alarms[name] = text if on else None
        try:
            with open(ALERTS, "a", encoding="utf-8") as f:
                f.write(f"{time.strftime('%H:%M:%S')} " + (f"RAISE {name} {text}" if on else f"CLEAR {name} (was: {was})") + "\n")
        except OSError:
            pass
        self.log(f"rl_actors: {'RAISE' if on else 'CLEAR'} {name} {text if on else ''}")

    def write_status(self, d) -> dict:
        """<PC run>/actors_status.json (atomic): games, the backlog (fresh, raw, stale share), slots, quarantined hosts, the slot controller's
        heartbeat (alarm ACTORS-CONTROLLER-DEAD when it stops or hangs: 5 Nov it died at once and the job ran 5 h on its starting slots,
        silently) and the ssh layer's counts (alarm PC-OFFLINE while every ssh call waits for the PC's network)."""
        now = time.time()
        ctl = d.controller_status() if d is not None else None
        ssh = self.runner.ssh_stats() if hasattr(self.runner, "ssh_stats") else {}
        fresh, raw, frac = self.last_backlog
        with self.lock:
            st = {"t": round(now, 1), "time": time.strftime("%Y-%m-%d %H:%M:%S"), "uptime_s": round(now - self.t0, 1), "games_ok": self.n_ok,
                  "games_failed": self.n_failed, "live": self.live, "held": self.held, "max_backlog": self.max_backlog,
                  "backlog_fresh": fresh, "backlog_raw": raw, "stale_share": frac, "host_fresh": self.host_fresh,
                  "host_cap": {h: round(self.host_cap(h), 1) for h in self.hosts}, "controller": ctl, "ssh": ssh}
        if d is not None:
            with d.cond:
                st["slots"] = {h: d.target.get((h, "game")) for h in self.hosts}
                st["running"] = {h: d.active.get((h, "game"), 0) for h in self.hosts}
                st["want"] = {h: (getattr(d, "caps", None) or {}).get("game", {}).get(h) for h in self.hosts}      # the most game slots the actors would run (the dispatch daemon keeps that many cores for them while the learner's queue is short)
                st["quarantined"] = sorted(h for h, t in d.dead_hosts.items() if t > now)
        try:
            path = os.path.join(PC_RL, self.name, "actors_status.json")
            with open(path + ".tmp", "w") as f:
                json.dump(st, f, indent=1, default=str)
            os.replace(path + ".tmp", path)
        except OSError:
            pass
        if ctl is not None and ctl.get("adapt") and (ctl["beat_age_s"] is not None or now - self.t0 > 300):   # not before its first beat
            self._alarm("ACTORS-CONTROLLER-DEAD", not ctl["alive"],
                        f"rl_actors {self.name}: the slot controller is not running (beat {ctl['beat_age_s']} s ago, {ctl['errors']} errors)")
        off = float(ssh.get("offline_now_s") or 0.0)
        self._alarm("PC-OFFLINE", off > 0, f"rl_actors {self.name}: no host answers ssh (no name or route) for {off:.0f} s; dispatch waits")
        return st

    def task(self, avoid=()) -> D.Task:
        """avoid: hosts this game should not start on while another host is up (the dispatcher's rule): those over their fresh cap."""
        g = next(self.g)
        lvl = self.levels[g % len(self.levels)]
        R, tree, T = self.R, self.tree, self.T

        def script(host, ad):
            env = f"WARROOM_PLAY_EXE={shlex.quote(self.exe)} " if self.exe else ""
            return (f"{env}bash {shlex.quote(tree)}/tools/rl/actor_task.sh {R} {shlex.quote(tree)} {R}/spool_{host} {g} {shlex.quote(lvl)} {T} "
                    f"{shlex.quote(ad)} {self.extra}")
        self.live += 1
        return D.Task(id=f"rlg:{g}", kind="rlgame", cls="game", root=R, script=script,
                      check=lambda host, ad: f"test -s {shlex.quote(ad)}/merge/actors.jsonl", backup=False, timeout=self.timeout, prio=10,
                      weight=1.0, avoid=set(avoid))

    def on_final(self, t, ok):
        with self.lock:
            self.live -= 1
            if ok:
                self.n_ok += 1
            else:
                self.n_failed += 1
                self.log(f"rl_actors: {t.id} failed on {t.host or '?'}: {t.reason[:200]}")
            if self.stopped:
                return []
            b = self.learner_backlog()
            over = self.hosts_over()
            if over is not None:                    # per host (6 Nov): replaced on a host under its cap; held only when all are over
                if len(over) >= len(self.hosts) and self.live >= len(self.hosts):
                    self.held += 1
                    return []
                return [self.task(avoid=over)]
            if b is not None and b > self.max_backlog and self.live >= len(self.hosts):
                self.held += 1                      # the learner is behind: this game is not replaced now
                return []
            return [self.task()]

    def top_up(self) -> list:
        """The held games, issued again once the learner's backlog is under 0.8 of the cap (or its status is gone); per host: once a host is
        under 0.8 of its cap, avoiding the hosts that are not. One sample per call."""
        b = self.learner_backlog()
        over = self.hosts_over()
        with self.lock:
            if over is not None:
                hf = self.host_fresh or {}
                room = [h for h in self.hosts if (hf.get(h) or 0) < 0.8 * self.host_cap(h)]
                top = self.held if (self.held and not self.stopped and room) else 0
                avoid = set(self.hosts) - set(room)
            else:
                top = self.held if (self.held and not self.stopped and (b is None or b < 0.8 * self.max_backlog)) else 0
                avoid = set()
            self.held -= top
            new = [self.task(avoid=avoid) for _ in range(top)]
            new += self._grow(b, over)
            self._unavoid(set(self.hosts) - avoid)
            self.backlog_samples.append((round(time.time() - self.t0), b, self.held, self.live))
        return new

    def _unavoid(self, ok_hosts):
        """7 Nov 00:35: a game created while a host was over its fresh-segment cap carries avoid={host} for good; at 00:32 ~120 such
        games waited for hostc/hostd/hostb (13 slots while gates ran) and hosta ran 6 of 88. Hosts back under their cap are taken out of the
        avoid set of every pending game. Under self.lock; a racy read never stops the actors."""
        d = getattr(self, "disp", None)
        if d is None or not ok_hosts:
            return
        try:
            for t in list(d.tasks.values()):
                if t.state == "pending" and t.avoid and (t.avoid & ok_hosts):
                    t.avoid -= ok_hosts
        except Exception:                                            # noqa: BLE001
            pass

    def _grow(self, b, over, per_call=8):
        """6 Nov 22:15: the game population was fixed at sum(--start) (~134), while ~30-50 games are always between attempts, so the slot
        controller's free slots (hosta 50 of 88 running, 90 cores free, learner queue 0) never got a game. New games are added, at most per_call per
        call, while the learner is not behind (backlog < 0.8 x cap) and free game slots outnumber the pending games. on_final's hold shrinks the
        population again once the learner falls behind. Under self.lock."""
        d = getattr(self, "disp", None)
        if d is None or self.stopped or over or (b is not None and b >= 0.8 * self.max_backlog):
            return []
        try:
            free = sum(max(0, d.target.get((h, "game"), 0) - d.active.get((h, "game"), 0)) for h in self.hosts if time.time() >= d.dead_hosts.get(h, 0))
            pend = sum(1 for t in list(d.tasks.values()) if t.state == "pending" and t.cls == "game")
        except Exception:                                            # noqa: BLE001  (a racy read never stops the actors)
            return []
        return [self.task() for _ in range(max(0, min(per_call, free - pend)))]

    def run(self, start=None, stop_file: str = "") -> dict:
        start = start or {h: SMOKE_START.get(h, 4) for h in self.hosts}
        tot = float(sum(start.values())) or 1.0
        self.share = {h: start.get(h, 0) / tot for h in self.hosts}      # each host's part of max_backlog: its part of the games
        cap = lambda h: max(start[h], int(round(self.cap_factor * start[h]))) if self.cap_factor <= 1 else max(int(round(self.cap_factor * start[h])), 4)
        caps = {"game": {h: cap(h) for h in self.hosts}, "post": {h: 0 for h in self.hosts}}
        mins = {"game": {h: max(1, start[h] // 4) for h in self.hosts}, "post": {h: 0 for h in self.hosts}}
        tasks = [self.task() for _ in range(sum(start.values()) + len(self.hosts))]
        t_end = self.t0 + self.minutes * 60 if self.minutes > 0 else float("inf")
        cancel = getattr(D.CTX, "cancel", None)
        if D.SHARED is not None:                    # the daemon's one engine: this job shares the pool with the others
            sh = D.SHARED
            jid = f"{getattr(D.CTX, 'job', None) or 'rl'}:{self.name}"
            for h in self.hosts:
                if h not in sh.hosts:
                    c, st, mn = D.host_slots(h)
                    sh.add_host(h, c, st, mn)
            sh.submit_job(jid, tasks, on_final=self.on_final, prio=getattr(D.CTX, "prio", 0.0), weight=getattr(D.CTX, "weight", 1.0),
                          hosts=self.hosts, label=f"rl actors {self.name}")
            stop = lambda: sh.cancel_job(jid, kill=True)
            wait = lambda s: sh.wait_job(jid, s) != "active"
            add = lambda ts: sh.add(ts, jid)
        else:
            pctl = None
            if os.environ.get("WARROOM_ACTORS_SLOT_CTL"):      # 6 Nov: the core-guided progress controller (bot/slot_ctl.py) replaces fixed slots; caps = --cap-factor x start
                from bot import slot_ctl
                pctl = slot_ctl.ProgressSlots(os.path.join(PC_RL, self.name, "capacity.json"))
            d = D.Dispatcher(self.hosts, self.runner, caps=caps, start={"game": start, "post": {h: 0 for h in self.hosts}}, mins=mins,
                             log_path=os.path.join(PC_RL, self.name, f"dispatch_{int(time.time())}.jsonl"), backups=False, adapt=bool(os.environ.get("WARROOM_ACTORS_SLOT_CTL")) or not os.environ.get("WARROOM_ACTORS_FIXED_SLOTS"),
                             window=120.0, log=self.log, on_final=self.on_final, serve=True, pctl=pctl)
            d.add(tasks)
            th = threading.Thread(target=d.run, daemon=True)
            th.start()
            stop = d.abort
            wait = lambda s: (th.join(s), not th.is_alive())[1]
            add = d.add
            self.disp = d
        if self.spool_cap:
            threading.Thread(target=self._spool_loop, daemon=True).start()
        why = ""
        while True:
            new = self.top_up()
            if new:
                add(new)
            self.write_status(getattr(self, "disp", None))
            if time.time() >= t_end:
                why = f"--minutes {self.minutes}"
                break
            if stop_file and os.path.exists(stop_file):
                why = "STOP file"
                break
            if cancel is not None and cancel.is_set():
                why = "cancelled"
                break
            if wait(5.0):
                why = "the engine ended"
                break
        with self.lock:
            self.stopped = True
        stop()                                      # running games are killed by their pid groups; queued ones dropped
        wait(300.0)
        out = {"why": why, "games_ok": self.n_ok, "games_failed": self.n_failed, "seconds": round(time.time() - self.t0, 1),
               "max_backlog": self.max_backlog, "held_at_end": self.held,
               "backlog_samples": self.backlog_samples[::6]}       # (seconds, backlog, held, live games), every 30 s
        if D.SHARED is None:
            out["events"] = [e for e in self.disp.events if e.get("ev") in ("slots", "host_quarantine")]
            out["attempts"] = sum(1 for e in self.disp.events if e.get("ev") == "attempt")
        self.log(f"rl_actors: stopped ({why}): {out}")
        return out


# ---------------------------------------------------------------- the canary
def canary_min_segments(minutes: float, T: int, wanted: int = 3, rate: float = 0.3) -> int:
    """(6 Nov) A canary game of `minutes` game minutes records ~0.36-0.41 decisions per game second (107-123 in 5 min) = 2 segments at T=64;
    a fixed 3 failed it on a coin flip (rlnp0 15:20-15:26, 16:52-16:55: 'canary on hostc FAILED: 2 segments < 3', 3-4 restarts per block
    while the actors stood idle).  The bar is what a game of this length must make at 0.3 decisions/s, never above `wanted`, at least 2
    (one segment boundary is still crossed, so the chain check means something)."""
    return max(2, min(int(wanted), int(minutes * 60 * rate / max(1, int(T))) + 1))


def canary(job: "ActorJob", host: str, minutes: float = 8.0, min_segments: int = 3, timeout: float = 1200.0, runner=None, log=print) -> dict:
    """ONE real actor game (5 Nov: the merged tree broke every actor's tape and 77 actors ran for minutes with 0 segments; the CPU tests
    use a fake recorder): the job's own actor_task.sh line on `host` (its tree, exe, level, T and extra flags), the game capped at
    `minutes` game minutes, into the run's own spool (its segments are real ones). -> its rl_actor record plus "ok" and "why": ok needs
    the record, >= min_segments segments, no broken tape, no error, chain_bad 0 and lost_decisions 0."""
    runner = runner or D.SSHRunner()
    g = 999_000_000 + int(time.time()) % 1_000_000            # the game number (its seeds) out of every job's range
    ad = f"{job.R}/canary_{g}"
    env = f"WARROOM_PLAY_EXE={shlex.quote(job.exe)} " if job.exe else ""
    lvl = job.levels[0]
    script = (f"{env}timeout {int(timeout)} bash {shlex.quote(job.tree)}/tools/rl/actor_task.sh {job.R} {shlex.quote(job.tree)} {job.R}/spool_{host} "
              f"{g} {shlex.quote(lvl)} {job.T} {ad} {job.extra} --minutes {minutes:g} > {ad}.log 2>&1; echo RC=$?; "
              f"cat {ad}/merge/actors.jsonl 2>/dev/null; echo; tail -c 1500 {ad}.log | tr -d '\r' | sed 's/^/LOG /'; rm -rf {ad} {ad}.log")
    t0 = time.time()
    min_segments = canary_min_segments(minutes, job.T, min_segments)
    rc, out = runner.quick(host, f"mkdir -p {job.R} && " + script, timeout=timeout + 120)
    rec = None
    for ln in out.splitlines():
        if ln.startswith("{"):
            try:
                rec = json.loads(ln)
            except ValueError:
                pass
    why = ""
    if rec is None:
        why = f"no record (ssh rc {rc}): " + " | ".join(ln[4:] for ln in out.splitlines() if ln.startswith("LOG "))[-600:]
    elif rec.get("broken"):
        why = f"broken tape: {rec.get('broken')} {str(rec.get('broken_tb', ''))[-400:]}"
    elif rec.get("error"):
        why = f"error: {rec['error'][-400:]}"
    elif int(rec.get("segments") or 0) < min_segments:
        why = f"{rec.get('segments')} segments < {min_segments} ({rec.get('decisions')} decisions)"
    elif int(rec.get("chain_bad") or 0) or int(rec.get("lost_decisions") or 0):
        why = f"chain_bad {rec.get('chain_bad')}, lost_decisions {rec.get('lost_decisions')}"
    res = dict(rec or {}, ok=not why, why=why, host=host, canary_s=round(time.time() - t0, 1))
    log(f"rl_actors: canary on {host}: " + ("OK" if not why else "FAILED: " + why) +
        (f" ({rec.get('segments')} segments, {rec.get('decisions')} decisions, {rec.get('length_s')} s game, {res['canary_s']} s)" if rec else ""))
    return res


# ---------------------------------------------------------------- clean
def clean(name: str, hosts: list, runner=None, kill_x: bool = True) -> dict:
    """This run's processes on every host, by exact pids: its stream servers (each spool's server.pid), any process left from its games (the
    environment names this run: WARROOM_JOBS=<run>/jobs, set by actor_task.sh for the actor and everything it starts, the game's wine
    processes too), and with kill_x the RL X server :76 (its pid in RL_HOME, written by the prep that started it)."""
    runner = runner or D.SSHRunner()
    R = rroot(name)
    xk = "".join(f'if [ -f {RL_HOME}/xvfb{d}.pid ]; then P=$(cat {RL_HOME}/xvfb{d}.pid); if [ -r /proc/$P/cmdline ] && '
                 f'{{ tr "\\0" " " < /proc/$P/cmdline; }} 2>/dev/null | grep -q "Xvfb :{d}"; then kill $P; out="$out xvfb:$P"; fi; '
                 f'rm -f {RL_HOME}/xvfb{d}.pid; fi\n' for d in (XDISP, XDISP1)) if kill_x else ""     # :77 has no pid file where prep never made it: a no-op

    def host(h):
        script = f"""R={R}; out=""
for f in $R/spool_*/server.pid; do
  [ -f $f ] || continue; P=$(cat $f)
  if [ -n "$P" ] && [ -r /proc/$P/cmdline ] && {{ tr '\\0' ' ' < /proc/$P/cmdline; }} 2>/dev/null | grep -q "bot.stream serve"; then kill $P; out="$out stream:$P"; fi
done
games() {{ for P in $(pgrep -u user); do {{ tr '\\0' '\\n' < /proc/$P/environ; }} 2>/dev/null | grep -qx "WARROOM_JOBS=$R/jobs" && echo $P; done; }}
G=$(games | tr '\\n' ' ')
if [ -n "$G" ]; then kill -TERM $G 2>/dev/null; sleep 2; G2=$(games | tr '\\n' ' '); [ -n "$G2" ] && kill -KILL $G2 2>/dev/null; out="$out games:[$G]"; fi
{xk}
left=$(ps -u user -o pid=,args= | grep -E "bot\\.rl_actor --run $R|bot\\.stream serve --spool $R" | grep -v grep | awk '{{print $1}}' | tr '\\n' ' ')
echo "clean $(hostname -s):$out left[$left]"
"""
        rc, o = runner.quick(h, script, 120)
        lines = [x for x in o.strip().splitlines() if x.startswith("clean ")]
        return lines[-1] if lines else f"rc={rc}: {o.strip()[-200:]}"
    return _par(host, hosts)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bot.rl_actors", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("prep", "run", "clean"):
        p = sub.add_parser(c)
        p.add_argument("--name", required=True)
        p.add_argument("--hosts", default="hostc,hostd,hosta,hostb")
        if c == "prep":
            p.add_argument("--sha", default="HEAD")
        if c == "run":
            p.add_argument("--minutes", type=float, default=0.0)
            p.add_argument("--T", type=int, default=64, help="decisions per segment (the unroll; 64 = the old --chunk, the truncated-BPTT length)")
            p.add_argument("--levels", default="easy,medium_nocheat+oil,hard_nocheat+oil")
            p.add_argument("--g0", type=int, default=0)
            p.add_argument("--start", default="", help="host:slots,... (default SMOKE_START); the controller moves them by throughput")
            p.add_argument("--extra", default="", help="more bot.rl_actor flags")
            p.add_argument("--exe", default="", help="the play exe on the hosts (WARROOM_PLAY_EXE, as tools/gate/task_gate.sh); '' = e1x. "
                           "The a6 protocol (P-8158f6d7) is WarRoomTrainer_aggro6.exe")
            p.add_argument("--cap-factor", type=float, default=2.0, help="the slot controller's cap per host = this x the start slots "
                           "(1 = fixed: the hosts are shared with a dispatch daemon's gates)")
            p.add_argument("--max-backlog", type=int, default=200,
                           help="segments waiting for the learner (its queue + the hosts' unsent) above which a finished game is not replaced")
            p.add_argument("--canary-minutes", type=float, default=8.0, help="before the job: one real game of this many game minutes with the "
                           "job's own flags; the job starts only if its tape is whole (0 = no canary)")
            p.add_argument("--canary-host", default="", help="the canary's host (default: the first of --hosts)")
            p.add_argument("--canary-min-segments", type=int, default=3)
            p.add_argument("--spool-cap", type=int, default=1, help="1: with no learner running, the cap counts this job's segments in the "
                           "hosts' spools (counted every 30 s); 0: no cap without a learner")
    a = ap.parse_args(argv)
    hosts = [h for h in a.hosts.split(",") if h]
    if a.cmd == "prep":
        r = prep(a.name, hosts, a.sha)
        print(json.dumps(r, indent=1))
        os.makedirs(os.path.join(PC_RL, a.name), exist_ok=True)
        with open(os.path.join(PC_RL, a.name, "prep.json"), "w") as f:
            json.dump(r, f, indent=1)
        return 0 if all(str(v).startswith("prep ok") for v in r["hosts"].values()) else 1
    if a.cmd == "clean":
        print(json.dumps(clean(a.name, hosts), indent=1))
        return 0
    with open(os.path.join(PC_RL, a.name, "prep.json")) as f:
        tree = json.load(f)["tree"]
    start = {h: int(n) for h, n in (x.split(":") for x in a.start.split(",") if x)} if a.start else None
    ov = os.path.join(PC_RL, a.name, "ACTOR_OVERRIDE.json")      # (6 Nov) a running autopilot passes its start-time levels/exe: this file, if present, wins at every actor start
    if os.path.exists(ov):
        o = json.load(open(ov))
        a.levels, a.exe = o.get("levels", a.levels), o.get("exe", a.exe)
        print(f"actor override {ov}: levels {a.levels} exe {a.exe}", flush=True)
    job = ActorJob(a.name, hosts, tree, a.T, a.levels.split(","), a.minutes, a.g0, extra=a.extra, max_backlog=a.max_backlog, exe=a.exe,
                   cap_factor=a.cap_factor, spool_cap=bool(a.spool_cap))
    if a.canary_minutes > 0:
        cr = canary(job, a.canary_host or hosts[0], a.canary_minutes, a.canary_min_segments)
        with open(os.path.join(PC_RL, a.name, "canary.json"), "w") as f:
            json.dump(cr, f, indent=1, default=str)
        if not cr["ok"]:
            print(f"rl_actors: the canary failed, no actors started: {cr['why']}", flush=True)
            return 3
    out = job.run(start, stop_file=os.path.join(PC_RL, a.name, "STOP_ACTORS"))
    with open(os.path.join(PC_RL, a.name, "actors_job.json"), "w") as f:
        json.dump(out, f, indent=1, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
