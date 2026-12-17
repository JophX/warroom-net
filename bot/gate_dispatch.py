"""The v7 gate's games and post step as tasks of the central dispatcher (bot/dispatch.py), behind `v7_gate --dispatch`.

Tasks per rung (tools/gate/task_gate.sh runs one on a host):
    game(g)        one refusal_count game (class "game": Wine, one slot each)
    trace(g)       edge trace of game g's replay          (class "post")
    extract(g)     engine re-simulation -> npz            (class "post")
    score(g1..gk)  teacher-forced re-score of k games     (class "post"; a chunk, the model load is amortised)
The post tasks of a game are created the moment its game is committed (no barrier between the games and the post step), and may run on ANY
host: their inputs (replay, npz) are copied by tar relay from the host that holds the game; their outputs are copied back to that host, so
the files end up where bot/v7_gate.py pull() and coverage() expect them, exactly as the static split leaves them.
Measured per-task seconds (4 Nov, v6_plan/easy, hostc/hostd, 12 threads): trace ~8 s, extract ~8 s, score ~13 s/game + ~20 s start.
"""
from __future__ import annotations

import json
import os
import shlex
import threading
import time

from bot import dispatch as D

import sys  # noqa: E402
_TOOLS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools")
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)
import score_tag as ST  # noqa: E402  (the one scorer of the gate rules: HOST_RANK, never-played rows, T = loss)

SPRT_SPARE = 8               # extra games issued beyond the cap to replace never-played ones
HOST_RANK = ST.HOST_RANK     # which host's row is the seed's row when a seed has rows on several (fixed; see GateDispatch.existing_rows)
CHUNK = 6                    # games per score task
CHUNK_TAIL = 3               # once no game is left to come
W_TRACE, W_EXTRACT, W_SCORE_GAME, W_SCORE_START, W_GAME = 8.0, 8.0, 13.0, 20.0, 60.0   # work weights (hostc-seconds) for the slot controller

CAPS_GAME = {"hosta": 32, "hostb": 20, "hostc": 11, "hostd": 11}         # = v7_gate.HOST_PAR: the limits are not raised
START_POST = {"hosta": 12, "hostb": 8, "hostc": 3, "hostd": 3}           # = v7_gate.HOST_POST
CAPS_POST = {"hosta": 24, "hostb": 16, "hostc": 6, "hostd": 6}


def _q(s):
    return shlex.quote(str(s))


GATE_PY = "/scratch/user/venv/bin/python3"   # the hosts' python (tools/gate/task_gate.sh PY=)


def adj_ok_cmd(g, ad, checkgame):
    """The game's output check.  (5 Nov) An ADJUDICATED game (bot/adjudicate.py: decided or stalemate, exit_code -9) is killed before the engine
    writes its .rep, so checkgame (row AND replay) failed every one of them ("output check failed rc=1: AssertionError: replays []"): games played
    6-30 min, then retried to the attempt limit.  A row that says `adjudicated`, with frames and no failed flag, is a valid result without a replay,
    unless it says clean_quit (6 Nov: an exe with the quit command, e1x2/aggro6, ends the game through the engine, which writes the .rep; a missing one is then a failed game).
    Tree-independent (inline python, not the tree's task_gate.sh), so it holds for every tree a tag already runs on."""
    py = ("import json,sys\n"
          "rows=[json.loads(x) for x in open(sys.argv[1]) if x.strip().startswith('{')]\n"
          "rows=[r for r in rows if r.get('game')==int(sys.argv[2])]\n"
          "assert len(rows)==1 and rows[0].get('adjudicated') and not rows[0].get('failed') and rows[0].get('frames',0)>0, 'not an adjudicated row'\n"
          "assert not rows[0].get('clean_quit'), 'clean-quit game: the engine wrote the replay, so a missing one is a failure'\n")
    return f"{{ {checkgame}; }} || {GATE_PY} -I -c {_q(py)} {_q(ad + '/merge/res.jsonl')} {g}"


def game_caps(par, hosts) -> dict:
    """Game slots per host: par an int (every host the same), a dict {host: slots} (5 Nov: v7_gate --host-par, hosta sized by its
    measured throughput, 40-48 cores, not CAPS_GAME's 32), or 0/None (CAPS_GAME; 11 for a host it does not list)."""
    if isinstance(par, dict):
        return {h: int(par.get(h, CAPS_GAME.get(h, 11))) for h in hosts}
    return {h: int(par) if par else CAPS_GAME.get(h, 11) for h in hosts}


class GateDispatch:
    def __init__(self, V, hosts, tag, level, n, extra, env, tg, post, par=0, backups=True, adapt=True, chunk=CHUNK, runner=None, log=print,
                 log_dir=None, window=240.0, sprt=None, wave=16):
        """V: the bot.v7_gate module (ssh, done_games, HOME_GATE, ...).  tg: command that runs task_gate.sh ("bash <dir>/task_gate.sh")."""
        log = getattr(D.CTX, 'log', None) or log           # under the daemon each job writes its own log
        self.V, self.hosts, self.tag, self.level, self.n = V, list(hosts), tag, level, n
        self.extra, self.env, self.tg, self.post, self.chunk, self.log = extra, env, tg, post, chunk, log
        self.D = f"{V.HOME_GATE}/{tag}/{V.level_dir(level)}"
        self.model = f"{V.HOME_GATE}/models/{tag}.pt"
        self.runner = runner or D.SSHRunner(V.USER)
        self.par = par
        self.owner = {}                         # game -> host that holds it
        self.ready = {h: [] for h in self.hosts}   # games with an npz, waiting for a score chunk
        self.extract_out = {h: 0 for h in self.hosts}
        self.games_left = 0
        self.failed_games = set()
        self.log_path = None
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
            self.log_path = os.path.join(log_dir, f"{tag}_{V.level_dir(level)}_{int(time.time())}.jsonl")
        self.backups, self.adapt, self.window = backups, adapt, window
        self.lock = threading.Lock()
        self.sprt, self.wave = sprt, wave       # --sprt: games are issued in waves and scored in game (seed) order; the test ends the run
        self.issued, self.scored, self.invalid = 0, {}, []
        self.have = {}                          # --sprt: game -> (host, row) already played by this tag (existing_rows)
        # (5 Nov) the test reads the games in seed order, not as they finish: a game waits in `held` until every lower game id is
        # scored or invalid (`gone`). Scoring in finishing order let the short games decide and left out the time-outs, the longest
        # games (40 min): v7 round 2 r2mb12 passed 14/3/0 of 17 with game 5 (a time-out) and 11, 17, 18 still running
        self.held, self.gone, self.next_g = {}, set(), 0
        self.disp = None
        self.sprt_t0 = None

    # ---------------------------------------------------------------- shell pieces
    def tgc(self, *args):
        return f"{self.env}{self.tg} " + " ".join(_q(a) for a in args)

    def base(self, host, owner):
        return self.D if owner == host else f"{self.D}/stage_in/{owner}"

    def rep_glob(self, g):
        return f"work/rc*[a-z]{g}_*.rep"      # a letter right before g: game 1 is rce1_ and never rce11_ (5 Nov bench: rc[a-z]*1_ took game 11's replay for game 1)

    # ---------------------------------------------------------------- tasks
    def game_task(self, g):
        def script(host, ad):
            return self.tgc("game", self.tag, self.level, self.model, self.n, g, ad) + f" {self.extra}"
        return D.Task(id=f"game:{g}", kind="game", cls="game", root=self.D, script=script,
                      check=lambda host, ad: adj_ok_cmd(g, ad, self.tgc("checkgame", self.tag, self.level, g, ad)),
                      final_check=lambda owner: (f"test -s {self.D}/rs/frag/g{g}.res.jsonl && (ls {self.D}/work/ | grep -Eq '^rc[a-z]+{g}_[0-9a-f]+\\.rep$' "
                                                 f"|| (grep -q '\"adjudicated\": \"' {self.D}/rs/frag/g{g}.res.jsonl && ! grep -q '\"clean_quit\": true' {self.D}/rs/frag/g{g}.res.jsonl))"),
                      cleanup=lambda host, ad: f"rm -f {self.D}/work/rc*[a-z]{g}_*; rm -f {self.D}/rs/frag/g{g}.res.jsonl",
                      prio=100, weight=W_GAME, timeout=3 * 3600,
                      backup=False)       # a game is as long as it is (same seed, same game on any host): a backup only burns a second slot; a hung host ends by the timeout

    def _rep_inputs(self, g):
        # (4 Nov) the .rep.wr.json sidecar travels with the replay (a re-simulation without it drifts at ~frame 4200 on nocheat+oil levels);
        # the $(ls ..) word is empty when there is none (easy), and the task script (sidecar_guard) fails loudly when the level needs one
        return lambda: [(self.owner[g], [self.rep_glob(g), f"$(ls {self.rep_glob(g)}.wr.json 2>/dev/null)"])]

    def _rep_var(self, host, g):
        b = self.base(host, self.owner[g])
        return (f"REP=$(ls {b}/work/ | grep -E '^rc[a-z]+{g}_[0-9a-f]+\\.rep$' | head -1); [ -n \"$REP\" ] || {{ echo no replay of game {g}; exit 1; }}; "
                f"REP={b}/work/$REP; ")

    def trace_task(self, g):
        def script(host, ad):
            return self._rep_var(host, g) + self.tgc("trace", self.tag, self.level, "$REP", ad).replace("'$REP'", "$REP")

        def check(host, ad):
            return self._rep_var(host, g) + self.tgc("checktrace", self.tag, self.level, "$REP", ad).replace("'$REP'", "$REP")
        return D.Task(id=f"trace:{g}", kind="trace", cls="post", root=self.D, script=script, check=check, inputs=self._rep_inputs(g),
                      owner=lambda host: self.owner[g], prio=30, weight=W_TRACE, timeout=3600,
                      final_check=lambda o: f"ls {self.D}/trace/ | grep -Eq '^bot_rc[a-z]+{g}_[0-9a-f]+\\.json$'")

    def extract_task(self, g):
        def script(host, ad):
            return self._rep_var(host, g) + self.tgc("extract", self.tag, self.level, g, "$REP", ad).replace("'$REP'", "$REP")
        return D.Task(id=f"extract:{g}", kind="extract", cls="post", root=self.D, script=script,
                      check=lambda host, ad: self.tgc("checkextract", self.tag, self.level, g, ad), inputs=self._rep_inputs(g),
                      owner=lambda host: self.owner[g], prio=40, weight=W_EXTRACT, timeout=3600,
                      final_check=lambda o: f"ls {self.D}/rs/npz/g{g}_*.npz >/dev/null && test -s {self.D}/rs/frag/g{g}.index.json")

    def score_task(self, owner, games):
        games = sorted(games)
        gid = ",".join(map(str, games))

        def script(host, ad):
            return self.tgc("score", self.tag, self.level, self.model, ad, self.base(host, owner), *games)

        def inputs():
            rels = []
            for g in games:
                rels += [f"rs/npz/g{g}_*.npz", f"rs/frag/g{g}.res.jsonl", f"rs/frag/g{g}.index.json"]
            return [(owner, rels)]
        return D.Task(id=f"score:{gid}", kind="score", cls="post", root=self.D, script=script,
                      check=lambda host, ad: self.tgc("checkscore", self.tag, self.level, ad, *games), inputs=inputs,
                      owner=lambda host: owner, prio=50, weight=W_SCORE_START + W_SCORE_GAME * len(games), timeout=3 * 3600,
                      final_check=lambda o: f"grep -c . {self.D}/rs/scored.jsonl >/dev/null")

    # ---------------------------------------------------------------- dependency rule
    def _flush(self, new):
        """Score chunks from the ready lists (under self.lock)."""
        for h in self.hosts:
            rdy = self.ready[h]
            size = self.chunk if self.games_left > 0 else CHUNK_TAIL
            while len(rdy) >= size or (rdy and self.games_left == 0 and self.extract_out[h] == 0):
                take, rdy[:] = rdy[:size], rdy[size:]
                new.append(self.score_task(h, take))

    # ---------------------------------------------------------------- SPRT mode (bot/sprt.py)
    def _row(self, g):
        """The result row of game g from the host that holds it (committed before on_final; rs/frag/g<g>.res.jsonl)."""
        rc, out = self.runner.quick(self.owner[g], f"cat {self.D}/rs/frag/g{g}.res.jsonl 2>/dev/null", 60)
        rows = [json.loads(x) for x in out.splitlines() if x.strip().startswith("{")]
        return rows[-1] if rows else None

    def existing_rows(self):
        """{game: (host, row)} of the games this tag already played, one row per seed, chosen by a rule fixed before any outcome is read:
        the first row in the file of the first host in HOST_RANK that has the seed (never the first to finish, never by won/lost/adjudicated).
        The same seed is deterministic, so a replay gives the same row; where it does not (adjudicated on one host, played out on another),
        the rule still picks one row and the others stay in their files for the audit.  A failed (never played) row does not count."""
        by_host = {}
        for h in self.hosts:
            rc, txt = self.runner.quick(h, f"cat {self.D}/res.jsonl 2>/dev/null", 120)
            rows = []
            for ln in txt.splitlines():
                if ln.strip().startswith("{"):
                    try:
                        rows.append(json.loads(ln))
                    except ValueError:
                        continue
            by_host[h] = rows
        return ST.pick_rows(by_host)[0]           # tools/score_tag.py: the one rule (HOST_RANK, never-played rows dropped before the choice)

    def _next_games(self, k):
        """k new game tasks while the test is undecided and fewer than cap+retries games were issued (a never-played game is replaced, not scored).
        A seed the tag already played (a resumed or resubmitted job) is not played again: its row goes straight into the held games."""
        new = []
        while k > 0 and not self.sprt.decision and self.sprt.n + len(self.held) + self.outstanding < self.sprt.cap                 and self.issued < self.sprt.cap + SPRT_SPARE:
            g = self.issued
            self.issued += 1
            if g in self.have:
                self.owner[g], self.held[g] = self.have[g]
                continue
            new.append(self.game_task(g))
            self.outstanding += 1
            k -= 1
        return new

    def sprt_start(self):
        self.outstanding = 0
        self.sprt_t0 = time.time()
        self.have = self.existing_rows()
        if self.have:
            self.log(f"sprt: {len(self.have)} games of this tag are already played ({sum(1 for h, _ in self.have.values())} rows, first of HOST_RANK per seed): not played again")
        new = self._next_games(self.wave)
        if self._consume():
            self.log(f"sprt: decided {self.sprt.decision} after {self.sprt.n} games from the rows already there")
            return []
        return new

    def _consume(self):
        """Feed the test the held games that are next in seed order; True once it has decided."""
        while not self.sprt.decision and (self.next_g in self.held or self.next_g in self.gone):
            g = self.next_g
            self.next_g += 1
            if g in self.gone:
                continue
            r = self.held.pop(g)
            self.scored[g] = r
            self.sprt.add(r.get("won"))
            self.log(f"sprt: game {g} {'WIN' if r.get('won') is True else 'LOSS' if r.get('won') is False else 'time-out'} "
                     f"W/L/T {self.sprt.w}/{self.sprt.l}/{self.sprt.t} LLR {self.sprt.llr:+.2f} ({time.time() - self.sprt_t0:.0f} s)"
                     + (f", {len(self.held)} later games waiting" if self.held else ""))
        return bool(self.sprt.decision)

    def sprt_final(self, t, ok):
        g = int(t.id.split(":")[1])
        self.outstanding -= 1
        if ok:
            self.owner[g] = t.owner_host or t.host
            r = self._row(g)
            why = None if r is None else self.V.row_failed(r) and "never played (length_s < 60 or sent 0)"
            if r is None:
                why = "no result row"
            if not why and not self.sprt.decision:
                self.held[g] = r
            elif why:
                self.invalid.append((g, why))
                self.gone.add(g)
                self.log(f"sprt: game {g} not scored: {why}")
        else:
            self.invalid.append((g, "task failed"))
            self.gone.add(g)
        if not self.sprt.decision and self._consume():
            self.log(f"sprt: decided {self.sprt.decision} after {self.sprt.n} games (seed order 0..{self.next_g - 1}), "
                     f"{time.time() - self.sprt_t0:.0f} s: stopping the rest")
            self.disp.abort()
            return []
        return self._next_games(1)

    def on_final(self, t, ok):
        if self.sprt is not None and t.kind == "game":
            with self.lock:
                return self.sprt_final(t, ok)
        new = []
        with self.lock:
            if t.kind == "game":
                self.games_left -= 1
                if ok:
                    g = int(t.id.split(":")[1])
                    self.owner[g] = t.owner_host or t.host
                    if self.post:
                        self.extract_out[self.owner[g]] += 1
                        new += [self.trace_task(g), self.extract_task(g)]
                else:
                    self.failed_games.add(int(t.id.split(":")[1]))
            elif t.kind == "extract":
                g = int(t.id.split(":")[1])
                self.extract_out[self.owner[g]] -= 1
                if ok:
                    self.ready[self.owner[g]].append(g)
            self._flush(new)
        return new

    # ---------------------------------------------------------------- start state (resume)
    def listing(self, h):
        scr = (f"cd {self.D} 2>/dev/null || exit 0; echo '@@REPS'; ls work/ 2>/dev/null | grep -E '^rc[a-z]+[0-9]+_[0-9a-f]+\\.rep$'; "
               f"echo '@@TRACE'; ls trace/ 2>/dev/null; echo '@@NPZ'; ls rs/npz/ 2>/dev/null | grep -E '^g[0-9]+_.*npz$'; "
               f"echo '@@SCORED'; grep -o '\"file\": \"g[0-9]*' rs/scored.jsonl 2>/dev/null | sort -u; echo '@@FRAG'; ls rs/frag 2>/dev/null")
        rc, out = self.runner.quick(h, scr, 120)
        sec, cur = {}, None
        for ln in out.splitlines():
            if ln.startswith("@@"):
                cur = ln[2:]
                sec[cur] = []
            elif cur:
                sec[cur].append(ln.strip())
        return sec

    def prepare(self):
        """Pre-flight on every host (parallel): the post step's files, imports and the tag's engine.  A host that fails it plays but posts nothing."""
        res = {}

        def one(h):
            rc, out = self.runner.quick(h, self.tgc("prep", self.tag, self.level, self.model), 900)
            res[h] = (rc, out.strip().splitlines()[-1] if out.strip() else "")
        th = [threading.Thread(target=one, args=(h,)) for h in self.hosts]
        [t.start() for t in th]
        [t.join() for t in th]
        return res

    def build(self):
        import re
        tasks = []
        have = {h: self.V.done_games(h, self.tag, self.level) for h in self.hosts}
        for h, gs in have.items():
            for g in gs:
                self.owner.setdefault(g, h)
        missing = [g for g in range(self.n) if g not in self.owner]
        self.games_left = len(missing)
        tasks += [self.game_task(g) for g in missing]
        if self.post:
            for h in self.hosts:
                sec = self.listing(h)
                reps = {}
                for f in sec.get("REPS", []):
                    m = re.fullmatch(r"rc[a-z]+(\d+)_[0-9a-f]+\.rep", f)
                    if m and int(m.group(1)) in have[h]:
                        reps[int(m.group(1))] = f[:-4]
                traced = {f for f in sec.get("TRACE", []) if f.startswith("bot_")}
                npz = {int(m.group(1)) for f in sec.get("NPZ", []) if (m := re.match(r"g(\d+)_", f))}
                frag = set(sec.get("FRAG", []))
                scored = {int(x.split('"g')[1]) for x in sec.get("SCORED", []) if '"g' in x}
                for g, rep in sorted(reps.items()):
                    self.owner[g] = h
                    if f"bot_{rep}.json" not in traced:
                        tasks.append(self.trace_task(g))
                    if g in npz and f"g{g}.res.jsonl" in frag and f"g{g}.index.json" in frag:
                        if g not in scored:
                            self.ready[h].append(g)
                    else:
                        if f"g{g}.res.jsonl" not in frag:       # rows from before the dispatcher: the fragment is made from res.jsonl
                            pat = '"game": %d[,}]' % g
                            self.runner.quick(h, f"cd {self.D} && mkdir -p rs/frag && grep -E {_q(pat)} res.jsonl | head -1 > rs/frag/g{g}.res.jsonl", 60)
                        self.extract_out[h] += 1
                        tasks.append(self.extract_task(g))
        new = []
        with self.lock:
            self._flush(new)
        tasks += new
        return tasks

    def run(self, job=None):
        pre = self.prepare() if (self.post or self.sprt is not None) else {}
        bad = {h: m for h, (rc, m) in pre.items() if rc}
        for h, m in bad.items():
            self.log(f"{h}: pre-flight failed, no post tasks there: {m}")
        if self.sprt is not None:
            with self.lock:
                tasks = self.sprt_start()
        else:
            tasks = self.build()
        caps = {"game": game_caps(self.par, self.hosts),
                "post": {h: (0 if h in bad or not self.post else CAPS_POST.get(h, 6)) for h in self.hosts}}
        start = {"game": dict(caps["game"]), "post": {h: min(caps["post"][h], START_POST.get(h, 3)) for h in self.hosts}}
        mins = {"game": {h: max(2, caps["game"][h] // 2) for h in self.hosts},
                "post": {h: max(1, start["post"][h] // 2) for h in self.hosts}}
        if D.SHARED is not None:
            return self._run_shared(tasks, bad)
        d = D.Dispatcher(self.hosts, self.runner, caps=caps, start=start, mins=mins, log_path=self.log_path, job=job,
                         label=f"gate {self.tag}: {self.level} (dispatcher)", backups=self.backups, adapt=self.adapt, window=self.window,
                         log=self.log, on_final=self.on_final)
        self.disp = d
        d.add(tasks)
        self.log(f"dispatcher: {len(tasks)} tasks to start with, hosts {self.hosts}, slots game {start['game']} post {start['post']}")
        rep = d.run()
        rep["pre_failed"] = bad
        rep["events"] = d.events
        rep["dispatcher"] = d
        return rep

    def _run_shared(self, tasks, bad):
        """Under the daemon: the tasks go into the ONE pool of the shared engine as a job (fair share with the other jobs, own stopping rule).  A host
        that is new to the engine joins it first.  Returns when the job is done, cancelled or its decision aborted it."""
        sh = D.SHARED
        jid = f"{getattr(D.CTX, 'job', None) or self.tag}:{self.V.level_dir(self.level)}"      # <daemon job>:<rung>: one job may play several rungs
        ev = getattr(D.CTX, "cancel", None)
        if ev is not None and ev.is_set():                          # cancelled between two rungs
            return {"done": 0, "failed": {}, "stats": {}, "events": [], "dispatcher": sh, "pre_failed": bad, "state": "cancelled"}
        for h in self.hosts:
            if h not in sh.hosts:
                c, st, mn = D.host_slots(h)
                sh.add_host(h, c, st, mn)
        ok_hosts = [h for h in self.hosts if not (self.post and h in bad)]
        self.disp = D.JobHandle(sh, jid)
        t0 = time.time()
        self.log(f"dispatcher: job {jid}: {len(tasks)} tasks queued in the shared engine, hosts {ok_hosts}")
        sh.submit_job(jid, tasks, on_final=self.on_final, prio=getattr(D.CTX, "prio", 0.0), weight=getattr(D.CTX, "weight", 1.0), hosts=ok_hosts,
                      label=f"{self.tag} {self.level}")
        state = sh.wait_job(jid)
        j = sh.jobs[jid]
        self.log(f"dispatcher: job {jid} {state} after {time.time() - t0:.0f} s")
        return {"done": j.n_done, "failed": {t.id: t.reason for t in sh._job_tasks(jid) if t.state == "failed"}, "stats": {},
                "events": [], "dispatcher": sh, "pre_failed": bad, "state": state}

    def finish(self):
        """post.done on every host with replays, written by task_gate.sh finish only when the counts match.  {host: reason} of the hosts that failed."""
        failed = {}
        for h in self.hosts:
            rc, out = self.runner.quick(h, f"ls {self.D}/work/*.rep 2>/dev/null | head -1", 60)
            if not out.strip():
                continue
            rc, out = self.runner.quick(h, self.tgc("finish", self.tag, self.level), 600)
            if rc:
                rc2, pd = self.runner.quick(h, f"cat {self.D}/post.done", 30)
                failed[h] = pd.strip() or f"finish rc={rc}: {out[-200:]}"
        return failed
