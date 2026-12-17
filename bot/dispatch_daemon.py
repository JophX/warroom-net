"""ONE engine for all the hosts' work (5 Nov): a long-lived process that owns the one Dispatcher (bot/dispatch.py) and runs many jobs in it.

    python -m bot.dispatch_daemon [--hosts hostc,hostd,hosta,hostb]      # or: python tools/dispatch_submit.py start
    python tools/dispatch_submit.py submit --prio 0 --weight 1 -- --model M.pt --tag arm1 --sprt --baseline 0.10 ...   -> job id
    python tools/dispatch_submit.py status | cancel <job> [--kill] | host add|remove <host> | stop

A job is a `bot.v7_gate` command line (a gate arm, a scoring or extract run, a ladder), or `rl_actors run ...` (system 3's actors,
bot/rl_actors.py: one game per task, replaced as it ends): the daemon runs v7_gate.main(argv) (rl_actors.main) in a thread of its own
process, and GateDispatch.run() puts the tasks into the shared pool instead of making a private dispatcher (dispatch.SHARED).  Two jobs never own
hosts: every host slot takes the next task from the one pool, job by job in fair share (strict priority tier, then weight), so when a job ends
(an SPRT decision, the cap, a cancel) its slots go to the jobs that are still running at once.  Hosts join and leave a live run (`host add|remove`);
slot counts per host move only by measured throughput (the BBR-style controller), the class probe is never a cap.

Control: JSON lines over 127.0.0.1 (port in <state>/daemon.json).  Cancel lets running games finish and does not score them unless --kill."""
from __future__ import annotations

import argparse
import json
import os
import socketserver
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bot import dispatch as D  # noqa: E402

STATE = os.path.join(ROOT, "logs", "dispatch")
HOSTS_DEFAULT = "hostc,hostd,hosta,hostb"


class Router:
    """sys.stdout of the daemon: a job thread's prints go to its own log file, everything else to the daemon's own stdout."""

    def __init__(self, orig):
        self.orig = orig

    def write(self, s):
        f = getattr(D.CTX, "out", None)
        if f is not None:
            f.write(s)
            f.flush()
            return len(s)
        return self.orig.write(s)

    def flush(self):
        f = getattr(D.CTX, "out", None)
        (f or self.orig).flush()

    def __getattr__(self, k):
        return getattr(self.orig, k)


def spec_key(argv):
    """(model, level, extra, tree) of a bot.v7_gate command line: two jobs with the same key measure the same thing (5 Nov: it09a_hard_c and
    it09a_hard_c2 ran together, one submitted by a worker, one by me, and the backlog added a third copy of each rb spec).  The tag is not part of it."""
    d = {}
    for i, x in enumerate(argv):
        if x in ("--model", "--level", "--extra", "--tree") and i + 1 < len(argv):
            d[x] = argv[i + 1]
        elif x.startswith("--extra=") or x.startswith("--tree="):
            d[x.split("=")[0]] = x.split("=", 1)[1]
    d["--extra"] = " ".join(d.get("--extra", "").split())
    d["--tree"] = (d.get("--tree") or "")[:7]
    return (d.get("--model", ""), d.get("--level", ""), d["--extra"], d["--tree"])


class Daemon:
    def __init__(self, hosts, state=STATE, runner=None, window=120.0, adapt=True, main=None, game_start=0, progress_ctl=False):
        self.state = state
        if not isinstance(sys.stdout, Router):
            sys.stdout = Router(sys.stdout)
        os.makedirs(os.path.join(state, "jobs"), exist_ok=True)
        pctl = None
        if progress_ctl:                    # flag --progress-controller: game slots follow measured progress (bot/slot_ctl.py), last-known-good capacity kept in <state>/capacity.json
            from bot import slot_ctl
            pctl = slot_ctl.ProgressSlots(os.path.join(state, "capacity.json"))
        self.disp = D.Dispatcher([], runner or D.SSHRunner(), caps={}, start={}, mins={}, window=window, adapt=adapt, serve=True, pctl=pctl,
                                 log_path=os.path.join(state, f"daemon_{int(time.time())}.jsonl"), log=lambda *a: None)
        D.SHARED = self.disp
        self.game_start = game_start          # >0: every host starts (and its floor is) this many game slots; the controller still moves them by throughput
        for h in hosts:
            self.add_host(h)
        self.jobs = {}                      # daemon job id -> record
        self.archive = []                   # records replaced by a resubmit under the same name (`submit --replace`)
        self.lock = threading.Lock()
        self.n = 0
        self.main = main                    # f(argv) -> rc (default bot.v7_gate.main); a test injects its own
        self.engine = threading.Thread(target=self.disp.run, daemon=True)
        self.engine.start()

    def add_host(self, h):
        c, st, mn = D.host_slots(h)
        if self.game_start > 0:
            st["game"], mn["game"] = self.game_start, min(mn["game"], self.game_start)
        self.disp.add_host(h, c, st, mn)
        self._restore_overrides(h)

    # ------------------------------------------------------------------ slot overrides survive a restart
    # (5 Nov) `slots HOST CLS 0` drains a host for a deploy; a restart used to give the slots back and a game could land mid-deploy.
    def _ovr_path(self):
        return os.path.join(self.state, "slots_override.json")

    def _ovr_load(self):
        try:
            with open(self._ovr_path(), encoding="utf-8") as f:
                return {k: int(v) for k, v in json.load(f).items()}
        except (OSError, ValueError, TypeError):
            return {}

    def _ovr_set(self, host, cls, n):
        o = self._ovr_load()
        if n == "auto":
            o.pop(f"{host}/{cls}", None)
        else:
            o[f"{host}/{cls}"] = int(n)
        tmp = self._ovr_path() + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(o, f)
        os.replace(tmp, self._ovr_path())

    def _restore_overrides(self, host):
        for k, n in self._ovr_load().items():
            h, _, cls = k.partition("/")
            if h == host:
                try:
                    self.disp.set_slots(h, cls, n)
                except KeyError:
                    pass

    # ------------------------------------------------------------------ jobs
    def _save(self):
        """jobs.json: every job's argv, state and suspect flag, so a restarted daemon resumes the unfinished ones (see resume).  Under self.lock."""
        rows = [{"job": r["job"], "argv": r["argv"], "prio": r["prio"], "weight": r["weight"], "suspect": r.get("suspect", ""),
                 "state": "running" if r["state"] in ("running", "interrupted") else r["state"]} for r in self.jobs.values()]
        tmp = os.path.join(self.state, "jobs.json.tmp")
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(rows, f, indent=1)
            os.replace(tmp, os.path.join(self.state, "jobs.json"))
        except OSError:
            pass

    def resume(self):
        """After a restart: every job jobs.json says was still running is submitted again under its own name.  Its tag's finished games are
        listed on the hosts (GateDispatch.build: done_games), so only the missing games are queued; a game that was running at the restart is played again."""
        try:
            with open(os.path.join(self.state, "jobs.json"), encoding="utf-8") as f:
                rows = json.load(f)
        except (OSError, ValueError):
            return []
        out = []
        for r in rows:
            if r.get("state") == "running" and r["job"] not in self.jobs:
                out.append(self.submit(r["argv"], r.get("prio", 0), r.get("weight", 1), r["job"], suspect=r.get("suspect", "")))
        return out

    def mark_suspect(self, jid, why):
        """Every result of the job so far is SUSPECT until cleared (why = ''): the status shows it and no verdict of the job may be reported."""
        with self.lock:
            self.jobs[jid]["suspect"] = why
            self._save()
        return why

    def submit(self, argv, prio=0.0, weight=1.0, name="", replace=False, suspect=""):
        with self.lock:
            self.n += 1
            jid = name or f"j{self.n}"
            if not replace and spec_key(argv)[0]:
                twin = next((r["job"] for r in self.jobs.values() if r["state"] == "running" and spec_key(r["argv"]) == spec_key(argv)), None)
                if twin:
                    self.n -= 1
                    raise ValueError(f"same spec (model, level, extra, tree) as the live job {twin}: cancel it, or use --replace")
            if jid in self.jobs:
                old = self.jobs[jid]
                if not replace or old["state"] == "running":
                    raise ValueError(f"duplicate job {jid}" + (" (still running: cancel it first)" if replace else " (--replace archives a finished one)"))
                old["archived_as"] = f"{jid}.old{len(self.archive) + 1}"
                self.archive.append(self.jobs.pop(jid))
            rec = {"job": jid, "argv": list(argv), "prio": prio, "weight": weight, "state": "running", "rc": None, "result": "",
                   "t0": time.time(), "t_end": None, "log": os.path.join(self.state, "jobs", f"{jid.replace(os.sep, '_')}.log"),
                   "cancel": threading.Event(), "suspect": suspect}
            self.jobs[jid] = rec
            self._save()
        threading.Thread(target=self._run, args=(rec,), daemon=True).start()
        return jid

    def _run(self, rec):
        f = open(rec["log"], "a", encoding="utf-8")
        flock = threading.Lock()

        def joblog(*a):
            with flock:
                f.write(" ".join(str(x) for x in a) + "\n")
                f.flush()
        joblog(f"--- daemon run started {time.strftime('%H:%M:%S')} (a restarted daemon appends to the same log)")
        D.CTX.out, D.CTX.log, D.CTX.job, D.CTX.prio, D.CTX.weight, D.CTX.cancel = f, joblog, rec["job"], rec["prio"], rec["weight"], rec["cancel"]
        rc = 1
        try:
            main, argv = self.main, rec["argv"]
            if main is None and argv and argv[0] == "rl_actors":      # (system 3) the RL actors: `submit -- rl_actors run --name N ...`
                from bot import rl_actors
                main, argv = rl_actors.main, argv[1:]
            elif main is None:
                from bot import v7_gate
                main = v7_gate.main
            rc = main(argv) or 0
        except SystemExit as e:
            rc = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
            if not isinstance(e.code, int) and e.code is not None:
                joblog(str(e.code))
        except BaseException as e:      # a job that dies must say why, and must not take the daemon with it
            import traceback
            joblog("job crashed: " + "".join(traceback.format_exception(e))[-1500:])
        finally:
            f.flush()
            D.CTX.out = None
            try:
                lines = [x for x in open(rec["log"], encoding="utf-8").read().splitlines() if x.strip()]
                lines = lines[max([i for i, x in enumerate(lines) if x.startswith("--- daemon run started")] or [-1]) + 1:]     # this run only
            except OSError:
                lines = []
            res = next((x for x in reversed(lines) if x.startswith("SPRT")), lines[-1] if lines else "")
            if rec["cancel"].is_set() and not res.startswith("SPRT"):
                res = "cancelled during setup"     # not the crash trace of a half-built job
            with self.lock:
                rec["rc"], rec["result"], rec["t_end"] = rc, res, time.time()
                if rec.get("interrupted"):          # `stop --keep`: not finished; jobs.json still says running, the next daemon resumes it
                    rec["state"] = "interrupted"
                else:
                    rec["state"] = "cancelled" if rec["cancel"].is_set() else ("done" if rc == 0 else "failed")
                    self._save()
            f.close()

    def engine_jobs(self, jid):
        return [j for j in self.disp.jobs if j == jid or j.startswith(jid + ":")]

    def cancel(self, jid, kill=False):
        with self.lock:
            rec = self.jobs.get(jid)
            if rec is None:
                raise KeyError(jid)
            rec["cancel"].set()
        for ej in self.engine_jobs(jid):
            self.disp.cancel_job(ej, kill=kill)
        return "cancelled"

    def status(self, jid=None):
        eng = {j["job"]: j for j in self.disp.job_status()}
        out = []
        with self.lock:
            for rec in self.jobs.values():
                if jid and rec["job"] != jid:
                    continue
                ej = [eng[k] for k in eng if k == rec["job"] or k.startswith(rec["job"] + ":")]
                row = {k: rec[k] for k in ("job", "state", "rc", "prio", "weight", "result", "log")}
                row["suspect"] = rec.get("suspect", "")
                if row["suspect"]:
                    row["result"] = f"SUSPECT ({row['suspect']}): " + row["result"]
                row.update(secs=round((rec["t_end"] or time.time()) - rec["t0"]), argv=" ".join(rec["argv"])[:200],
                           pending=sum(e["pending"] for e in ej), running=sum(e["running"] for e in ej), done=sum(e["done"] for e in ej),
                           failed=sum(e["failed"] for e in ej))
                by = {}
                for e in ej:
                    for h, n in e["running_by_host"].items():
                        by[h] = by.get(h, 0) + n
                row["running_by_host"] = by
                out.append(row)
        return {"jobs": out, "hosts": self.disp.host_status()}

    def active(self):
        with self.lock:
            return [r["job"] for r in self.jobs.values() if r["state"] == "running"]

    def stop(self, force=False, keep=False):
        """keep=True: a restart that keeps the jobs.  Running attempts are killed (no orphan games), the jobs are marked interrupted, not cancelled,
        and the next daemon resumes them from jobs.json (only the games not yet scored are played again)."""
        act = self.active()
        if keep:
            with self.lock:
                for r in self.jobs.values():
                    if r["state"] == "running":
                        r["interrupted"] = True
                self._save()
            for j in act:
                self.cancel(j, kill=True)
            t_end = time.time() + 180
            while any(r["state"] == "running" for r in self.jobs.values()) and time.time() < t_end:
                time.sleep(0.2)
            self.disp.close()
            self.engine.join(timeout=180)
            return {"ok": True, "kept": act}
        if act and not force:
            return {"ok": False, "why": f"jobs still running: {act}; cancel them or use force"}
        for j in act:
            self.cancel(j, kill=True)
        self.disp.close()
        self.engine.join(timeout=180)
        return {"ok": True}

    # ------------------------------------------------------------------ wire
    def handle(self, req):
        op = req.get("op")
        if op == "submit":
            argv = req.get("argv") or []
            if not argv:
                return {"ok": False, "why": "no argv"}
            return {"ok": True, "job": self.submit(argv, float(req.get("prio", 0)), float(req.get("weight", 1)), req.get("name", ""),
                                                   bool(req.get("replace")))}
        if op == "slots":
            r = self.disp.set_slots(req["host"], req["cls"], req["n"])
            self._ovr_set(req["host"], req["cls"], req["n"])
            return {"ok": True, "slots": r}
        if op == "suspect":
            return {"ok": True, "suspect": self.mark_suspect(req["job"], req.get("why", ""))}
        if op == "status":
            return dict(ok=True, **self.status(req.get("job")))
        if op == "cancel":
            return {"ok": True, "state": self.cancel(req["job"], bool(req.get("kill")))}
        if op == "host":
            h = req["host"]
            if req["action"] == "add":
                self.add_host(h)
            else:
                self.disp.remove_host(h, bool(req.get("kill")))
            return {"ok": True, "hosts": self.disp.host_status()}
        if op == "stop":
            return self.stop(bool(req.get("force")), bool(req.get("keep")))
        return {"ok": False, "why": f"unknown op {op}"}


class _H(socketserver.StreamRequestHandler):
    def handle(self):
        try:
            req = json.loads(self.rfile.readline().decode())
            try:
                resp = self.server.daemon.handle(req)
            except Exception as e:
                resp = {"ok": False, "why": f"{type(e).__name__}: {e}"}
        except Exception as e:
            resp = {"ok": False, "why": f"bad request: {e}"}
        self.wfile.write((json.dumps(resp) + "\n").encode())
        if req.get("op") == "stop" and resp.get("ok"):
            threading.Thread(target=self.server.shutdown, daemon=True).start()


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def serve(daemon, port=0, state=STATE):
    srv = Server(("127.0.0.1", port), _H)
    srv.daemon = daemon
    info = os.path.join(state, "daemon.json")
    with open(info, "w") as f:
        json.dump({"port": srv.server_address[1], "pid": os.getpid(), "started": time.strftime("%Y-%m-%d %H:%M:%S")}, f)
    try:
        srv.serve_forever()
    finally:
        try:
            os.remove(info)
        except OSError:
            pass


def call(op, state=STATE, timeout=600, **kw):
    """Client side: one request to the running daemon."""
    import socket
    with open(os.path.join(state, "daemon.json")) as f:
        port = json.load(f)["port"]
    with socket.create_connection(("127.0.0.1", port), timeout=timeout) as s:
        s.sendall((json.dumps(dict(kw, op=op)) + "\n").encode())
        return json.loads(s.makefile().readline())


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m bot.dispatch_daemon", description=__doc__.split("\n\n")[0])
    ap.add_argument("--hosts", default=HOSTS_DEFAULT)
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--state", default=STATE)
    ap.add_argument("--game-start", type=int, default=0, help="start every host at this many game slots (a smoke test with little capacity)")
    ap.add_argument("--window", type=float, default=120.0, help="seconds per throughput window of the slot controller")
    ap.add_argument("--progress-controller", action="store_true", help="game slots follow measured progress (game seconds per second), not completions")
    a = ap.parse_args(argv)
    os.makedirs(a.state, exist_ok=True)
    d = Daemon([h for h in a.hosts.split(",") if h], a.state, window=a.window, game_start=a.game_start, progress_ctl=a.progress_controller)
    print(f"dispatch daemon up: hosts {a.hosts}, state {a.state}", flush=True)
    for j in d.resume():
        print(f"resumed job {j}", flush=True)
    serve(d, a.port, a.state)
    return 0


if __name__ == "__main__":
    sys.exit(main())
