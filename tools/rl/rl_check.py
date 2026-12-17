"""System 3's version check during an RL run (docs/RL_PIPELINE.md, "Staged RL run"; the run plan of 4 Nov).

Every version the learner registered (<run>/registered.jsonl, written by `bot.impala --register-every N`) gets a short SPRT gate:
bot.v7_gate --sprt, --games games v --level, through the dispatch daemon, so it shares the hosts with the actors. A check is "under"
when its win rate is more than --margin below --baseline. --strikes checks under in a row write the run's STOP, which stops the learner
(train_local rl) and the actors (bot.rl_actors). When the checks fall behind, the newest unchecked version is checked and the older
ones are skipped (counted). One line per check goes to <run>/checks.jsonl.

    python tools/rl/rl_check.py --run C:\\WarRoomBot\\rl\\rl1 --tree <sha> [--baseline 0.53] [--games 12] [--margin 0.15] [--strikes 2]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

RES = re.compile(r"W/L/T (\d+)/(\d+)/(\d+) of (\d+)")
PLAY = "--units-decode any --move-bias 1.39"


def read_jsonl(p: str) -> list:
    try:
        with open(p) as f:
            return [json.loads(x) for x in f if x.strip()]
    except OSError:
        return []


class Checker:
    def __init__(self, a, call=None, log=print, sleep=time.sleep):
        self.a, self.log, self.sleep = a, log, sleep
        if call is None:
            from bot import dispatch_daemon as DD
            call = lambda cmd, **kw: DD.call(cmd, a.state, **kw)
        self.call = call
        self.reg_path, self.chk_path = os.path.join(a.run, "registered.jsonl"), os.path.join(a.run, "checks.jsonl")
        self.stop_path = os.path.join(a.run, "STOP")
        old = read_jsonl(self.chk_path)
        self.checked = {r["v"] for r in old}
        self.strikes = 0
        for r in old:                                   # a restarted checker keeps the run's strike count
            self.strikes = self.strikes + 1 if r.get("under") else (0 if r.get("rate") is not None else self.strikes)
        self.skipped = 0

    def pending(self) -> list:
        return [r for r in read_jsonl(self.reg_path) if r.get("rc") == 0 and r["v"] not in self.checked]

    def gate_argv(self, rec: dict) -> list:
        a = self.a
        model = rec["archive"] if rec.get("archive") and os.path.isfile(rec["archive"]) else rec["path"]
        return ["--model", model, "--tag", f"{a.tag}_s{rec['v']}", "--sprt", "--baseline", str(a.baseline), "--sprt-cap", str(a.games),
                "--sprt-min-games", str(a.games), "--level", a.level, "--extra", a.extra, "--tree", a.tree, "--no-open", "--no-bats"] +             (["--play-exe", a.play_exe] if getattr(a, "play_exe", "") else [])

    def check(self, rec: dict) -> dict:
        a = self.a
        r = self.call("submit", argv=self.gate_argv(rec), prio=a.prio, weight=a.weight, name=f"{a.tag}_chk_s{rec['v']}")
        out = {"v": rec["v"], "md5": rec["md5"], "name": rec.get("name"), "t0": round(time.time(), 1)}
        if not r.get("ok"):
            out.update(state="refused", why=r.get("why"), rate=None, under=False)
        else:
            out["job"] = r["job"]
            t_end = time.time() + a.check_timeout_min * 60
            row = {"state": "running"}
            while time.time() < t_end:
                row = self.call("status", job=r["job"])["jobs"][0]
                if row["state"] != "running":
                    break
                self.sleep(a.poll_s)
            m = RES.search(row.get("result") or "")
            out.update(state=row["state"], result=(row.get("result") or "")[:300])
            if m and row["state"] == "done":
                w, l, t, n = map(int, m.groups())
                rate = w / max(1, n)
                out.update(w=w, l=l, t=t, n=n, rate=round(rate, 4), under=rate < a.baseline - a.margin)
            else:
                out.update(rate=None, under=False)      # no result is no evidence either way: the strike count is kept
        if out["rate"] is not None:
            self.strikes = self.strikes + 1 if out["under"] else 0
        out.update(strikes=self.strikes, t1=round(time.time(), 1))
        with open(self.chk_path, "a") as f:
            f.write(json.dumps(out) + "\n")
        self.checked.add(rec["v"])
        self.log(f"rl_check: v{rec['v']} {out['state']} rate {out.get('rate')} ({out.get('w')}/{out.get('n')}) "
                 f"under {out['under']}, strikes {self.strikes}/{a.strikes}")
        if self.strikes >= a.strikes:
            why = (f"rl_check: {self.strikes} checks in a row more than {a.margin:.2f} under the baseline {a.baseline:.2f} "
                   f"(last v{rec['v']}: {out.get('w')}/{out.get('n')})")
            with open(os.path.join(a.run, "STOP_REASON"), "a") as f:
                f.write(why + "\n")
            open(self.stop_path, "w").close()
            self.log(why + ": STOP written")
        return out

    def step(self) -> dict | None:
        p = self.pending()
        if not p:
            return None
        p.sort(key=lambda r: r["v"])
        for r in p[:-1]:                                # behind: only the newest version is checked
            self.checked.add(r["v"])
            self.skipped += 1
        return self.check(p[-1])

    def run(self) -> int:
        a = self.a
        t0 = time.time()
        while True:
            if os.path.exists(self.stop_path):
                self.log("rl_check: the run's STOP exists: done")
                return 0
            s = os.path.join(a.run, "summary.json")
            if os.path.isfile(s) and os.path.getmtime(s) > t0:
                self.log("rl_check: the learner ended (summary.json): done")
                return 0
            if self.step() is None:
                self.sleep(a.poll_s)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="tools/rl/rl_check.py", description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", required=True, help="the learner's run folder on the PC (registered.jsonl, STOP)")
    ap.add_argument("--tree", required=True, help="the commit the gate's hosts run (the actors' tree)")
    ap.add_argument("--tag", default="", help="gate tag prefix (default rl_<run folder>)")
    ap.add_argument("--baseline", type=float, default=0.53, help="the init model's win rate v --level with the play config")
    ap.add_argument("--games", type=int, default=12)
    ap.add_argument("--margin", type=float, default=0.15)
    ap.add_argument("--strikes", type=int, default=2)
    ap.add_argument("--level", default="hard_nocheat+oil")
    ap.add_argument("--extra", default=PLAY, help="the play config (refusal_count flags), as the actors play")
    ap.add_argument("--play-exe", default="", help="the gate's play exe (v7_gate --play-exe; the a6 protocol's WarRoomTrainer_aggro6.exe); '' = the gate's default")
    ap.add_argument("--prio", type=float, default=0.0)
    ap.add_argument("--weight", type=float, default=1.0)
    ap.add_argument("--state", default="", help="the dispatch daemon's state folder (default bot.dispatch_daemon.STATE)")
    ap.add_argument("--poll-s", type=float, default=30.0)
    ap.add_argument("--check-timeout-min", type=float, default=120.0)
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    a.tag = a.tag or "rl_" + os.path.basename(os.path.normpath(a.run))
    if not a.state:
        from bot import dispatch_daemon as DD
        a.state = DD.STATE
    return Checker(a).run()


if __name__ == "__main__":
    sys.exit(main())
