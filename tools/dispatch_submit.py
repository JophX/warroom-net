"""Client of the one dispatch engine (bot/dispatch_daemon.py).

    python tools/dispatch_submit.py start [--hosts a,b,c]                 start the daemon (detached) if it is not running
    python tools/dispatch_submit.py submit [--prio P] [--weight W] [--name N] [--wait] -- <bot.v7_gate arguments>    -> prints the job id
    python tools/dispatch_submit.py submit --spec job.json                 {"argv": [...], "prio": 0, "weight": 1, "name": "arm1"}
    python tools/dispatch_submit.py status [JOB]
    python tools/dispatch_submit.py cancel JOB [--kill]                    running games finish and are not scored, unless --kill
    python tools/dispatch_submit.py host add|remove HOST [--kill]          a host joins / leaves the live run
    python tools/dispatch_submit.py stop [--force]
"""
import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bot import dispatch_daemon as DD  # noqa: E402


def running(state):
    try:
        DD.call("status", state, timeout=10)
        return True
    except Exception:
        return False


def start(state, hosts, window, game_start=0, progress=False):
    if running(state):
        print("daemon already running")
        return 0
    os.makedirs(state, exist_ok=True)
    log = open(os.path.join(state, "daemon.out"), "ab")
    kw = {"creationflags": 0x08000000 | 0x00000200} if os.name == "nt" else {"start_new_session": True}     # CREATE_NO_WINDOW | NEW_PROCESS_GROUP (DETACHED_PROCESS left console children such as git hanging, 5 Nov)
    subprocess.Popen([sys.executable, "-m", "bot.dispatch_daemon", "--hosts", hosts, "--state", state, "--window", str(window), "--game-start", str(game_start)] + (["--progress-controller"] if progress else []), cwd=ROOT,
                     stdin=subprocess.DEVNULL, stdout=log, stderr=log, **kw)
    for _ in range(60):
        time.sleep(0.5)
        if running(state):
            print("daemon up")
            return 0
    print("daemon did not come up; see daemon.out")
    return 1


def fmt(st):
    for j in st["jobs"]:
        by = ",".join(f"{h}:{n}" for h, n in sorted(j["running_by_host"].items()))
        print(f"{j['job']:12s} {j['state']:9s} prio {j['prio']:g} w {j['weight']:g}  pending {j['pending']} running {j['running']} ({by}) done {j['done']} "
              f"failed {j['failed']}  {j['secs']} s\n    {j['result'] or j['argv']}")
    for h, c in st["hosts"].items():
        print(f"  {h:9s} " + "  ".join(f"{k} {v['running']}/{v['slots']}" for k, v in c.items()))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state", default=DD.STATE)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("start")
    p.add_argument("--hosts", default=DD.HOSTS_DEFAULT)
    p.add_argument("--window", type=float, default=120.0)
    p.add_argument("--game-start", type=int, default=0)
    p.add_argument("--progress-controller", action="store_true", help="game slots follow measured progress (bot/slot_ctl.py)")
    p = sub.add_parser("submit")
    p.add_argument("--prio", type=float, default=0.0)
    p.add_argument("--weight", type=float, default=1.0)
    p.add_argument("--name", default="")
    p.add_argument("--spec", default="")
    p.add_argument("--wait", action="store_true")
    p.add_argument("--replace", action="store_true", help="a finished/failed/cancelled job of the same --name is archived and this one takes the name")
    p.add_argument("args", nargs=argparse.REMAINDER)
    p = sub.add_parser("status")
    p.add_argument("job", nargs="?")
    p = sub.add_parser("cancel")
    p.add_argument("job")
    p.add_argument("--kill", action="store_true")
    p = sub.add_parser("host")
    p.add_argument("action", choices=["add", "remove"])
    p.add_argument("host")
    p.add_argument("--kill", action="store_true")
    p = sub.add_parser("stop")
    p.add_argument("--force", action="store_true")
    p.add_argument("--keep", action="store_true", help="restart that keeps the jobs: attempts are killed, jobs.json keeps them, the next start resumes them")
    p = sub.add_parser("slots", help="slots HOST CLS N|auto : live override of a host's slot count (pinned against the controller)")
    p.add_argument("host")
    p.add_argument("cls", choices=["game", "post"])
    p.add_argument("n")
    p = sub.add_parser("suspect", help="suspect JOB WHY : flag every result of the job as suspect (empty WHY clears it)")
    p.add_argument("job")
    p.add_argument("why", nargs="?", default="")
    a = ap.parse_args(argv)
    if a.cmd == "start":
        return start(a.state, a.hosts, a.window, a.game_start, a.progress_controller)
    if a.cmd == "submit":
        spec = json.load(open(a.spec)) if a.spec else {"argv": [x for x in a.args if x != "--"], "prio": a.prio, "weight": a.weight, "name": a.name}
        spec["replace"] = bool(a.replace or spec.get("replace"))
        r = DD.call("submit", a.state, **spec)
        if not r["ok"]:
            print("refused:", r["why"])
            return 1
        print(r["job"])
        while a.wait:
            time.sleep(5)
            row = DD.call("status", a.state, job=r["job"])["jobs"][0]
            if row["state"] != "running":
                print(f"{row['state']} rc={row['rc']}: {row['result']}")
                return 0 if row["state"] == "done" else 1
        return 0
    if a.cmd == "status":
        fmt(DD.call("status", a.state, job=a.job))
    elif a.cmd == "cancel":
        print(DD.call("cancel", a.state, job=a.job, kill=a.kill))
    elif a.cmd == "host":
        print(DD.call("host", a.state, action=a.action, host=a.host, kill=a.kill))
    elif a.cmd == "stop":
        print(DD.call("stop", a.state, force=a.force, keep=a.keep))
    elif a.cmd == "slots":
        print(DD.call("slots", a.state, host=a.host, cls=a.cls, n=a.n if a.n == "auto" else int(a.n)))
    elif a.cmd == "suspect":
        print(DD.call("suspect", a.state, job=a.job, why=a.why))
    return 0


if __name__ == "__main__":
    sys.exit(main())
