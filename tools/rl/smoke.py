"""System 3's plumbing smoke (docs/RL_PIPELINE.md): the learner on the PC GPU with learning rate 0 (through tools/train_local.py rl) and
actors on the hosts (bot.rl_actors, the dispatcher engine), for a fixed budget; then every process of the run is stopped and the hosts
are cleaned by exact pids. Nothing is learned: lr 0 and value-lr 0, and the learner's summary checks the weights are bit-identical.

    python tools/rl/smoke.py --name smoke1 --minutes 9 [--skip-prep] [--hosts hostc,hostd,hosta,hostb]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from bot import rl_actors as RA  # noqa: E402

MODEL = r"C:\WarRoomBot\checkpoints\v7\v7_s3w_last.pt"
PLAY = "--units-decode any --move-bias 1.39 --adjudicate --adjudicate-audit 0.1"   # the best play config (53% v Hard no-cheat + oil), adjudication on


def _kill_tree(p):
    if p is not None and p.poll() is None:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="tools/rl/smoke.py")
    ap.add_argument("--name", required=True)
    ap.add_argument("--hosts", default="hostc,hostd,hosta,hostb")
    ap.add_argument("--minutes", type=float, default=9.0, help="the actors' budget; the learner gets 1 more minute")
    ap.add_argument("--levels", default="hard_nocheat+oil")
    ap.add_argument("--T", type=int, default=64)
    ap.add_argument("--start", default="", help="host:slots,... for the actors (default bot.rl_actors.SMOKE_START)")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--play", default=PLAY)
    ap.add_argument("--skip-prep", action="store_true")
    ap.add_argument("--wait-lock-min", type=float, default=20.0)
    ap.add_argument("--learner-flags", default="", help="more bot.impala flags (lr stays 0)")
    a = ap.parse_args(argv)
    pc = os.path.join(RA.PC_RL, a.name)
    os.makedirs(pc, exist_ok=True)
    py = sys.executable
    hosts = a.hosts
    t0 = time.time()
    if not a.skip_prep:
        rc = subprocess.run([py, "-m", "bot.rl_actors", "prep", "--name", a.name, "--hosts", hosts], cwd=ROOT, timeout=3600).returncode
        if rc:
            print("smoke: prep failed", flush=True)
            return 2
    tree = json.load(open(os.path.join(pc, "prep.json")))["tree"]
    lflags = ["--model", a.model, "--hosts", hosts, "--remote-run", RA.rroot(a.name), "--tree", tree, "--lr", "0", "--value-lr", "0",
              "--device", "cuda"] + a.learner_flags.split()
    learner = subprocess.Popen([py, os.path.join(ROOT, "tools", "train_local.py"), "rl", "--run", pc, "--max-minutes", str(a.minutes + 1.0),
                                "--wait-lock-min", str(a.wait_lock_min), "--"] + lflags, cwd=ROOT, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
    actors = None
    try:
        log = os.path.join(pc, "learner.log")
        t_end = time.time() + a.wait_lock_min * 60 + 600         # the lock wait, then the first publish (a push of the weights to every host)
        while time.time() < t_end and learner.poll() is None:
            if os.path.isfile(log) and "[impala] published v" in open(log, encoding="utf-8", errors="replace").read():
                break
            time.sleep(5)
        else:
            print(f"smoke: the learner did not publish (rc {learner.poll()})", flush=True)
            return 3
        actors = subprocess.Popen([py, "-m", "bot.rl_actors", "run", "--name", a.name, "--hosts", hosts, "--minutes", str(a.minutes), "--T", str(a.T),
                                   "--levels", a.levels, "--extra", a.play] + (["--start", a.start] if a.start else []), cwd=ROOT,
                                  creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
        t_act = time.time() + a.minutes * 60 + 600
        while actors.poll() is None and time.time() < t_act:
            if learner.poll() is not None:                     # (smoke1) the learner stopped first: the games would only fill the spools
                print(f"smoke: the learner exited (rc {learner.returncode}) before the actors: stopping them", flush=True)
                open(os.path.join(pc, "STOP"), "w").close()     # the actors job polls it every 5 s
                try:
                    actors.wait(timeout=600)
                except subprocess.TimeoutExpired:
                    print("smoke: the actors did not stop in 10 min: killed", flush=True)
                break
            time.sleep(5)
        else:
            if actors.poll() is None:
                print("smoke: the actors job overran: killed", flush=True)
        open(os.path.join(pc, "STOP"), "w").close()              # the learner's clean stop: checkpoint, acks, summary
        try:
            learner.wait(timeout=300)
        except subprocess.TimeoutExpired:
            print("smoke: the learner did not stop: killed", flush=True)
    finally:
        _kill_tree(actors)
        _kill_tree(learner)
        cl = RA.clean(a.name, hosts.split(","))
        print("smoke: hosts cleaned " + json.dumps(cl), flush=True)
    print(f"smoke: done in {time.time() - t0:.0f} s; {os.path.join(pc, 'summary.json')}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
