"""Run a command while holding C:\WarRoomBot\gpu_train.lock (waits up to --wait s): probes and smokes that use > 1 GB commit.
  python tools/with_gpu_lock.py [--wait 600] -- <cmd> [args]"""
import argparse
import atexit
import json
import os
import subprocess
import sys
import time

import psutil

LOCK = os.path.join(os.environ.get("WARROOM_BOT_DIR", r"C:\WarRoomBot"), "gpu_train.lock")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait", type=float, default=600)
    ap.add_argument("--tag", default="probe")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    deadline = time.time() + a.wait
    while True:
        try:
            fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            with os.fdopen(fd, "w") as f:
                json.dump({"pid": os.getpid(), "ctime": psutil.Process().create_time(), "out": a.tag}, f)
            break
        except FileExistsError:
            try:
                j = json.load(open(LOCK))
                if not (psutil.pid_exists(j["pid"]) and abs(psutil.Process(j["pid"]).create_time() - j["ctime"]) < 2):
                    os.remove(LOCK)
                    continue
            except Exception:
                pass
            if time.time() > deadline:
                print(f"with_gpu_lock: {LOCK} still held after {a.wait:.0f} s", file=sys.stderr)
                return 3
            time.sleep(5)
    atexit.register(lambda: os.path.isfile(LOCK) and json.load(open(LOCK)).get("pid") == os.getpid() and os.remove(LOCK))
    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main())
