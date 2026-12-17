"""wait_for.py --timeout SECS [--every SECS] (--pid-alive PID | -- <test command>)
Ends 0 when the command succeeds (or the PID has exited).  The timeout is mandatory: on timeout prints TIMEOUT and exits 2."""
import argparse
import os
import subprocess
import sys
import time


def alive(pid):
    if os.name == "nt":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
        return str(pid) in out
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeout", type=float, required=True)
    ap.add_argument("--every", type=float, default=5)
    ap.add_argument("--pid-alive", type=int)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    cmd = [c for c in a.cmd if c != "--"] if a.cmd and a.cmd[0] == "--" else a.cmd
    if a.pid_alive is None and not cmd:
        ap.error("need --pid-alive PID or -- <command>")
    end = time.time() + a.timeout
    while True:
        if a.pid_alive is not None:
            if not alive(a.pid_alive):
                print(f"EXITED {a.pid_alive}")
                return 0
        elif subprocess.run(cmd, shell=len(cmd) == 1, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
            print("OK")
            return 0
        if time.time() >= end:
            print("TIMEOUT")
            return 2
        time.sleep(a.every)


if __name__ == "__main__":
    sys.exit(main())
