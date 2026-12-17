#!/usr/bin/env python3
"""READ-ONLY tap of a live system-3 RL run on one host: the data of the privileged critic's offline go/no-go (DESIGN_NOTES, 5 Nov).

The RL run's own files are only ever READ: each new whole segment in <run>/spool_<host>/in/*.seg (bot/segment.py writes them by a
.tmp rename, so a visible .seg is whole; its header's body_bytes / body_md5 are checked anyway) and the newest complete lines of each
running game's <run>/stage/*/work/*.session.json.samples.jsonl (both sides' ground truth, written by the engine every 30 game s; a
torn last line is never copied). A source file is opened, read whole and closed at once, so nothing here can delay its deletion.
Nothing is moved, renamed or deleted in the run's folders; copies go to OUT (own folder, written by a .tmp rename) only.

    nice -n 19 python3 critic_tap.py --run /scratch/user/rl/rlz1 --out /scratch/user/critic/tap/rlz1 --max-s 5400 --min-free-gb 12

Stops at --max-s, on OUT/STOP, when the /scratch filesystem has less than --min-free-gb free, or when the run folder is gone.
Standard library only.
"""
import argparse
import glob
import hashlib
import json
import os
import shutil
import socket
import sys
import time


def seg_ok(blob: bytes) -> bool:
    """The segment's own checksum (bot/segment.decode's rule, without unpickling)."""
    try:
        i = blob.index(b"\n")
        h = json.loads(blob[:i])
        raw = blob[i + 1:]
        return h.get("fmt") == 1 and len(raw) == h.get("body_bytes") and hashlib.md5(raw).hexdigest() == h.get("body_md5")
    except Exception:
        return False


def read_whole(path: str):
    try:
        with open(path, "rb") as f:
            return f.read()
    except OSError:
        return None


def complete_lines(blob: bytes) -> bytes:
    """Only lines that end in a newline and parse as JSON (a line being appended is left for the next poll)."""
    out = []
    for ln in blob.split(b"\n")[:-1]:          # the part after the last newline is never complete
        if not ln.strip():
            continue
        try:
            json.loads(ln)
        except ValueError:
            break                              # a torn line: stop here, take the rest next time
        out.append(ln + b"\n")
    return b"".join(out)


def put(dst_dir: str, name: str, data: bytes) -> None:
    tmp = os.path.join(dst_dir, "." + name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, os.path.join(dst_dir, name))


def free_gb(path: str) -> float:
    return shutil.disk_usage(path).free / 2 ** 30


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-s", type=float, default=5400.0)
    ap.add_argument("--min-free-gb", type=float, default=12.0)
    ap.add_argument("--poll-s", type=float, default=2.0)
    a = ap.parse_args(argv)
    host = socket.gethostname().split(".")[0]
    spool = os.path.join(a.run, f"spool_{host}", "in")
    seg_dir, smp_dir = os.path.join(a.out, "seg"), os.path.join(a.out, "samples")
    os.makedirs(seg_dir, exist_ok=True)
    os.makedirs(smp_dir, exist_ok=True)
    with open(os.path.join(a.out, "tap.pid"), "w") as f:
        f.write(str(os.getpid()))
    have = set(n for n in os.listdir(seg_dir) if n.endswith(".seg"))
    bad: dict = {}
    smp_len: dict = {}
    st = {"host": host, "run": a.run, "t0": time.time(), "segs": len(have), "seg_bytes": 0, "seg_bad": 0, "seg_vanished": 0,
          "samples_files": 0, "samples_updates": 0, "polls": 0, "why": ""}
    t_end = time.time() + a.max_s
    last_actors = 0.0
    why = ""
    while True:
        if time.time() >= t_end:
            why = "max-s"
        elif os.path.exists(os.path.join(a.out, "STOP")):
            why = "STOP file"
        elif free_gb(a.out) < a.min_free_gb:
            why = f"free space under {a.min_free_gb} GB"
        elif not os.path.isdir(a.run):
            why = "run folder gone"
        if why:
            break
        st["polls"] += 1
        try:
            names = sorted(n for n in os.listdir(spool) if n.endswith(".seg") and not n.startswith("."))
        except OSError:
            names = []
        for n in names:
            if n in have or bad.get(n, 0) >= 3:
                continue
            blob = read_whole(os.path.join(spool, n))
            if blob is None:
                st["seg_vanished"] += 1                 # acked and deleted between the listing and the read: missed, counted
                have.add(n)
                continue
            if not seg_ok(blob):
                bad[n] = bad.get(n, 0) + 1
                st["seg_bad"] += 1
                continue
            put(seg_dir, n, blob)
            have.add(n)
            st["segs"] += 1
            st["seg_bytes"] += len(blob)
        for p in glob.glob(os.path.join(a.run, "stage", "*", "work", "*.session.json.samples.jsonl")):
            key = os.path.basename(os.path.dirname(os.path.dirname(p))) + "__" + os.path.basename(p)
            blob = read_whole(p)
            if blob is None:
                continue
            good = complete_lines(blob)
            if len(good) > smp_len.get(key, 0):
                put(smp_dir, key, good)
                if key not in smp_len:
                    st["samples_files"] += 1
                smp_len[key] = len(good)
                st["samples_updates"] += 1
        if time.time() - last_actors >= 30.0:
            blob = read_whole(os.path.join(a.run, "actors.jsonl"))
            if blob is not None:
                put(a.out, "actors.jsonl", complete_lines(blob))
            last_actors = time.time()
            st["t"] = time.time()
            st["free_gb"] = round(free_gb(a.out), 1)
            put(a.out, "tap_status.json", json.dumps(st).encode())
        time.sleep(a.poll_s)
    blob = read_whole(os.path.join(a.run, "actors.jsonl"))
    if blob is not None:
        put(a.out, "actors.jsonl", complete_lines(blob))
    st["why"], st["t"] = why, time.time()
    put(a.out, "tap_status.json", json.dumps(st).encode())
    print(f"critic_tap {host}: stopped ({why}): {st}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
