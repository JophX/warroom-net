"""Bring hosta's extracted games to the PC's dataset (28 Oct).

    python -m bot.hosta_sync            # once; run it again (or --every 300) as hosta finishes more

A game hosta finished to the end (verified by the real game's own sync checks) is final: its files and its .done
marker come over, and the PC's extraction skips it. A game hosta had to cut at a drift point: its files come over
(exact up to the cut, checked row by row against the PC on 28 Oct) but no marker, so the PC still re-runs it at full
length and replaces them. Files the PC already has from its own run are never overwritten.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tarfile
import time

REMOTE = "compute-host.example.org"
RDIR = "/scratch/user/x_v4"            # 29 Oct night: the v4 view (x_v3: v3, x_all: v2)
LOCAL = r"C:\WarRoomBot\data\all_maps_v4"
TMP = r"C:\WarRoomBot\tmp\hosta_sync.tgz"
SSH = ["ssh", "-x", "-o", "BatchMode=yes", "-o", "ConnectTimeout=30", REMOTE]


def once() -> str:
    have_done = {f[:-5] for f in os.listdir(LOCAL) if f.endswith(".done")}
    have_npz = {f.split("_")[0] for f in os.listdir(LOCAL) if f.endswith(".npz")}
    # on hosta: every finished game, and whether it was cut
    out = subprocess.run(SSH + [f"cd {RDIR} && grep -L drifted *.done | sed 's/.done$//' | sort; echo ---; "
                                f"grep -l drifted *.done | sed 's/.done$//' | sort"], capture_output=True, text=True, timeout=300).stdout
    full_s, cut_s = out.split("---")
    full = [g for g in full_s.split() if g not in have_done]
    cut = [g for g in cut_s.split() if g not in have_done and g not in have_npz]
    if not full and not cut:
        return "nothing new"
    names = [f"{g}.done" for g in full] + [f"{g}_*.npz" for g in full + cut]
    listing = os.path.join(os.path.dirname(TMP), "hosta_sync_list.txt")
    with open(listing, "w", newline="\n") as f:
        f.write("\n".join(names))
    subprocess.run(["scp", "-q", "-o", "BatchMode=yes", listing, f"{REMOTE}:{RDIR}/../sync_list.txt"], check=True, timeout=300)
    subprocess.run(SSH + [f"cd {RDIR} && tar -czf ../sync.tgz $(cat ../sync_list.txt) 2>/dev/null; true"], timeout=1800)
    subprocess.run(["scp", "-q", "-o", "BatchMode=yes", f"{REMOTE}:{RDIR}/../sync.tgz", TMP.replace("\\", "/")], check=True, timeout=3600)
    n = 0
    with tarfile.open(TMP) as t:
        for m in t.getmembers():
            dst = os.path.join(LOCAL, m.name)
            g = m.name.split("_")[0].split(".")[0]
            if g in have_done:
                continue                       # the PC's own run of it is final
            t.extract(m, LOCAL)
            n += 1
    os.remove(TMP)
    return f"{len(full)} finished and {len(cut)} cut games, {n} files"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m bot.hosta_sync")
    ap.add_argument("--every", type=int, default=0, help="seconds between syncs (0: once)")
    a = ap.parse_args(argv)
    while True:
        print(time.strftime("%H:%M"), once(), flush=True)
        if not a.every:
            return 0
        time.sleep(a.every)


if __name__ == "__main__":
    sys.exit(main())
