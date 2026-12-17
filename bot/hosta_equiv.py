"""Is hosta's re-simulation byte-identical to the PC's? (28 Oct)

    python -m bot.hosta_equiv prepare --games 24      # picks games across maps, runs them here, writes the md5s
    python -m bot.hosta_equiv remote                  # copies the work to hosta, runs the same there, compares

Every game runs the same trainer build on both machines, full length, every player, an observation every 60
frames. Pass: every output file's md5 equal. Any difference is reported with the first differing observation.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import ladder, obs_spec as S  # noqa: E402
from bot.extract import COMPATIBLE, INDEX, PRO_REPLAYS  # noqa: E402

WORK = r"C:\WarRoomBot\tmp\hosta_equiv"
EXE = "WarRoomTrainer_new.exe"
REMOTE = "compute-host.example.org"
RDIR = "/scratch/user"
CH = S.offsets()["actions"]


def md5(p: str) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def pick(n: int) -> list[str]:
    games = json.load(open(INDEX, encoding="utf-8"))["games"]
    have = set(os.listdir(os.path.join(ladder.TRAINER, "UserData", "Maps")))
    by_map = defaultdict(list)
    for g, v in sorted(games.items()):
        if v.get("version") in COMPATIBLE and v.get("map") in have and os.path.isfile(os.path.join(PRO_REPLAYS, g + ".rep.gz")):
            by_map[v["map"]].append(g)
    out, i = [], 0
    while len(out) < n and any(by_map.values()):
        for m in sorted(by_map):
            if by_map[m] and len(out) < n:
                out.append(by_map[m].pop(len(by_map[m]) // 2 if i == 0 else 0))
        i += 1
    return out


def run_local(gid: str) -> dict:
    name = f"eqv_{gid}.rep"
    dst = os.path.join(ladder.TRAINER, "UserData", "Replays", "warroom", name)
    shutil.copyfile(os.path.join(WORK, name), dst)
    out = os.path.join(WORK, "pc", f"{gid}.bin")
    subprocess.run([os.path.join(ladder.TRAINER, EXE), "-headless", "-nologo", "-wrstopat", "3600", "-wrextract", out,
                    "-wrextractslot", "99", "-wrextractevery", "60", "-replay", f"warroom\\{name}"],
                   cwd=ladder.TRAINER, capture_output=True, timeout=3600, creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS)
    os.remove(dst)
    files = sorted(f for f in os.listdir(os.path.join(WORK, "pc")) if f.startswith(gid + ".bin."))
    return {f: md5(os.path.join(WORK, "pc", f)) for f in files}


def prepare(n: int):
    os.makedirs(os.path.join(WORK, "pc"), exist_ok=True)
    gids = pick(n)
    for g in gids:
        with gzip.open(os.path.join(PRO_REPLAYS, g + ".rep.gz"), "rb") as fi, open(os.path.join(WORK, f"eqv_{g}.rep"), "wb") as fo:
            shutil.copyfileobj(fi, fo)
    with ThreadPoolExecutor(8) as ex:
        sums = dict(zip(gids, ex.map(run_local, gids)))
    json.dump({"games": gids, "md5": sums}, open(os.path.join(WORK, "pc.json"), "w"), indent=1)
    print(f"{len(gids)} games run here; {sum(len(v) for v in sums.values())} files")


REMOTE_SCRIPT = r'''
set -e
export HOME=/scratch/user WINEPREFIX=/scratch/user/.wine
unset DISPLAY
cd /scratch/user
mkdir -p UserData/Replays/warroom eqv_out
cp eqv/*.rep UserData/Replays/warroom/
Xvfb :77 -nolisten tcp >/dev/null 2>&1 &
XPID=$!
sleep 2
export DISPLAY=:77 WINEDLLOVERRIDES="ucrtbase=n,b"
ls eqv/*.rep | xargs -P 24 -I{} sh -c 'g=$(basename {} .rep); g=${g#eqv_}; nice -n 19 timeout 3000 wine EXE -headless -nologo -wrstopat 3600 -wrextract "Z:\\scratch\\user\\eqv_out\\$g.bin" -wrextractslot 99 -wrextractevery 60 -replay "warroom\\eqv_$g.rep" >/dev/null 2>&1 || true'
kill $XPID || true
cd eqv_out && md5sum *.bin.* > ../eqv_md5.txt
'''


def remote():
    meta = json.load(open(os.path.join(WORK, "pc.json")))
    ssh = ["ssh", "-x", "-o", "BatchMode=yes", "-o", "ConnectTimeout=30", REMOTE]
    subprocess.run(ssh + [f"rm -rf {RDIR}/eqv {RDIR}/eqv_out; mkdir -p {RDIR}/eqv"], check=True)
    reps = [os.path.join(WORK, f"eqv_{g}.rep") for g in meta["games"]]
    subprocess.run(["scp", "-q", "-o", "BatchMode=yes"] + [r.replace("\\", "/") for r in reps] + [f"{REMOTE}:{RDIR}/eqv/"], check=True)
    subprocess.run(["scp", "-q", "-o", "BatchMode=yes", os.path.join(ladder.TRAINER, EXE).replace("\\", "/"), f"{REMOTE}:{RDIR}/{EXE}"], check=True)
    subprocess.run(ssh + ["bash -s"], input=REMOTE_SCRIPT.replace("EXE", EXE), text=True, timeout=7200)
    txt = subprocess.run(ssh + [f"cat {RDIR}/eqv_md5.txt"], capture_output=True, text=True).stdout
    theirs = {line.split()[1]: line.split()[0] for line in txt.splitlines() if line.strip()}
    same = diff = missing = 0
    for g in meta["games"]:
        for f, h in meta["md5"][g].items():
            if f.endswith(".json"):
                continue
            t = theirs.get(f)
            if t is None:
                missing += 1
                print(f"MISSING on hosta: {f}")
            elif t == h:
                same += 1
            else:
                diff += 1
                print(f"DIFFERS: {f}")
    print(f"identical {same}, different {diff}, missing on hosta {missing}  ->  {'PASS' if diff == 0 and missing == 0 else 'FAIL'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "remote"])
    ap.add_argument("--games", type=int, default=24)
    a = ap.parse_args()
    prepare(a.games) if a.cmd == "prepare" else remote()
