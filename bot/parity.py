"""The M1 parity gate: one replay, two ways, byte-identical observations.

A: headless re-simulation (no window, no client: how the dataset is extracted).
B: the normal game loop with the client running (how the model sees live games): the replay played by a take-over
   drill whose moment is after the compared span, so nothing is taken over.
Both write the observation of one player every N frames through -wrextract (the same builder). Every frame must
match byte for byte; the first difference is reported by region and field.

    python -m bot.parity --replays 10 --every 300 --minutes 10
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import time

import numpy as np

os.environ.setdefault("WARROOM_DATA", r"D:\WarRoomEngine\wrdata")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import ladder, obs_spec as S  # noqa: E402
from bot.exactness import PRO_REPLAYS, STORE  # noqa: E402

OFF = S.offsets()
CHUNK = OFF["actions"]
OUT = r"D:\WarRoomEngine\bot\parity"
REGIONS = [("header", 0), ("entities", OFF["entities"]), ("ids", OFF["ids"]), ("planes", OFF["planes"]),
           ("scalars", OFF["scalars"]), ("order_mask", OFF["order_mask"]), ("unit_mask", OFF["unit_mask"]),
           ("buildable", OFF["buildable"]), ("buildable_by", OFF["buildable_by"]), ("end", CHUNK)]


def where(offset: int) -> str:
    for (name, start), (_, end) in zip(REGIONS, REGIONS[1:]):
        if start <= offset < end:
            if name == "entities":
                k = (offset - start) // 4
                return f"entities row {k // S.ENTITY_FLOATS} field {S.ENTITY[k % S.ENTITY_FLOATS]}"
            return f"{name} byte {offset - start}"
    return f"byte {offset}"


def run(exe: str, args: list[str], timeout: float = 900) -> int:
    p = subprocess.Popen([exe] + args, cwd=ladder.TRAINER, creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        return p.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        p.kill()
        return -1


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m bot.parity")
    ap.add_argument("--replays", type=int, default=10)
    ap.add_argument("--every", type=int, default=300)
    ap.add_argument("--minutes", type=float, default=10)
    ap.add_argument("--exe", default=os.path.join(ladder.TRAINER, "WarRoomTrainer.exe"))
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args(argv)
    with open(STORE, encoding="utf-8") as f:
        verdicts = json.load(f)["games"]
    exact = [k[4:] for k, v in verdicts.items() if k.startswith("pro_") and not v.get("error")
             and os.path.isfile(os.path.join(PRO_REPLAYS, k[4:] + ".rep.gz"))]
    games = random.Random(args.seed).sample(exact, args.replays)
    os.makedirs(OUT, exist_ok=True)
    stop_frame = int(args.minutes * 3600)
    total = same = 0
    t0 = time.time()
    import gzip
    for gid in games:
        name = f"par_{gid}.rep"
        dst = os.path.join(ladder.TRAINER, "UserData", "Replays", "warroom", name)
        with gzip.open(os.path.join(PRO_REPLAYS, gid + ".rep.gz"), "rb") as fi, open(dst, "wb") as fo:
            shutil.copyfileobj(fi, fo)
        res = {}
        for slot in (0, 1):
            a = os.path.join(OUT, f"{gid}_{slot}_headless.bin")
            b = os.path.join(OUT, f"{gid}_{slot}_client.bin")
            ext = ["-wrextract", None, "-wrextractslot", str(slot), "-wrextractevery", str(args.every)]
            run(args.exe, ["-headless", "-nologo", "-wrstopat", str(args.minutes * 60)] + [a if x is None else x for x in ext]
                + ["-replay", f"warroom\\{name}"])
            drill = {"title": "parity", "takeover": {"replay": f"warroom\\{name}", "frame": stop_frame + 600},
                     "holograms": False, "steps": [], "session": os.path.join(OUT, f"{gid}_{slot}.session.json")}
            dp = os.path.join(OUT, f"{gid}_{slot}.drill.json")
            with open(dp, "w", encoding="utf-8") as f:
                json.dump(drill, f)
            run(args.exe, ["-wrdrill", dp, "-nologo", "-win", "-xres", "800", "-yres", "600", "-wrhidden", "-noaudio",
                           "-wrquitafter", str(args.minutes * 60 + 5)] + [b if x is None else x for x in ext])
            A = np.fromfile(a, np.uint8) if os.path.isfile(a) else np.zeros(0, np.uint8)
            B = np.fromfile(b, np.uint8) if os.path.isfile(b) else np.zeros(0, np.uint8)
            na, nb = len(A) // CHUNK, len(B) // CHUNK
            n = min(na, nb, stop_frame // args.every)
            ok, first = 0, None
            for i in range(n):
                x, y = A[i * CHUNK:(i + 1) * CHUNK], B[i * CHUNK:(i + 1) * CHUNK]
                if np.array_equal(x, y):
                    ok += 1
                elif first is None:
                    off = int(np.flatnonzero(x != y)[0])
                    first = f"frame {(i + 1) * args.every if False else int.from_bytes(bytes(x[16:20]), 'little')}: {where(off)}"
            total += n
            same += ok
            res[slot] = (ok, n, first)
        os.remove(dst)
        print(f"{gid}: " + "; ".join(f"player {s}: {ok}/{n} identical" + (f" (first difference {fst})" if fst else "")
                                      for s, (ok, n, fst) in res.items()), flush=True)
    print(f"parity: {same}/{total} observations identical across {len(games)} replays in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    sys.exit(main())
