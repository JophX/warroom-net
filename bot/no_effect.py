"""Proof by the engine that a left-out click did nothing (28 Oct, the 100% rule for gate 2).

Training leaves out human orders that keep_rows (imitate.py) judges to have had no effect in the game. That judgement
is my code, and my code can be wrong (a rally point on an unfinished building was "no effect": it isn't). So the engine
decides: re-simulate the replay without every left-out order (WARROOM_DROP_CMDS) and compare the observations with
the normal run, byte for byte. Identical: none of them changed anything anyone could see. Different: bisect the list
down to the orders that mattered, each one a bug in the judgement, reported with its reason.

    python -m bot.no_effect <extraction folder> [--games 20]

A positive control runs first: removing a game's first train order (a Dozer) must change the result.
"""
from __future__ import annotations

import argparse
import glob
import gzip
import hashlib
import os
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import ladder  # noqa: E402
from bot.extract import PRO_REPLAYS, decisions  # noqa: E402
from bot.imitate import keep_rows  # noqa: E402
from warroom.replay import read_replay  # noqa: E402

WORK = r"C:\WarRoomBot\tmp\no_effect"
EXE = os.path.join(ladder.TRAINER, "WarRoomTrainer.exe")


def run(gid: str, drop: list, tag: str) -> tuple[str, int]:
    """Re-simulate without the given orders; the md5 of every player's observations and the last frame reached."""
    name = f"ne_{gid}.rep"
    out = os.path.join(WORK, f"{gid}_{tag}.bin")
    dfile = os.path.join(WORK, f"{gid}_{tag}.drop")
    with open(dfile, "w") as f:
        f.write("\n".join(f"{d['frame']} {d['player']} {d['raw']} {d['occ']}" for d in drop))
    env = {**os.environ, "WARROOM_DROP_CMDS": dfile}
    subprocess.run([EXE, "-headless", "-nologo", "-wrstopat", "3600", "-wrextract", out, "-wrextractslot", "99",
                    "-wrextractevery", "30", "-replay", f"warroom\\{name}"], cwd=ladder.TRAINER, env=env,
                   capture_output=True, timeout=3600, creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS)
    h = hashlib.md5()
    last = 0
    for p in sorted(glob.glob(out + ".[0-9]")):
        b = open(p, "rb").read()
        h.update(b)
        if len(b) >= 111296:
            last = max(last, int(np.frombuffer(b[-111296:][16:20], np.uint32)[0]))
    for p in glob.glob(out + "*") + [dfile]:
        os.remove(p)
    return h.hexdigest(), last


def excluded(gid: str, folder: str, rep) -> list:
    """The orders training leaves out for this game, both players, each with its reason."""
    decs = decisions(rep)
    out = []
    for p in sorted(glob.glob(os.path.join(folder, f"{gid}_*.npz"))):
        d = np.load(p)
        player = int(d["player"])
        fset = set(d["frame"].astype(int).tolist())
        mine = [x for x in decs if x["player"] == player and x["frame"] in fset]
        if len(mine) != len(d["type"]):
            continue
        _, _, reason = keep_rows(d, d["type"].astype(np.int64), reasons=True)
        for x, r in zip(mine, reason):
            if r:
                out.append({**x, "reason": r})
    return out


def one_game(gid: str, folder: str) -> dict:
    name = f"ne_{gid}.rep"
    dst = os.path.join(ladder.TRAINER, "UserData", "Replays", "warroom", name)
    with gzip.open(os.path.join(PRO_REPLAYS, gid + ".rep.gz"), "rb") as fi, open(dst, "wb") as fo:
        shutil.copyfileobj(fi, fo)
    try:
        rep = read_replay(dst)
        ex = excluded(gid, folder, rep)
        base, last = run(gid, [], "base")
        res = {"game": gid, "excluded": len(ex), "reasons": Counter(x["reason"] for x in ex), "last": last}
        if not ex:
            res["verdict"] = "nothing left out"
            return res
        h, _ = run(gid, ex, "all")
        if h == base:
            res["verdict"] = "proven: none had an effect"
            return res
        # bisect to the orders that mattered
        culprits, todo = [], [ex]
        while todo:
            part = todo.pop()
            hp, _ = run(gid, part, f"b{len(culprits)}_{len(todo)}")
            if hp == base:
                continue
            if len(part) == 1:
                culprits.append(part[0])
                continue
            todo += [part[: len(part) // 2], part[len(part) // 2:]]
        res["verdict"] = f"{len(culprits)} had an effect"
        res["culprits"] = [f"frame {c['frame']} player {c['player']} {c['type']} ({c['reason']}) args {str(c['args'])[:80]}"
                           for c in culprits]
        return res
    finally:
        if os.path.isfile(dst):
            os.remove(dst)


def control(gid: str) -> bool:
    """Removing the game's first train order must change what happens, or the drop mechanism proves nothing."""
    name = f"ne_{gid}.rep"
    dst = os.path.join(ladder.TRAINER, "UserData", "Replays", "warroom", name)
    with gzip.open(os.path.join(PRO_REPLAYS, gid + ".rep.gz"), "rb") as fi, open(dst, "wb") as fo:
        shutil.copyfileobj(fi, fo)
    try:
        first = next(x for x in decisions(read_replay(dst)) if x["type"] == "queue_unit")
        base, _ = run(gid, [], "cbase")
        again, _ = run(gid, [], "cagain")
        dropped, _ = run(gid, [first], "cdrop")
        print(f"positive control on {gid}: same run twice identical {base == again}; without its first train order "
              f"({first['frame']}, player {first['player']}) different {dropped != base}", flush=True)
        return base == again and dropped != base
    finally:
        os.remove(dst)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m bot.no_effect")
    ap.add_argument("folder")
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--parallel", type=int, default=8)
    a = ap.parse_args(argv)
    os.makedirs(WORK, exist_ok=True)
    gids = sorted({os.path.basename(p).split("_")[0] for p in glob.glob(os.path.join(a.folder, "*.npz"))})[: a.games]
    if not control(gids[0]):
        print("POSITIVE CONTROL FAILED: the drop mechanism can't be trusted; stopping")
        return 1
    tot = Counter()
    bad = []
    with ThreadPoolExecutor(a.parallel) as ex:
        for r in ex.map(lambda g: one_game(g, a.folder), gids):
            print(f"{r['game']}: {r['excluded']} left out {dict(r['reasons'])} -> {r['verdict']}", flush=True)
            tot.update(r["reasons"])
            bad += [f"{r['game']}: {c}" for c in r.get("culprits", [])]
    import json
    with open(os.path.join(WORK, "culprits.json"), "w", encoding="utf-8") as f:
        json.dump(bad, f, indent=0)
    print(f"\n{len(gids)} games, {sum(tot.values())} orders left out {dict(tot)}; had an effect after all: {len(bad)}"
          f" (all of them: {os.path.join(WORK, 'culprits.json')})")
    by_reason = defaultdict(int)
    for b in bad:
        by_reason[b.split("(")[1].split(")")[0]] += 1
    print("wrongly left out, by reason:", dict(by_reason))
    for b in bad[:40]:
        print("   ", b)
    return 0


if __name__ == "__main__":
    sys.exit(main())
