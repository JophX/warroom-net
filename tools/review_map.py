"""Launch the OFFLINE War Room Trainer into a skirmish on one map so the user can judge it, one map at a time.

    python tools/review_map.py --list                 the candidate maps and their review status
    python tools/review_map.py "[NoMoney] 1v1 Survival"   launch it (you play USA vs one Easy AI), then asks valid y/n

Never the live game or GeneralsOnline: it starts C:\\WarRoomBot\\Trainer\\WarRoomTrainer.exe with a "-wrdrill" file
(the trainer's own skirmish: map, your faction and start spot, one stock AI). It refuses to start while a GeneralsOnline
process is running. Answers are saved atomically to C:\\WarRoomBot\\data\\map_review.json ({map: {"valid": bool, "note"}}).
Nothing else is launched; close the game window (or Alt+F4) to get the question.
"""
import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import dataset, ladder  # noqa: E402

REVIEW = r"C:\WarRoomBot\data\map_review.json"
OUT = r"C:\WarRoomBot\data\map_review_drills"


def load() -> dict:
    try:
        return json.load(open(REVIEW, encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def folder_of(name: str) -> str | None:
    root = os.path.join(ladder.TRAINER, "UserData", "Maps")
    return next((d for d in os.listdir(root) if d.lower() == name.lower()), None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("map", nargs="?")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--faction", default="FactionAmerica")
    ap.add_argument("--ai", default="FactionAmerica", help="the AI's faction")
    ap.add_argument("--cash", type=int, default=10000)
    a = ap.parse_args()
    done = load()
    cands = list(dataset.LOW_ECON_MAPS) + [m for m in dataset.CXN_MAPS if m not in dataset.LOW_ECON_MAPS]
    if a.list or not a.map:
        for m in cands:
            print(f"{'ok ' if done.get(m, {}).get('valid') else 'NO ' if m in done else '-- '}{m}  {'(no .map file here)' if not folder_of(m) else ''}")
        return 0
    if ladder.user_playing():
        print("GeneralsOnline is open: not launching (the live game is never touched).")
        return 1
    fo = folder_of(a.map)
    if not fo:
        print("no map folder for", a.map)
        return 1
    os.makedirs(OUT, exist_ok=True)
    drill = {"title": f"map review: {a.map}", "map": f"UserData\\Maps\\{fo}\\{fo}.map", "faction": a.faction, "you_slot": 0,
             "start": 0, "color": 0, "cash": a.cash, "steps": [], "holograms": False, "seed": 1,
             "ais": [{"slot": 1, "level": "easy", "faction": a.ai, "start": 1, "color": 1}]}
    dp = os.path.join(OUT, "".join(c if c.isalnum() else "_" for c in a.map) + ".drill.json")
    tmp = dp + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(drill, f, indent=1)
    os.replace(tmp, dp)
    exe = os.path.join(ladder.TRAINER, "WarRoomTrainer.exe")
    print("launching", exe, "on", fo, "- close the game window when done")
    subprocess.run([exe, "-wrdrill", dp, "-nologo", "-win", "-xres", "1280", "-yres", "720"], cwd=ladder.TRAINER)
    ans = input("valid map? [y/n] ").strip().lower()
    done[a.map] = {"valid": ans.startswith("y"), "note": input("note (optional): ").strip()}
    tmp = REVIEW + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(done, f, indent=1)
    os.replace(tmp, REVIEW)
    return 0


if __name__ == "__main__":
    sys.exit(main())
