"""Watch a real game from one player's seat (29 Oct): what does a player actually get told during a game?

    python -m bot.seat_watch 4454211 --seat 0          # the player in slot 0
    python -m bot.seat_watch 4454211 --seat 1 --every 30

The trainer replays the game with the local player switched to that player (the game's own switch: fog, radar,
announcer and superweapon timers are theirs), the control bar on screen, and films one frame every `--every` game
seconds. Every announcer line and radar blip that player gets is logged with its frame (WARROOM_UI_LOG), so the list
of what a player is told is complete, not only what the frames happen to show. Output: C:\\WarRoomBot\\seat\\<game>_<seat>.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import extract as X, ladder, reel  # noqa: E402

WINE = os.name != "nt"
OUT = os.environ.get("WARROOM_SEAT_OUT", r"C:\WarRoomBot\seat")
EXE = os.environ.get("WARROOM_TRAINER_EXE", "WarRoomTrainer.exe")

def wpath(p: str) -> str:
    return "Z:" + os.path.abspath(p).replace("/", "\\") if WINE else p
RADAR = {1: "construction", 2: "upgrade", 3: "under attack", 4: "information", 5: "beacon", 6: "infiltration",
         7: "battle plan", 8: "stealth discovered", 9: "stealth neutralized", 10: "fake"}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m bot.seat_watch")
    ap.add_argument("game")
    ap.add_argument("--seat", type=int, default=0, help="the player's slot in the game")
    ap.add_argument("--every", type=float, default=30, help="game seconds between frames")
    ap.add_argument("--camera", default="1200,1200", help="world x,y the camera looks at (the radar shows the whole map)")
    a = ap.parse_args(argv)
    if not WINE and ladder.user_playing():
        print("GeneralsOnline is running: close it first.")
        return 1
    game = json.load(open(X.INDEX, encoding="utf-8"))["games"][a.game]
    rep = os.path.join(ladder.TRAINER, "UserData", "Replays", "warroom", f"seat_{a.game}.rep")
    with gzip.open(os.path.join(X.PRO_REPLAYS, a.game + ".rep.gz"), "rb") as fi, open(rep, "wb") as fo:
        shutil.copyfileobj(fi, fo)
    r = X.read_replay(rep)
    occupied = [s.index for s in r.slots if s.kind not in ("closed", "open")]
    player = X.SLOT_PLAYER + occupied.index(a.seat)          # the engine's player index of that slot
    me = next((p for p in game["players"] if p.get("slot") == a.seat), {})
    out = os.path.join(OUT, f"{a.game}_{a.seat}")
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    cx, cy = (float(v) for v in a.camera.split(","))
    step = int(a.every * 60)
    end = int(game["dur"] * 60)
    # and one near the end, so the game plays (and is heard) to its end: a 5-min game with --every 600 had no frame
    # at all and played nothing (seat_check, 30 Oct)
    frames = sorted(set(range(step, end, step)) | {max(60, end - 60)})
    segs = [{"from": f, "to": f + 1, "every": 1, "path": [[f, cx, cy]]} for f in frames]
    drill = {"title": "seat", "map": os.path.join("UserData", "Maps", game["map"], game["map"] + ".map"), "faction": "FactionAmerica",
             "observer": True, "you_slot": 0, "holograms": False, "steps": [],
             "capture": {"replay": f"warroom\\seat_{a.game}.rep", "segments": segs, "view_as": player, "ui": True}}
    dp = os.path.join(out, "seat.drill.json")
    json.dump(drill, open(dp, "w"), indent=1)
    os.makedirs(reel.SHOTS, exist_ok=True)
    for n in os.listdir(reel.SHOTS):
        if n.startswith("wrcap_"):
            os.remove(os.path.join(reel.SHOTS, n))
    log = os.path.join(out, "told.tsv")
    print(f"{a.game} ({game['map']}, {game['dur'] // 60} min): the seat of {me.get('name')} ({me.get('side')}), "
          f"engine player {player}; {len(segs)} frames", flush=True)
    cmd = [os.path.join(ladder.TRAINER, EXE), "-wrdrill", wpath(dp), "-nologo", "-win", "-xres", "1280", "-yres", "720",
           "-wrhidden", "-noaudio"]
    if WINE:
        cmd = ["nice", "-n", "19", "wine", EXE] + cmd[1:]
    subprocess.run(cmd, cwd=ladder.TRAINER, timeout=7200, env={**os.environ, "WARROOM_UI_LOG": wpath(log)},
                   **({} if WINE else {"creationflags": subprocess.BELOW_NORMAL_PRIORITY_CLASS}))
    shots = sorted(n for n in os.listdir(reel.SHOTS) if n.startswith("wrcap_"))
    for k, n in enumerate(shots[::2]):                       # each one-frame segment films two: the first is kept
        t = (k + 1) * a.every
        shutil.move(os.path.join(reel.SHOTS, n), os.path.join(out, f"t{int(t) // 60:02d}m{int(t) % 60:02d}s.jpg"))
    for n in os.listdir(reel.SHOTS):
        if n.startswith("wrcap_"):
            os.remove(os.path.join(reel.SHOTS, n))
    os.remove(rep)
    told = []
    if os.path.isfile(log):
        for line in open(log):
            p = line.rstrip("\n").split("\t")
            t = int(p[0]) / 60
            what = p[2] if p[1] == "eva" else f"radar: {RADAR.get(int(p[2]), p[2])} at ({p[3]}, {p[4]}) for {p[5]} s"
            told.append(f"{int(t) // 60:2d}:{int(t) % 60:02d}  {what}")
    with open(os.path.join(out, "told.txt"), "w") as f:
        f.write("\n".join(told) + "\n")
    print(f"{len(shots[::2])} frames, {len(told)} things told -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
