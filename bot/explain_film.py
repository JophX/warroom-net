"""The real game behind each explained decision (28 Oct): the goal is the game itself, never a dot map.

    python -m bot.explain_film <explain run folder>

Replays the explained game twice in the trainer: once filming every distinct order at the moment it was given, once
filming the same view 1.5 s later (what it did: a building placed, a drone launched). The camera is on the spot the bot
clicked, else on the units it ordered, else on its base. Every decision is filmed (28 Oct: it was found pictures
missing). Two decisions share one file, frames/f<k>.jpg: a row each, the decision's two shots side by side, because an
artifact version holds at most 511 files.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import d2_video as D2, ladder, reel  # noqa: E402

WORLD = {"[RANK] Vendetta ZH v1": (2300.0, 2700.0)}       # world units (measured 28 Oct from players' clicks)
AFTER = 90                                                 # frames: the "what it did" shot, 1.5 s after the decision
PER_FILE = 2                                               # decisions per picture file, one row each
HALF = (1280, 720)                                         # one shot in the file


def capture(run: str, tag: str, shots_at: list, cams: list, replay: str = "warroom\\explained.rep") -> list:
    """One replay pass filming one frame at each of `shots_at` (sorted, at least 2 frames apart): the files, in order.
    The engine films a segment's first and last frame, so each one-frame segment gives two: the last is kept (the
    first is drawn before the segment's camera move).
    `replay`: in the trainer's replay folder (the bot's game, or a pro's: bot/pro_frames.py). One capture at a time:
    the shots land in the trainer's shared Screenshots folder."""
    segs = [{"from": f, "to": f + 1, "every": 1, "path": [[f, x, y]]} for f, (x, y) in zip(shots_at, cams)]
    drill = {"title": "explained game", "map": D2.VENDETTA, "faction": "FactionAmerica", "observer": True, "you_slot": 0,
             "holograms": False, "steps": [], "capture": {"replay": replay, "segments": segs}}
    dp = os.path.join(run, f"film_{tag}.drill.json")
    json.dump(drill, open(dp, "w"), indent=1)
    for n in os.listdir(reel.SHOTS):
        if n.startswith("wrcap_"):
            os.remove(os.path.join(reel.SHOTS, n))
    from bot import jobs
    proc = subprocess.Popen([os.path.join(ladder.TRAINER, "WarRoomTrainer.exe"), "-wrdrill", dp, "-nologo", "-win", "-xres", "1280",
                             "-yres", "720", "-wrhidden", "-noaudio"], cwd=ladder.TRAINER)
    t_end = time.time() + 3600
    while proc.poll() is None:
        if time.time() > t_end:
            proc.kill()
            break
        n = sum(1 for x in os.listdir(reel.SHOTS) if x.startswith("wrcap_"))     # two frames a segment
        jobs.update("film", f"Filming {tag} ({os.path.basename(run)})", min(n, 2 * len(segs)), 2 * len(segs), "frames")
        time.sleep(2)
    jobs.finish("film")
    shots = sorted(n for n in os.listdir(reel.SHOTS) if n.startswith("wrcap_"))
    keep = os.path.join(run, f"raw_{tag}")
    os.makedirs(keep, exist_ok=True)
    out = []
    for k in range(len(segs)):
        if 2 * k + 1 < len(shots):
            # (30 Oct) the segment's LAST frame (f+1): the first is rendered before the segment's camera move, so it
            # showed the previous shot's place (the first shot of a pass: the start view, UI on)
            dst = os.path.join(keep, f"{k:05d}.jpg")
            shutil.move(os.path.join(reel.SHOTS, shots[2 * k + 1]), dst)
            out.append(dst)
        else:
            out.append(None)                           # the game ended before this shot
    print(f"pass {tag}: {len(segs)} shots asked, {len(shots)} frames, {sum(o is not None for o in out)} kept", flush=True)
    return out


def film(run: str) -> int:
    from PIL import Image
    D = json.load(open(os.path.join(run, "explain.json"), encoding="utf-8"))
    W, H = WORLD["[RANK] Vendetta ZH v1"]
    ds = D["decisions"]
    chosen, last = [], -10
    for i, d in enumerate(ds):
        if d["frame"] >= last + 2:                     # two decisions a frame apart share the first one's shots
            chosen.append(i)
            last = d["frame"]
    if not chosen:
        return 1
    shutil.copyfile(os.path.join(run, "game.rep"), os.path.join(ladder.TRAINER, "UserData", "Replays", "warroom", "explained.rep"))
    cams = [(ds[i]["cam"][0] * W, ds[i]["cam"][1] * H) for i in chosen]
    at = capture(run, "at", [ds[i]["frame"] for i in chosen], cams)
    later = capture(run, "later", [ds[i]["frame"] + AFTER for i in chosen], cams)
    if len(at) != len(chosen) or at.count(None) > 1:
        print("the first pass did not give one frame per decision: frames not attached")
        return 1
    fdir = os.path.join(run, "frames")
    os.makedirs(fdir, exist_ok=True)
    for n in os.listdir(fdir):                         # (30 Oct) only its own sheets: the pro frames (p*.jpg) live here too
        if n.startswith("f") and n.endswith(".jpg"):
            os.remove(os.path.join(fdir, n))
    for d in ds:
        d.pop("shot", None)
    for start in range(0, len(chosen), PER_FILE):
        group = [(k, chosen[k]) for k in range(start, min(start + PER_FILE, len(chosen))) if at[k] is not None]
        if not group:
            continue
        name = f"frames/f{start // PER_FILE}.jpg"
        sheet = Image.new("RGB", (2 * HALF[0], HALF[1] * len(group)))
        for row, (k, i) in enumerate(group):
            a = Image.open(at[k]).convert("RGB").resize(HALF, Image.LANCZOS)
            b = Image.open(later[k]).convert("RGB").resize(HALF, Image.LANCZOS) if later[k] else a
            sheet.paste(a, (0, row * HALF[1]))
            sheet.paste(b, (HALF[0], row * HALF[1]))
            ds[i].update({"shot": name, "row": row, "rows": len(group),
                          "after_s": round(AFTER / 60.0, 1) if later[k] else 0})
        sheet.save(os.path.join(run, name), quality=72)
    json.dump(D, open(os.path.join(run, "explain.json"), "w", encoding="utf-8"))
    for tag in ("at", "later"):
        shutil.rmtree(os.path.join(run, f"raw_{tag}"), ignore_errors=True)
    print(f"filmed {len(chosen)} decisions -> {fdir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(film(sys.argv[1]))
