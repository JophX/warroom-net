"""Highlight reels: real game footage of the biggest fights in the ladder's computer-vs-computer games (demo D0).

1. Re-run a chosen ladder game. Its seed and sides make it the same game again, and the trainer now keeps
   each game's replay beside its session.
2. Replay it headless and find the moments where the most value died (20-second windows).
3. Aim the camera along where things are dying, smoothed.
4. Film those moments: the trainer plays the replay, fast up to each moment, then at real speed with the
   interface hidden, taking a screenshot every other frame (30 a second).
5. Caption the frames and join the clips into one video.

    python -m bot.reel --from D:\\WarRoomEngine\\bot\\ladder\\audit_... --games hard_014,hard_002
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time

os.environ.setdefault("WARROOM_DATA", r"D:\WarRoomEngine\wrdata")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import ladder  # noqa: E402

EXE = os.path.join(ladder.TRAINER, "WarRoomTrainer_next.exe")   # the build with captures, beside the batch build
SHOTS = os.path.join(ladder.TRAINER, "UserData", "Screenshots")
REPLAYS = os.path.join(ladder.TRAINER, "UserData", "Replays", "warroom")
OUT = r"D:\WarRoomEngine\bot\reels"
FPS = 60
WINDOW = 20 * FPS            # a fight is scored over 20 seconds
NAMES = {"FactionAmerica": "USA", "FactionChina": "China", "FactionGLA": "GLA",
         "FactionAmericaAirForceGeneral": "Air Force General", "FactionAmericaLaserGeneral": "Laser General",
         "FactionAmericaSuperWeaponGeneral": "Superweapon General", "FactionChinaTankGeneral": "Tank General",
         "FactionChinaInfantryGeneral": "Infantry General", "FactionChinaNukeGeneral": "Nuke General",
         "FactionGLAToxinGeneral": "Toxin General", "FactionGLADemolitionGeneral": "Demolition General",
         "FactionGLAStealthGeneral": "Stealth General"}


def _run(args: list[str], timeout: float) -> int:
    proc = subprocess.Popen(args, cwd=ladder.TRAINER, creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS)
    try:
        return proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        return -1


def rerun(drill_path: str, out: str) -> tuple[str, dict, dict]:
    """Play a ladder game again (same seed, same sides) recording every object's position 4 times a second.

    Films are made from a third run of the same game (the live game, not its replay: replays of computer-vs-
    computer games drift from the game after a while, issue R-1). Returns the state file, the new result, and
    the drill as run."""
    with open(drill_path, encoding="utf-8") as f:
        d = json.load(f)
    gid = os.path.basename(drill_path).split(".")[0]
    if not d.get("seed"):
        # seed 0 means "pick one at random" (ghost drills): the films need the same game three times
        import zlib
        d["seed"] = zlib.crc32(gid.encode()) % 2_000_000_000 + 1
    d["session"] = os.path.join(out, gid + ".session.json")
    d["state"] = os.path.join(out, gid + ".state.jsonl")
    d["state_every"] = 15
    dp = os.path.join(out, gid + ".drill.json")
    with open(dp, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1)
    _run([EXE, "-wrdrill", dp, "-nologo", "-win", "-xres", "800", "-yres", "600", "-wrhidden", "-noaudio",
          "-wrfast"], 1200)
    if not os.path.isfile(d["state"]):
        raise RuntimeError(f"{gid}: the trainer wrote no positions")
    return d["state"], ladder.result(d["session"]), d


def fights(state_path: str, costs: dict, n: int = 2) -> tuple[list[dict], int]:
    """The n biggest fights: windows where the most value died, with a camera path over where it died."""
    from warroom import trainer
    st = trainer._read_state(state_path)
    end = st["end"] or 0
    deaths = []                                   # (frame, x, y, value)
    last_pos = {}
    for frame, objs in st["samples"]:
        for o in objs:
            last_pos[o[0]] = (frame, o[1], o[2])
    for oid, (tmpl, player, first, last) in st["objects"].items():
        oid = int(oid)
        if last is None or last >= end - 15 or oid not in last_pos:
            continue
        value = costs.get(tmpl, 0)
        if value <= 0:
            continue
        f, x, y = last_pos[oid]
        deaths.append((f, x, y, value))
    deaths.sort()
    picked = []
    for _ in range(n):
        best, best_v = None, 0
        for i in range(0, max(1, end - WINDOW), 5 * FPS):
            if any(abs(i - p["from"]) < 60 * FPS for p in picked):
                continue
            v = sum(d[3] for d in deaths if i <= d[0] < i + WINDOW)
            if v > best_v:
                best, best_v = i, v
        if best is None:
            break
        lo, hi = max(0, best - 4 * FPS), min(end - 30, best + WINDOW + 4 * FPS)
        path, prev = [], None
        for f in range(lo, hi + 1, 30):
            near = [d for d in deaths if abs(d[0] - f) <= 4 * FPS]
            if near:
                w = sum(d[3] for d in near)
                prev = (sum(d[1] * d[3] for d in near) / w, sum(d[2] * d[3] for d in near) / w)
            if prev:
                path.append([f, *prev])
        if not path:
            continue
        # smooth the camera: a moving average over 5 points (2.5 s)
        sm = []
        for i, (f, x, y) in enumerate(path):
            win = path[max(0, i - 2):i + 3]
            sm.append([f, sum(p[1] for p in win) / len(win), sum(p[2] for p in win) / len(win)])
        picked.append({"from": lo, "to": hi, "path": sm, "value": best_v})
    return picked, end


def film(game: dict, segments: list[dict], out: str, tag: str) -> list[list[str]]:
    """Film the segments in the game itself, played once more; returns each segment's frames in order."""
    drill = dict(game)
    drill.pop("state", None)
    drill["capture"] = {"segments": [{"from": s["from"], "to": s["to"], "every": 2, "path": s["path"]} for s in segments]}
    drill["session"] = os.path.join(out, f"capture_{tag}.session.json")
    dp = os.path.join(out, f"capture_{tag}.drill.json")
    with open(dp, "w", encoding="utf-8") as f:
        json.dump(drill, f)
    os.makedirs(SHOTS, exist_ok=True)
    for n in os.listdir(SHOTS):                    # film frames are numbered from 0 in every run
        if n.startswith("wrcap_"):
            os.remove(os.path.join(SHOTS, n))
    before = set(os.listdir(SHOTS))
    t0 = time.time()
    _run([EXE, "-wrdrill", dp, "-nologo", "-win", "-xres", "1280", "-yres", "720", "-wrhidden"], 1800)
    time.sleep(2)                                  # the last screenshots are written by worker threads
    new = sorted(n for n in os.listdir(SHOTS) if n not in before and n.startswith("wrcap_"))
    frames_dir = os.path.join(out, f"frames_{tag}")
    os.makedirs(frames_dir, exist_ok=True)
    paths = []
    for n in new:
        dst = os.path.join(frames_dir, n)
        shutil.move(os.path.join(SHOTS, n), dst)
        paths.append(dst)
    print(f"{tag}: {len(paths)} frames in {time.time() - t0:.0f} s", flush=True)
    # one list per segment, in order: each segment's shot count is (to - from) / every + 1
    clips, i = [], 0
    for s in segments:
        k = (s["to"] - s["from"]) // 2 + 1
        clips.append(paths[i:i + k])
        i += k
    return clips


def caption(img_path: str, lines: list[str]):
    from PIL import Image, ImageDraw, ImageFont
    im = Image.open(img_path).convert("RGB")
    dr = ImageDraw.Draw(im, "RGBA")
    try:
        big = ImageFont.truetype("segoeuib.ttf", 30)
        small = ImageFont.truetype("segoeui.ttf", 22)
    except OSError:
        big = small = ImageFont.load_default()
    h = 24 + 38 + 30 * (len(lines) - 1)
    dr.rectangle([0, im.height - h - 16, im.width, im.height], fill=(10, 12, 16, 170))
    y = im.height - h - 4
    for j, t in enumerate(lines):
        dr.text((28, y), t, font=big if j == 0 else small, fill=(255, 255, 255, 255) if j == 0 else (215, 220, 228, 255))
        y += 38 if j == 0 else 30
    return im


def card(size: tuple[int, int], title: str, lines: list[str], bars: list[tuple[str, float]] | None = None):
    """A title or end card: dark ground, a title, a few lines, and optionally the ladder as bars."""
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new("RGB", size, (14, 16, 20))
    dr = ImageDraw.Draw(im)
    try:
        f_title = ImageFont.truetype("segoeuib.ttf", 54)
        f_line = ImageFont.truetype("segoeui.ttf", 28)
        f_small = ImageFont.truetype("segoeui.ttf", 24)
    except OSError:
        f_title = f_line = f_small = ImageFont.load_default()
    x, y = 90, 90
    dr.text((x, y), "WAR ROOM", font=f_small, fill=(214, 120, 60))
    dr.text((x, y + 36), title, font=f_title, fill=(245, 245, 245))
    y += 130
    for t in lines:
        dr.text((x, y), t, font=f_line, fill=(200, 205, 214))
        y += 44
    if bars:
        y += 20
        top = max(v for _, v in bars)
        for name, v in bars:
            dr.text((x, y + 4), name, font=f_line, fill=(225, 228, 234))
            w = int((size[0] - x - 420) * v / top)
            dr.rectangle([x + 200, y + 8, x + 200 + w, y + 38], fill=(214, 120, 60))
            dr.text((x + 214 + w, y + 6), f"{v:.0f}", font=f_line, fill=(225, 228, 234))
            y += 52
    return im


def encode(clips: list[tuple[list[str], list[str]]], dst: str, intro=None, outro=None, seconds: float = 4):
    """Caption each clip's frames and write one video; intro and outro cards are held for a few seconds."""
    import imageio_ffmpeg
    import numpy as np
    w = None

    def send(im):
        nonlocal w
        if w is None:
            w = imageio_ffmpeg.write_frames(dst, im.size, fps=30, quality=6, macro_block_size=8)
            w.send(None)
        w.send(np.asarray(im.convert("RGB")).tobytes())

    size = None
    for frames, _ in clips:
        if frames:
            from PIL import Image
            size = Image.open(frames[0]).size
            break
    if intro and size:
        for _ in range(int(30 * seconds)):
            send(card(size, *intro))
    for frames, lines in clips:
        for p in frames:
            send(caption(p, lines))
    if outro and size:
        for _ in range(int(30 * seconds * 1.5)):
            send(card(size, *outro))
    if w:
        w.close()


MUSIC = r"D:\WarRoomEngine\bot\reels\music"     # Zero Hour's own tracks, from MusicZH.big


def add_music(video: str, tracks: list[str] | None = None, volume: float = 0.6) -> str:
    """Lay the game's music under a silent video (tracks back to back, faded out at the end); replaces the file."""
    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    tracks = tracks or sorted(glob.glob(os.path.join(MUSIC, "*.mp3")))
    if not tracks:
        return video
    probe = subprocess.run([ff, "-i", video], capture_output=True, text=True).stderr
    hms = probe.split("Duration: ")[1].split(",")[0].split(":")
    length = int(hms[0]) * 3600 + int(hms[1]) * 60 + float(hms[2])
    tmp = video[:-4] + "_music.mp4"
    inputs = []
    for t in tracks:
        inputs += ["-i", t]
    chain = "".join(f"[{i + 1}:a]" for i in range(len(tracks)))
    filt = (f"{chain}concat=n={len(tracks)}:v=0:a=1,volume={volume},atrim=0:{length:.2f},"
            f"afade=t=in:d=1.5,afade=t=out:st={max(0.0, length - 3):.2f}:d=3[a]")
    r = subprocess.run([ff, "-y", "-i", video, *inputs, "-filter_complex", filt, "-map", "0:v", "-map", "[a]",
                        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", tmp], capture_output=True, text=True)
    if r.returncode != 0 or not os.path.isfile(tmp):
        print("music not added:", r.stderr[-400:])
        return video
    os.replace(tmp, video)
    return video


def describe(r: dict, mapname: str) -> str:
    a, b = r["sides"]
    def who(s):
        lvl = ladder.side_id(s)
        return f"{lvl.capitalize() if lvl in ladder.LEVELS else 'Ghost of ' + s['name'].replace(' (ghost)', '')} " \
               f"{NAMES.get(s['faction'], s['faction'])}"
    return f"{who(a)}  vs  {who(b)}  ·  {mapname.replace('[RANK] ', '')}"


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m bot.reel")
    p.add_argument("--from", dest="src", required=True, help="a ladder folder with the games' drill files")
    p.add_argument("--games", required=True,
                   help="comma-separated game ids in --from (hard_014), or drill files elsewhere (path:fights)")
    p.add_argument("--fights", type=int, default=2)
    p.add_argument("--cards", action="store_true", help="add the D0 title and ladder cards")
    args = p.parse_args(argv)
    from bot.ghost_rung import _App
    gd = _App().gamedata
    costs = {name: o.cost for name, o in gd.by_name.items() if getattr(o, "cost", 0)}
    out = os.path.join(OUT, time.strftime("reel_%Y%m%d_%H%M%S"))
    os.makedirs(out, exist_ok=True)
    all_clips = []
    for token in args.games.split(","):
        n_fights = args.fights
        if token.lower().endswith(".drill.json") or ".drill.json:" in token.lower():
            path, _, k = token.partition(".drill.json")
            src, gid = os.path.dirname(path), os.path.basename(path)
            n_fights = int(k[1:]) if k.startswith(":") else n_fights
        else:
            src, gid = args.src, token
        old = ladder.result(os.path.join(src, gid + ".session.json"))
        state, new, game = rerun(os.path.join(src, gid + ".drill.json"), out)
        same = old and new and abs((old["length_s"] or 0) - (new["length_s"] or 0)) < 0.5 and old["winner"] == new["winner"]
        print(f"{gid}: re-run {'matches' if same else 'DIFFERS FROM'} the original "
              f"({old and old['length_s']:.0f} s vs {new and new['length_s']:.0f} s)", flush=True)
        segs, end = fights(state, costs, n_fights)
        print(f"{gid}: fights at " + ", ".join(f"{s['from'] / 3600:.1f} min (${s['value']:,})" for s in segs), flush=True)
        clips = film(game, segs, out, gid)
        title = describe(new, new.get("map", ""))
        for s, frames in zip(segs, clips):
            t = s["from"] / FPS
            all_clips.append((frames, [title, f"{int(t // 60)}:{int(t % 60):02d}  ·  ${s['value']:,} of units and "
                                              f"buildings destroyed in 20 seconds"]))
    dst = os.path.join(out, "battle_reel.mp4")
    intro = outro = None
    if args.cards:
        intro = ("Demo 0: the battle reel",
                 ["390 computer-vs-computer games, played hidden at 17-30x real time,",
                  "6 at once, on the official map and 11 GeneralsOnline ranked maps.",
                  "Every clip is the real game engine, filmed by War Room Trainer",
                  "at the moments the most value was destroyed."])
        outro = ("The ladder the bot will climb",
                 ["Bradley-Terry ratings from 150 games (Medium fixed at 1000).",
                  "Ghost = a top player's real orders replayed blindly: it can't react,",
                  "so it never beat Medium or Hard. The bot has to beat all four."],
                 [("Hard", 1302), ("Medium", 1000), ("Ghost", 819), ("Easy", 688)])
    encode(all_clips, dst, intro, outro)
    print(dst)


if __name__ == "__main__":
    sys.exit(main())
