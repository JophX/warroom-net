"""Demo 1 (Plan v2, P1): a pro's game through our interface beside the original, filmed from the same camera.

    python -m bot.demo_interface <gid> <slot> --gate <gid_slot.gate.txt from an interface_proof exact run> [--until seconds]

Left: the replay as it is. Right: the same replay with that player's recorded commands removed and our interface's orders
sent instead. Each film also writes the positions and health of every object every 15 frames, and the page reports the
first difference between the two, so the picture and the measurement come from the same two runs.
Output: C:\\WarRoomBot\\demo1\\<gid>_<slot>\\side_by_side.mp4
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import extract as X, gate_engine as G, interface_proof as P, ladder, reel  # noqa: E402

OUT = r"C:\WarRoomBot\demo1"
EXE = os.environ.get("WARROOM_TRAINER_EXE", "WarRoomTrainer_new.exe")
HOLD = 240                  # the camera stays on an order's place at least this many frames, so a viewer can follow it
EVERY = 2                   # a shot every 2 game frames: 30 a second at the game's speed


def camera(gate: str, until: int) -> list:
    """The camera's path: where the player's orders point, moving on only after HOLD frames."""
    path, last = [], -HOLD
    for line in open(gate, encoding="utf-8"):
        p = line.split()
        if p[:1] != ["O"] or "W" not in p:
            continue
        f = int(p[1])
        if f > until or f - last < HOLD:
            continue
        w = p.index("W")
        path.append([f, float(p[w + 1]), float(p[w + 2])])
        last = f
    return path or [[0, 1200.0, 1200.0]]


def film(tag: str, name: str, map_path: str, segs: list, gate: str, slot: str, out: str, until: int) -> tuple[list, str]:
    """One film; `gate` empty is the original. Returns the shots in order and the state file."""
    state = os.path.join(out, f"{tag}.state.jsonl")
    drill = {"title": tag, "map": map_path, "faction": "FactionAmerica", "observer": True, "you_slot": 0, "holograms": False, "steps": [],
             "capture": {"replay": f"warroom\\{name}", "segments": segs}}
    dp = os.path.join(out, f"{tag}.drill.json")
    json.dump(drill, open(dp, "w"), indent=1)
    os.makedirs(reel.SHOTS, exist_ok=True)
    for n in os.listdir(reel.SHOTS):
        if n.startswith("wrcap_"):
            os.remove(os.path.join(reel.SHOTS, n))
    env = dict(os.environ)
    for k in ("WARROOM_GATE_IN", "WARROOM_GATE_OUT", "WARROOM_GATE_LIVE", "WARROOM_GATE_KEEPSEL"):
        env.pop(k, None)
    if gate:
        env.update(WARROOM_GATE_IN=gate, WARROOM_GATE_OUT=os.path.join(out, f"{tag}.out.jsonl"), WARROOM_GATE_LIVE="1")
    subprocess.run([os.path.join(ladder.TRAINER, EXE), "-wrdrill", dp, "-nologo", "-win", "-xres", "1280", "-yres", "720", "-wrhidden", "-noaudio",
                    "-wrstateevery", "15", "-wrstate", state, "-wrstopat", str(until // 60 + 2),
                    "-wrextract", os.path.join(out, f"{tag}.bin"), "-wrextractslot", slot, "-wrextractframes", os.path.join(out, "frames.txt")],
                   cwd=ladder.TRAINER, env=env, timeout=7200, creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS)
    shots_dir = os.path.join(out, tag)
    shutil.rmtree(shots_dir, ignore_errors=True)
    os.makedirs(shots_dir)
    shots = []
    for n in sorted(x for x in os.listdir(reel.SHOTS) if x.startswith("wrcap_")):
        shots.append(os.path.join(shots_dir, n))
        shutil.move(os.path.join(reel.SHOTS, n), shots[-1])
    bin_ = os.path.join(out, f"{tag}.bin")
    if os.path.isfile(bin_):
        os.remove(bin_)
    return shots, state


def compose(job: tuple) -> None:
    from PIL import Image, ImageDraw, ImageFont
    i, left, right, seconds, who, verdict, dst = job
    img = Image.new("RGB", (1920, 620), (12, 14, 18))
    for k, p in enumerate((left, right)):
        with Image.open(p) as s:
            img.paste(s.convert("RGB").resize((958, 539)), (k * 962, 40))
    d = ImageDraw.Draw(img)
    big = ImageFont.truetype("arialbd.ttf", 22)
    small = ImageFont.truetype("arial.ttf", 19)
    d.text((16, 8), "ORIGINAL REPLAY", font=big, fill=(235, 235, 235))
    d.text((978, 8), f"THROUGH OUR INTERFACE: {who}'s commands removed, ours sent", font=big, fill=(120, 210, 255))
    d.text((16, 586), f"{int(seconds) // 60}:{int(seconds) % 60:02d}", font=big, fill=(255, 220, 120))
    d.text((100, 588), verdict, font=small, fill=(200, 204, 210))
    img.save(dst, quality=88)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bot.demo_interface")
    ap.add_argument("game")
    ap.add_argument("slot")
    ap.add_argument("--gate", required=True)
    ap.add_argument("--until", type=int, default=0, help="seconds to film; 0 = to the end of the game")
    ap.add_argument("--compose-only", action="store_true", help="both films are already on disk: only build the video")
    a = ap.parse_args(argv)
    if not a.compose_only and ladder.user_playing():
        print("GeneralsOnline is running: close it first (the trainer never runs beside it).")
        return 1
    g = json.load(open(X.INDEX, encoding="utf-8"))["games"][a.game]
    until = int((a.until or g["dur"]) * 60)
    me = next((p for p in g["players"] if str(p.get("slot")) == a.slot), {})
    out = os.path.join(OUT, f"{a.game}_{a.slot}")
    os.makedirs(out, exist_ok=True)
    name = f"demo1_{a.game}.rep"
    rep = os.path.join(ladder.TRAINER, "UserData", "Replays", "warroom", name)
    with gzip.open(os.path.join(X.PRO_REPLAYS, a.game + ".rep.gz"), "rb") as fi, open(rep, "wb") as fo:
        shutil.copyfileobj(fi, fo)
    gate = os.path.join(out, "gate.txt")
    shutil.copyfile(a.gate, gate)
    # the engine acts at these frames only: the frames of the orders, as gate_engine writes them
    with open(os.path.join(out, "frames.txt"), "w") as f:
        f.write("\n".join(str(x) for x in sorted({int(l.split()[1]) for l in open(gate) if l[:2] in ("R ", "O ")})))
    segs = [{"from": 1, "to": until, "every": EVERY, "path": camera(gate, until)}]
    map_path = os.path.join("UserData", "Maps", g["map"], g["map"] + ".map")
    try:
        if a.compose_only:
            left, right = ([os.path.join(out, t, n) for n in sorted(os.listdir(os.path.join(out, t)))] for t in ("original", "interface"))
            s_real, s_ours = os.path.join(out, "original.state.jsonl"), os.path.join(out, "interface.state.jsonl")
        else:
            left, s_real = film("original", name, map_path, segs, "", a.slot, out, until)
            print("original", len(left), "shots", flush=True)
            right, s_ours = film("interface", name, map_path, segs, gate, a.slot, out, until)
            print("interface", len(right), "shots", flush=True)
    finally:
        os.remove(rep)
    real, ours = P.read_state(s_real), P.read_state(s_ours)
    real["samples"] = [s for s in real["samples"] if s[0] <= until]
    ours["samples"] = [s for s in ours["samples"] if s[0] <= until]
    d = G.first_difference(real, ours)
    verdict = ("Measured from these two films: no object's position or health differs, " + str(d.get("compared")) + " samples" if d.get("frame") is None
               else f"Measured from these two films: first difference at {d['frame'] / 60:.1f} s: {d.get('what')} {d.get('template')}")
    print(verdict, json.dumps(d)[:300], flush=True)
    json.dump(d, open(os.path.join(out, "difference.json"), "w"))
    n = min(len(left), len(right))
    cdir = os.path.join(out, "composed")
    shutil.rmtree(cdir, ignore_errors=True)
    os.makedirs(cdir)
    jobs = [(i, left[i], right[i], (1 + i * EVERY) / 60, me.get("name", "player"), verdict, os.path.join(cdir, f"c_{i:06d}.jpg")) for i in range(n)]
    # (30 Oct: 4 workers over 10,950 frames ran into the session's low-memory stop; each worker imports this module again)
    with ProcessPoolExecutor(max_workers=2) as ex:
        list(ex.map(compose, jobs, chunksize=40))
    import imageio_ffmpeg
    dst = os.path.join(out, "side_by_side.mp4")
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-framerate", "30", "-i", os.path.join(cdir, "c_%06d.jpg"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "21", dst], capture_output=True)
    shutil.rmtree(cdir, ignore_errors=True)
    for tag in ("original", "interface"):
        shutil.rmtree(os.path.join(out, tag), ignore_errors=True)
    print(dst, n, "frames", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
