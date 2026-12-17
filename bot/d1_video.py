"""Demo D1, "the bot's eyes": the real game beside exactly what the model received at that moment.

1. Play a game through the bridge (lockstep) with the test policy, logging every observation and order.
2. Pick the moments: the base going up, and the biggest fight (most enemies in view near the bot's army).
3. Play the same game again (same seed, same policy, lockstep, so the same game) while the trainer films those
   moments with the camera on the action.
4. Compose each film frame: the game on the left; on the right the observation of that frame drawn as the model
   gets it (fog, terrain, own and enemy objects, remembered enemies, the units of the last order and where it sent
   them), with the bridge's own counters.

    python -m bot.d1_video
"""
from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import bridge as B, ladder, obs_spec as S, reel  # noqa: E402

OUT = r"D:\WarRoomEngine\bot\reels"
E = S.ENTITY.index


def play(drill: dict, out: str, tag: str, film: bool) -> list:
    """One lockstep game with the test policy; returns [(frame, Observation, [Order])] for every decision."""
    dp = os.path.join(out, f"{tag}.drill.json")
    with open(dp, "w", encoding="utf-8") as f:
        json.dump(drill, f, indent=1)
    args = [os.path.join(ladder.TRAINER, "WarRoomTrainer.exe"), "-wrdrill", dp, "-nologo", "-win",
            "-xres", "1280", "-yres", "720", "-wrhidden", "-noaudio", "-wrgym", tag]
    if not film:
        args.append("-wrfast")
    if film:
        for n in os.listdir(reel.SHOTS):
            if n.startswith("wrcap_"):
                os.remove(os.path.join(reel.SHOTS, n))
    proc = subprocess.Popen(args, cwd=ladder.TRAINER, creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS)
    env = B.Env(tag)
    names = B.templates()
    rng = random.Random(7)
    log = []
    while True:
        obs = env.observe(timeout_s=600, alive=lambda: proc.poll() is None)
        if obs is None:
            break
        orders = B.random_policy(obs, rng, names)
        log.append((obs.header["frame"], obs, orders, env.header()))
        env.act(orders)
    proc.wait(timeout=120)
    return log


def moments(log: list) -> list[dict]:
    """Two segments: the base going up (around the command center), and the biggest fight."""
    segs = []
    # the base: 1:00-1:25, the camera on the command center
    first = log[0][1]
    cc = [r for r in range(len(first.entities)) if first.entities[r, E("relation")] == 0 and first.entities[r, E("structure")]]
    cx, cy = (float(first.entities[cc[0], E("x")]), float(first.entities[cc[0], E("y")])) if cc else (0.5, 0.5)
    segs.append({"from": 3600, "to": 3600 + 25 * 60, "center": [(3600, cx, cy)]})
    # the fight: the decision with the most enemies in view within reach of own army units
    best, best_f = 0, None
    for f, obs, _, _ in log:
        if f < 6000:
            continue
        rel, ghost = obs.col("relation"), obs.col("ghost")
        army = (rel == 0) & (obs.col("structure") == 0) & (obs.col("worker") == 0)
        enemy = (rel == 2) & (ghost == 0)
        if army.sum() < 3 or enemy.sum() < 3:
            continue
        a = obs.entities[army][:, [E("x"), E("y")]]
        e = obs.entities[enemy][:, [E("x"), E("y")]]
        d = np.sqrt(((a[:, None, :] - e[None, :, :]) ** 2).sum(-1))
        score = int((d.min(0) < 0.06).sum())
        if score > best:
            best, best_f = score, f
    if best_f:
        lo = max(6000, best_f - 8 * 60)
        path = []
        for f, obs, _, _ in log:
            if lo <= f <= lo + 25 * 60:
                rel = obs.col("relation")
                army = (rel == 0) & (obs.col("structure") == 0) & (obs.col("worker") == 0)
                if army.any():
                    path.append((f, float(obs.entities[army, E("x")].mean()), float(obs.entities[army, E("y")].mean())))
        segs.append({"from": lo, "to": lo + 25 * 60, "center": path or [(lo, 0.5, 0.5)]})
    return segs


def to_world(drill_obs, path, w, h):
    """Camera path in world units from 0..1 map positions (the observation's map size)."""
    sm = []
    for i, (f, x, y) in enumerate(path):
        win = path[max(0, i - 2):i + 3]
        sm.append([f, sum(p[1] for p in win) / len(win) * w, sum(p[2] for p in win) / len(win) * h])
    return sm


def draw_obs(obs, orders, h, names, size=640):
    """The observation as the model receives it, drawn as a map."""
    from PIL import Image, ImageDraw
    planes = obs.planes
    fog = planes[S.PLANE_NAMES.index("fog")].astype(np.float32)
    height = planes[S.PLANE_NAMES.index("height")].astype(np.float32)
    shade = (height - height.min()) / max(1.0, height.max() - height.min())
    base = np.where(fog >= 255, 0.55 + 0.25 * shade, np.where(fog >= 128, 0.22 + 0.1 * shade, 0.04))
    rgb = np.stack([base * 0.85, base * 0.9, base * 0.75], -1)
    img = Image.fromarray((np.flipud(rgb) * 255).astype(np.uint8)).resize((size, size), Image.NEAREST)
    dr = ImageDraw.Draw(img, "RGBA")
    def xy(x, y):
        return x * size, (1 - y) * size
    ent = obs.entities
    selected = set(orders[0].units) if orders else set()
    for r in range(len(ent)):
        rel, ghost = int(ent[r, E("relation")]), ent[r, E("ghost")] > 0
        x, y = xy(ent[r, E("x")], ent[r, E("y")])
        structure = ent[r, E("structure")] > 0
        rad = 7 if structure else 4
        col = {0: (80, 160, 255, 255), 1: (120, 220, 120, 255), 2: (255, 80, 70, 255), 3: (170, 170, 170, 200)}[rel]
        if ghost:
            dr.rectangle([x - rad, y - rad, x + rad, y + rad], outline=(255, 120, 100, 180), width=2) if structure else \
                dr.ellipse([x - rad, y - rad, x + rad, y + rad], outline=(255, 120, 100, 160), width=1)
            continue
        if structure:
            dr.rectangle([x - rad, y - rad, x + rad, y + rad], fill=col)
        else:
            dr.ellipse([x - rad, y - rad, x + rad, y + rad], fill=col)
        if r in selected:
            dr.ellipse([x - rad - 4, y - rad - 4, x + rad + 4, y + rad + 4], outline=(255, 230, 80, 255), width=2)
    if orders and orders[0].units and orders[0].type in ("move", "attack_move", "guard_position", "construct", "attack_object"):
        us = [u for u in orders[0].units if u < len(ent)]
        if us:
            sx, sy = xy(float(ent[us, E("x")].mean()), float(ent[us, E("y")].mean()))
            if orders[0].type == "attack_object" and 0 <= orders[0].target_row < len(ent):
                tx, ty = xy(ent[orders[0].target_row, E("x")], ent[orders[0].target_row, E("y")])
            else:
                tx, ty = xy(orders[0].x, orders[0].y)
            dr.line([sx, sy, tx, ty], fill=(255, 230, 80, 220), width=3)
            dr.ellipse([tx - 6, ty - 6, tx + 6, ty + 6], outline=(255, 230, 80, 255), width=3)
    return img


def compose(game_jpg, obs, orders, h, names, info: list[str]):
    from PIL import Image, ImageDraw, ImageFont
    W, H = 1920, 1080
    canvas = Image.new("RGB", (W, H), (14, 16, 20))
    game = Image.open(game_jpg).convert("RGB").resize((1280, 720))
    canvas.paste(game, (0, 60))
    canvas.paste(draw_obs(obs, orders, h, names), (1280, 60))
    dr = ImageDraw.Draw(canvas)
    try:
        f1 = ImageFont.truetype("segoeuib.ttf", 30)
        f2 = ImageFont.truetype("segoeui.ttf", 24)
        f3 = ImageFont.truetype("segoeui.ttf", 20)
    except OSError:
        f1 = f2 = f3 = ImageFont.load_default()
    dr.text((24, 14), "WAR ROOM  ·  Demo 1: the bot's eyes", font=f1, fill=(245, 245, 245))
    dr.text((1296, 18), "What the model receives (64 x 64 map, up to 512 objects)", font=f3, fill=(214, 120, 60))
    y = 800
    for t in info:
        dr.text((24, y), t, font=f2, fill=(220, 224, 230))
        y += 36
    legend = [((80, 160, 255), "own"), ((255, 80, 70), "enemy in view"), ((255, 120, 100), "remembered under fog (outline)"),
              ((170, 170, 170), "neutral"), ((255, 230, 80), "units and target of its last order")]
    y = 720
    for col, t in legend:
        dr.ellipse([1296, y + 6, 1310, y + 20], fill=col)
        dr.text((1320, y), t, font=f3, fill=(210, 214, 220))
        y += 30
    dr.text((1296, y + 6), "Dark = fogged, black = never seen", font=f3, fill=(170, 174, 180))
    return canvas


def main():
    names = B.templates()
    out = os.path.join(OUT, time.strftime("d1_%Y%m%d_%H%M%S"))
    os.makedirs(out, exist_ok=True)
    drill = {"title": "D1", "map": ladder.MAPS[0], "faction": "FactionAmerica", "observer": True, "end_on_win": True,
             "max_s": 900, "seed": 4242, "you_slot": 0, "holograms": False, "steps": [],
             "session": os.path.join(out, "run1.session.json"),
             "bots": [{"slot": 1, "faction": "FactionAmerica", "start": 0, "color": 2}],
             "ais": [{"slot": 2, "level": "easy", "faction": "FactionGLA", "start": 1, "color": 1}]}
    t0 = time.time()
    log1 = play(drill, out, "d1run1", film=False)
    print(f"run 1: {len(log1)} decisions in {time.time() - t0:.0f} s", flush=True)
    segs = moments(log1)
    w, hh = log1[0][1].header["map_w"], log1[0][1].header["map_h"]
    drill2 = dict(drill)
    drill2["session"] = os.path.join(out, "run2.session.json")
    drill2["capture"] = {"segments": [{"from": s["from"], "to": s["to"], "every": 2,
                                       "path": to_world(None, s["center"], w, hh)} for s in segs]}
    log2 = play(drill2, out, "d1run2", film=True)
    same = [(f, [o.type for o in os_]) for f, _, os_, _ in log1[:len(log2)]] == [(f, [o.type for o in os_]) for f, _, os_, _ in log2]
    print(f"run 2: {len(log2)} decisions; same game as run 1: {same}", flush=True)
    time.sleep(2)
    frames = sorted(n for n in os.listdir(reel.SHOTS) if n.startswith("wrcap_"))
    fdir = os.path.join(out, "frames")
    os.makedirs(fdir, exist_ok=True)
    for n in frames:
        shutil.move(os.path.join(reel.SHOTS, n), os.path.join(fdir, n))
    frames = [os.path.join(fdir, n) for n in frames]
    # each film frame is game frame from + 2 i; pair it with the latest decision at or before it
    dec_frames = [f for f, *_ in log2]
    composed = os.path.join(out, "composed")
    os.makedirs(composed, exist_ok=True)
    k, i = 0, 0
    title = ["The test bot (random but always legal) plays USA against the Easy computer player (GLA).",
             "Every decision crosses the bridge: the trainer writes what the bot can see, Python answers with orders."]
    for s in segs:
        n = (s["to"] - s["from"]) // 2 + 1
        for j in range(n):
            if i >= len(frames):
                break
            f = s["from"] + 2 * j
            while k + 1 < len(dec_frames) and dec_frames[k + 1] <= f:
                k += 1
            fr, obs, orders, h = log2[k]
            info = title + [f"Game time {f // 3600}:{(f // 60) % 60:02d}   ·   decision {k + 1} (frame {fr})   ·   money ${obs.scalars[0]:,.0f}",
                            f"Bridge: orders sent {h['sent']}, refused {h['illegal']}   ·   "
                            f"enemies in view {int(((obs.col('relation') == 2) & (obs.col('ghost') == 0)).sum())}, "
                            f"remembered under fog {int((obs.col('ghost') > 0).sum())}"]
            compose(frames[i], obs, orders, h, names, info).save(os.path.join(composed, f"c_{i:06d}.jpg"), quality=88)
            i += 1
    import imageio_ffmpeg
    from PIL import Image
    dst = os.path.join(OUT, "D1_bots_eyes.mp4")
    w_ = imageio_ffmpeg.write_frames(dst, (1920, 1080), fps=30, quality=6, macro_block_size=8)
    w_.send(None)
    intro = reel.card((1920, 1080), "Demo 1: the bot's eyes",
                      ["The bridge between the game and the model is built and running:",
                       "an observation builder that reads only what a player can see (fog of war included),",
                       "a memory of enemy buildings seen earlier, legality masks, and an order dispatcher.",
                       f"Through it, a bot played 15 minutes at about 4,000 frames per second (65x real time).",
                       "Left: the real game. Right: exactly what the model received for that frame."])
    for _ in range(150):
        w_.send(np.asarray(intro).tobytes())
    for n in sorted(os.listdir(composed)):
        w_.send(np.asarray(Image.open(os.path.join(composed, n)).convert("RGB")).tobytes())
    w_.close()
    print(dst, os.path.getsize(dst) // 2**20, "MB")


if __name__ == "__main__":
    sys.exit(main())
