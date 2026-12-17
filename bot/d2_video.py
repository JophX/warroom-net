"""Demo D2, "the first imitation bot": WarRoom-Net, trained only on top players' Vendetta openings, plays a game.

1. Play USA against the Easy computer player (GLA) on [RANK] Vendetta ZH v1 through the bridge (lockstep), the
   trained net choosing every order; log each decision.
2. Compare its opening with the top USA players' in the training data: when each building and unit first came.
3. Play the same game again (same seed, same sampling seed) while the trainer films the opening and the first
   fight; compose each frame beside the observation and the order the net just gave; music from the game.

    venv\\Scripts\\python -m bot.d2_video --model D:\\WarRoomEngine\\bot\\models\\d2\\best.pt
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
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import bridge as B, d1_video as D1, ladder, obs_spec as S, reel  # noqa: E402
from bot.imitate import Policy  # noqa: E402

OUT = r"D:\WarRoomEngine\bot\reels"
DATA = r"D:\WarRoomEngine\bot\data\Vendetta_ZH_v1_270s"
E = S.ENTITY.index
VENDETTA = next(m for m in ladder.MAPS if "Vendetta" in m)
USA = 2                   # the player-template number of vanilla USA (the faction scalar in the data)


def play(drill: dict, out: str, tag: str, film: bool, model: str, seed: int, temperature: float = 0.8,
         delay_temperature: float | None = None) -> list:
    dp = os.path.join(out, f"{tag}.drill.json")
    with open(dp, "w", encoding="utf-8") as f:
        json.dump(drill, f, indent=1)
    args = [os.path.join(ladder.TRAINER, "WarRoomTrainer.exe"), "-wrdrill", dp, "-nologo", "-win",
            "-xres", "1280", "-yres", "720", "-wrhidden", "-noaudio", "-wrgym", tag]
    if not film:
        args.append("-wrfast")
    else:
        for n in os.listdir(reel.SHOTS):
            if n.startswith("wrcap_"):
                os.remove(os.path.join(reel.SHOTS, n))
    proc = subprocess.Popen(args, cwd=ladder.TRAINER, creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS)
    env = B.Env(tag, wait_s=900)        # (a busy PC can take minutes to start the game)
    pol = Policy(model, seed=seed, temperature=temperature, delay_temperature=delay_temperature)
    log = []
    while True:
        obs = env.observe(timeout_s=600, alive=lambda: proc.poll() is None)
        if obs is None:
            break
        orders = pol.act(obs)
        log.append((obs.header["frame"], obs, orders, env.header()))
        env.act(orders)
    proc.wait(timeout=120)
    return log


def opening(log: list, names: list) -> dict[str, float]:
    """When each own building or unit type first appeared (seconds), from the bot's own observations."""
    first = {}
    for f, obs, _, _ in log:
        own = (obs.col("relation") == 0) & (obs.col("built") >= 1.0)
        for t in set(obs.col("template")[own].astype(int).tolist()):
            if t >= 0 and names[t][0] not in first:
                first[names[t][0]] = f / 60.0
    return first


def pro_opening(names: list) -> tuple[dict[str, float], dict[str, float], int]:
    """Top USA players on Vendetta (winners of the training games): median first-appearance time of each type, and
    the share of those games in which it appeared by 4:30."""
    seen = defaultdict(list)
    games = 0
    for p in sorted(glob.glob(os.path.join(DATA, "*.npz"))):
        d = np.load(p)
        if int(d["scalars"][0][S.SCALAR.index("faction")]) != USA or not int(d["won"]):
            continue
        games += 1
        off = np.concatenate([[0], np.cumsum(d["ent_n"])])
        first = {}
        for i in range(len(d["type"])):
            e = d["ent"][off[i]:off[i + 1]].astype(np.float32)
            own = (e[:, E("relation")] == 0) & (e[:, E("built")] >= 1.0)
            for t in set(e[own, E("template")].astype(int).tolist()):
                if t >= 0 and names[t][0] not in first:
                    first[names[t][0]] = d["frame"][i] / 60.0
        for k, v in first.items():
            seen[k].append(v)
    med = {k: float(np.median(v)) for k, v in seen.items()}
    share = {k: len(v) / max(1, games) for k, v in seen.items()}
    return med, share, games


def mmss(s: float) -> str:
    return f"{int(s) // 60}:{int(s) % 60:02d}"


def compose(game_jpg, obs, orders, h, names, info: list[str]):
    from PIL import Image, ImageDraw, ImageFont
    W, H = 1920, 1080
    canvas = Image.new("RGB", (W, H), (14, 16, 20))
    canvas.paste(Image.open(game_jpg).convert("RGB").resize((1280, 720)), (0, 60))
    canvas.paste(D1.draw_obs(obs, orders, h, names), (1280, 60))
    dr = ImageDraw.Draw(canvas)
    try:
        f1, f2, f3 = (ImageFont.truetype("segoeuib.ttf", 30), ImageFont.truetype("segoeui.ttf", 24),
                      ImageFont.truetype("segoeui.ttf", 20))
    except OSError:
        f1 = f2 = f3 = ImageFont.load_default()
    dr.text((24, 14), "WAR ROOM  ·  Demo 2: the first imitation bot", font=f1, fill=(245, 245, 245))
    dr.text((1296, 18), "What WarRoom-Net sees, and its last order", font=f3, fill=(214, 120, 60))
    y = 800
    for t in info:
        dr.text((24, y), t, font=f2, fill=(220, 224, 230))
        y += 36
    o = orders[0] if orders else None
    if o is not None:
        what = o.type.replace("_", " ")
        if o.tmpl >= 0 and o.type in ("queue_unit", "construct"):
            what += ": " + names[o.tmpl][0]
        dr.text((1296, 720), f"Last order: {what}", font=f2, fill=(255, 230, 80))
        dr.text((1296, 756), f"{len(o.units)} unit(s); next decision in {o.delay_frames} frames", font=f3, fill=(210, 214, 220))
    legend = [((80, 160, 255), "own"), ((255, 80, 70), "enemy in view"), ((255, 120, 100), "remembered (outline)"),
              ((255, 230, 80), "the order's units and target")]
    y = 800
    for col, t in legend:
        dr.ellipse([1296, y + 6, 1310, y + 20], fill=col)
        dr.text((1320, y), t, font=f3, fill=(210, 214, 220))
        y += 30
    return canvas


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m bot.d2_video")
    ap.add_argument("--model", default=r"D:\WarRoomEngine\bot\models\d2\best.pt")
    ap.add_argument("--seconds", type=float, default=480)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--no-film", action="store_true")
    args = ap.parse_args(argv)
    names = B.templates()
    out = os.path.join(OUT, time.strftime("d2_%Y%m%d_%H%M%S"))
    os.makedirs(out, exist_ok=True)
    drill = {"title": "D2", "map": VENDETTA, "faction": "FactionAmerica", "observer": True, "end_on_win": True,
             "max_s": args.seconds, "seed": 4242, "you_slot": 0, "holograms": False, "steps": [],
             "session": os.path.join(out, "run1.session.json"),
             "bots": [{"slot": 1, "faction": "FactionAmerica", "start": 0, "color": 2}],
             "ais": [{"slot": 2, "level": "easy", "faction": "FactionGLA", "start": 1, "color": 1}]}
    t0 = time.time()
    log1 = play(drill, out, "d2run1", False, args.model, args.seed)
    last = log1[-1][3] if log1 else {}
    print(f"run 1: {len(log1)} decisions over {log1[-1][0] / 60:.0f} game seconds in {time.time() - t0:.0f} s; "
          f"orders sent {last.get('sent')}, refused {last.get('illegal')}", flush=True)
    mine = opening(log1, names)
    med, share, games = pro_opening(names)
    rows = []
    for k in sorted(med, key=med.get):
        if share[k] >= 0.5 and med[k] <= 270:
            rows.append((k, med[k], share[k], mine.get(k)))
    with open(os.path.join(out, "opening.json"), "w", encoding="utf-8") as f:
        json.dump({"bot": mine, "pros_median": med, "pros_share": share, "pro_games": games}, f, indent=1)
    print(f"opening vs {games} winning top-USA games (median first appearance):")
    for k, m, sh, b in rows:
        print(f"  {k:34s} pros {mmss(m)} ({sh:.0%})   bot {mmss(b) if b is not None else '--'}")
    by_type = defaultdict(int)
    for _, _, os_, _ in log1:
        for o in os_:
            by_type[o.type] += 1
    print("bot orders:", dict(sorted(by_type.items(), key=lambda kv: -kv[1])))
    if args.no_film:
        return
    segs = [{"from": 300, "to": 300 + 35 * 60, "center": None}, {"from": 90 * 60, "to": 90 * 60 + 30 * 60, "center": None}]
    fight = D1.moments(log1)
    if len(fight) > 1:
        segs.append(fight[1])
    first = log1[0][1]
    cc = [r for r in range(len(first.entities)) if first.entities[r, E("relation")] == 0 and first.entities[r, E("structure")]]
    cx, cy = (float(first.entities[cc[0], E("x")]), float(first.entities[cc[0], E("y")])) if cc else (0.5, 0.5)
    for s in segs[:2]:
        s["center"] = [(s["from"], cx, cy)]
    w, hh = first.header["map_w"], first.header["map_h"]
    drill2 = dict(drill)
    drill2["session"] = os.path.join(out, "run2.session.json")
    drill2["capture"] = {"segments": [{"from": s["from"], "to": s["to"], "every": 2,
                                       "path": D1.to_world(None, s["center"], w, hh)} for s in segs]}
    log2 = play(drill2, out, "d2run2", True, args.model, args.seed)
    key = lambda lg: [(f, [(o.type, o.tmpl, tuple(o.units)) for o in os_]) for f, _, os_, _ in lg]
    same = key(log1)[:len(log2)] == key(log2)
    print(f"run 2: {len(log2)} decisions; same game as run 1: {same}", flush=True)
    time.sleep(2)
    fdir = os.path.join(out, "frames")
    os.makedirs(fdir, exist_ok=True)
    frames = sorted(n for n in os.listdir(reel.SHOTS) if n.startswith("wrcap_"))
    for n in frames:
        shutil.move(os.path.join(reel.SHOTS, n), os.path.join(fdir, n))
    frames = [os.path.join(fdir, n) for n in frames]
    dec_frames = [f for f, *_ in log2]
    composed = os.path.join(out, "composed")
    os.makedirs(composed, exist_ok=True)
    n_games = len({os.path.basename(p).split("_")[0] for p in glob.glob(os.path.join(DATA, "*.npz"))})
    title = ["WarRoom-Net plays USA against the Easy computer player (GLA) on Vendetta.",
             f"It learned only from {n_games} real top-player games (the first 4:30 of each); nothing is scripted."]
    k, i = 0, 0
    for s in segs:
        n = (s["to"] - s["from"]) // 2 + 1
        for j in range(n):
            if i >= len(frames):
                break
            f = s["from"] + 2 * j
            while k + 1 < len(dec_frames) and dec_frames[k + 1] <= f:
                k += 1
            fr, obs, orders, h = log2[k]
            info = title + [f"Game time {f // 3600}:{(f // 60) % 60:02d}   ·   decision {k + 1}   ·   money ${obs.scalars[0]:,.0f}",
                            f"Orders sent {h['sent']}, refused by the game {h['illegal']}"]
            compose(frames[i], obs, orders, h, names, info).save(os.path.join(composed, f"c_{i:06d}.jpg"), quality=88)
            i += 1
    import imageio_ffmpeg
    from PIL import Image
    dst = os.path.join(OUT, "D2_first_imitation_bot.mp4")
    wr = imageio_ffmpeg.write_frames(dst, (1920, 1080), fps=30, quality=6, macro_block_size=8)
    wr.send(None)
    intro = reel.card((1920, 1080), "Demo 2: the first imitation bot",
                      ["WarRoom-Net (5.4 M parameters) learned from 235,000 real decisions",
                       "of top players on Vendetta, each paired with exactly what that player could see.",
                       "Now it plays: every order below is the network's own choice."])
    for _ in range(150):
        wr.send(np.asarray(intro).tobytes())
    for n in sorted(os.listdir(composed)):
        wr.send(np.asarray(Image.open(os.path.join(composed, n)).convert("RGB")).tobytes())
    lines = [f"{k.split('_')[-1]:28s} pros {mmss(m)}   bot {mmss(b) if b is not None else 'never'}" for k, m, _, b in rows[:12]]
    outro = reel.card((1920, 1080), f"Its opening vs {games} winning top-USA games", lines)
    for _ in range(240):
        wr.send(np.asarray(outro).tobytes())
    wr.close()
    reel.add_music(dst, [os.path.join(reel.MUSIC, "ZH_USA_11.mp3"), os.path.join(reel.MUSIC, "ZH_USA_10.mp3")])
    print(dst, os.path.getsize(dst) // 2**20, "MB")


if __name__ == "__main__":
    sys.exit(main())
