"""Gate 4 presentation: what was supposed to happen (the real game) beside what happened (the bot), to 3:00.

    python -m bot.gate4_present <gate4 run folder>

Both sides are measured the same way: each game's replay is re-simulated and the player's own view read every
second (money, finished buildings and units). Output: side-by-side video (real left, bot right, same clock),
the build timeline, money over time, and the verdict against the rule fixed before the run.
"""
from __future__ import annotations

import glob
import json
import os
import shutil
import struct
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import ladder, obs_spec as S, reel  # noqa: E402

E = S.ENTITY.index
OFF = S.offsets()
CH = OFF["actions"]
UNTIL = 180
NAMES = [r[0] for r in json.load(open(r"C:\WarRoomBot\Trainer\UserData\WarRoom\templates.json", encoding="utf-8"))]


def short(n: str) -> str:
    for p in ("AirF_", "SupW_", "Lazr_", "Tank_", "Infa_", "Nuke_", "Chem_", "Demo_", "Slth_", "America", "China", "GLA"):
        if n.startswith(p) and len(n) > len(p):
            n = n[len(p):]
    return n


def series(rep: str, slot: int, out_bin: str) -> list:
    """Per second to 3:00: (seconds, money, {template: finished count}) from the player's own view."""
    staged = os.path.join(ladder.TRAINER, "UserData", "Replays", "warroom", "g4_" + os.path.basename(rep))
    shutil.copyfile(rep, staged)
    subprocess.run([os.path.join(ladder.TRAINER, "WarRoomTrainer_gate.exe"), "-headless", "-nologo", "-wrstopat", str(UNTIL + 2),
                    "-wrextract", out_bin, "-wrextractslot", str(slot), "-wrextractevery", "60",
                    "-replay", "warroom\\g4_" + os.path.basename(rep)], cwd=ladder.TRAINER, capture_output=True, timeout=900)
    os.remove(staged)
    b = open(out_bin, "rb").read()
    rows = []
    for i in range(len(b) // CH):
        c = b[i * CH:(i + 1) * CH]
        f, n = struct.unpack_from("<I", c, 16)[0], struct.unpack_from("<I", c, 28)[0]
        ent = np.frombuffer(c, np.float32, S.MAX_ENTITIES * S.ENTITY_FLOATS, OFF["entities"]).reshape(-1, S.ENTITY_FLOATS)[:n]
        sc = np.frombuffer(c, np.float32, S.SCALARS, OFF["scalars"])
        have, value = {}, 0.0
        for r in ent:
            if r[E("relation")] == 0 and r[E("built")] >= 1 and r[E("template")] >= 0:
                k = short(NAMES[int(r[E("template")])])
                have[k] = have.get(k, 0) + 1
                value += float(r[E("cost")]) * 1000
        rows.append((f / 60, float(sc[0]), have, value))
    return rows


def first_times(ser: list) -> dict:
    out = {}
    for t, _, have, *_ in ser:
        for k in have:
            out.setdefault(k, t)
    return out


def spent_curve(sess: dict, name_pred) -> list:
    side = next((s for s in sess.get("sides", []) if name_pred(s)), None)
    return [(s[0], s[4]) for s in side.get("samples", [])] if side else []


def main():
    run = sys.argv[1]
    g = json.load(open(os.path.join(run, "gate4.json"), encoding="utf-8"))
    slot = int(g["slot"])
    real = series(os.path.join(run, "game.rep"), slot, os.path.join(run, "real_series.bin"))
    # the bot's game: its own view at every decision, recorded in a hidden lockstep re-run of the filmed game
    bot = [tuple(x) for x in json.load(open(os.path.join(run, "bot_track.json"), encoding="utf-8"))]
    ft_real, ft_bot = first_times(real), first_times(bot)
    # economy, measured identically for both: cash + build cost of everything owned and finished (the filmed runs
    # wrote no session, so "money spent" is not available; this is the stand-in, stated on the page)
    real_spent = [(t, v + m) for t, m, _, v in real]
    bot_spent = [(t, v + m) for t, m, _, v in bot]
    # the verdict, by the rule fixed before the run
    real_buildings = {k for k, t in ft_real.items() if t <= UNTIL and any(k.endswith(x) for x in (
        "CommandCenter", "PowerPlant", "SupplyCenter", "Barracks", "WarFactory", "AirField", "Airfield", "StrategyCenter",
        "FireBase", "PatriotBattery", "SupplyDropZone", "ParticleCannonUplink", "DetentionCamp"))}
    missing = sorted(k for k in real_buildings if k not in ft_bot or ft_bot[k] > UNTIL)
    spent_at = lambda curve: ([v for t, v in curve if t <= UNTIL] or [0])[-1]
    rs, bs = spent_at(real_spent), spent_at(bot_spent)
    verdict = {"buildings_missing": missing, "real_spent": rs, "bot_spent": bs,
               "spent_ratio": (bs / rs) if rs else None,
               "pass": not missing and rs > 0 and bs >= 0.8 * rs}
    timeline = sorted(set(ft_real) | set(ft_bot), key=lambda k: ft_real.get(k, 1e9))
    table = [{"what": k, "real": ft_real.get(k), "bot": ft_bot.get(k)} for k in timeline]
    json.dump({"verdict": verdict, "timeline": table, "real_money": [(t, m) for t, m, *_ in real],
               "bot_money": [(t, m) for t, m, *_ in bot], "real_spent": real_spent, "bot_spent": bot_spent,
               "memorised": g.get("memorised")}, open(os.path.join(run, "present.json"), "w"), indent=1)
    print(json.dumps(verdict, indent=1))
    # the video: real left, bot right, same clock; info strip below. Frames are composed in parallel, then
    # encoded in one ffmpeg pass
    from concurrent.futures import ProcessPoolExecutor
    rf, bf = g["real_frames"], g["bot_frames"]
    n = min(len(rf), len(bf))
    cdir = os.path.join(run, "composed")
    os.makedirs(cdir, exist_ok=True)
    jobs = [(i, rf[i], bf[i], real, bot, ft_real, ft_bot, cdir) for i in range(n)]
    with ProcessPoolExecutor(max_workers=6) as ex:
        list(ex.map(compose_one, jobs, chunksize=40))
    import imageio_ffmpeg
    dst = os.path.join(run, "gate4_side_by_side.mp4")
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-framerate", "30", "-i", os.path.join(cdir, "c_%06d.jpg"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", dst], capture_output=True)
    reel.add_music(dst, [os.path.join(reel.MUSIC, "ZH_USA_10.mp3")], volume=0.35)
    print(dst, n, "frames")


def compose_one(job):
    from PIL import Image, ImageDraw, ImageFont
    i, rpath, bpath, real, bot, ft_real, ft_bot, cdir = job
    try:
        ft, fb, fs = ImageFont.truetype("segoeuib.ttf", 30), ImageFont.truetype("segoeuib.ttf", 22), ImageFont.truetype("segoeui.ttf", 19)
    except OSError:
        ft = fb = fs = ImageFont.load_default()
    at = lambda ser, t: next((x for x in reversed(ser) if x[0] <= t), (0, 0, {}, 0))
    t = i * 4 / 60
    canvas = Image.new("RGB", (1920, 1080), (14, 16, 20))
    canvas.paste(Image.open(rpath).convert("RGB").resize((950, 534)), (5, 70))
    canvas.paste(Image.open(bpath).convert("RGB").resize((950, 534)), (965, 70))
    d = ImageDraw.Draw(canvas)
    d.text((20, 18), "SUPPOSED TO HAPPEN: the top player's real game", font=fb, fill=(120, 220, 140))
    d.text((980, 18), "WHAT HAPPENED: the bot, trained only on that game", font=fb, fill=(255, 200, 90))
    d.text((900, 620), f"{int(t) // 60}:{int(t) % 60:02d}", font=ft, fill=(245, 245, 245))
    for x0, ser, ftimes in ((20, real, ft_real), (980, bot, ft_bot)):
        tt, money, have, value = at(ser, t)
        d.text((x0, 670), f"cash ${money:,.0f}    owned (build cost) ${value:,.0f}", font=fb, fill=(230, 232, 236))
        yy = 710
        for k, v in sorted(have.items(), key=lambda kv: ftimes.get(kv[0], 1e9))[:14]:
            d.text((x0, yy), f"{v} x {k}   (first at {int(ftimes[k]) // 60}:{int(ftimes[k]) % 60:02d})", font=fs, fill=(205, 208, 214))
            yy += 25
    canvas.save(os.path.join(cdir, f"c_{i:06d}.jpg"), quality=88)


if __name__ == "__main__":
    main()
