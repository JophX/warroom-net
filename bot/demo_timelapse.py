"""A top-down time-lapse of a practice game, from its replay re-simulated with both sides' observations.

    python -m bot.demo_timelapse <bot.bin> <opponent.bin> <out.mp4> "<title>"

Each second of game time is one frame: terrain, fog as the bot sees it (dark = never seen, dim = seen before),
the bot's units (blue) and the opponent's true positions (red; ringed when the bot can see them), with both sides'
army value, buildings and money. 30 frames a second, so 15 minutes of game play in 30 seconds.
"""
from __future__ import annotations

import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import obs_spec as S  # noqa: E402

OFF = S.offsets()
CH = OFF["actions"]
E = S.ENTITY.index


def frames(path):
    b = open(path, "rb").read()
    out = []
    for i in range(len(b) // CH):
        c = b[i * CH:(i + 1) * CH]
        f, n = struct.unpack_from("<I", c, 16)[0], struct.unpack_from("<I", c, 28)[0]
        ent = np.frombuffer(c, np.float32, S.MAX_ENTITIES * S.ENTITY_FLOATS, OFF["entities"]).reshape(-1, S.ENTITY_FLOATS)[:n].copy()
        planes = np.frombuffer(c, np.uint8, S.PLANES * S.GRID * S.GRID, OFF["planes"]).reshape(S.PLANES, S.GRID, S.GRID).copy()
        sc = np.frombuffer(c, np.float32, S.SCALARS, OFF["scalars"]).copy()
        out.append((f, ent, planes, sc))
    return out


def side(ent):
    own = ent[:, E("relation")] == 0
    army = own & (ent[:, E("structure")] == 0) & (ent[:, E("worker")] == 0)
    bld = own & (ent[:, E("structure")] == 1)
    return army, bld


def render(bot, foe, title, size=720):
    from PIL import Image, ImageDraw, ImageFont
    f, ent, planes, sc = bot
    _, fent, _, fsc = foe
    W, H = size + 420, size + 90
    img = Image.new("RGB", (W, H), (16, 18, 22))
    height = planes[0].astype(np.float32)
    fog = planes[3]
    shade = (height - height.min()) / max(1.0, height.max() - height.min())
    base = np.where(fog >= 255, 0.50 + 0.25 * shade, np.where(fog >= 128, 0.25 + 0.12 * shade, 0.06))
    rgb = np.stack([base * 0.86, base * 0.9, base * 0.78], -1)
    m = Image.fromarray((np.flipud(rgb) * 255).astype(np.uint8)).resize((size, size), Image.NEAREST)
    img.paste(m, (20, 70))
    dr = ImageDraw.Draw(img, "RGBA")
    xy = lambda x, y: (20 + x * size, 70 + (1 - y) * size)
    try:
        ft, fb, fs = ImageFont.truetype("segoeuib.ttf", 26), ImageFont.truetype("segoeui.ttf", 21), ImageFont.truetype("segoeui.ttf", 17)
    except OSError:
        ft = fb = fs = ImageFont.load_default()
    # what the bot can see of the opponent right now (to ring the true positions it sees)
    seen = {(round(float(r[E("x")]), 3), round(float(r[E("y")]), 3)) for r in ent if r[E("relation")] == 2 and r[E("ghost")] == 0}
    for e_, col, is_foe in ((fent, (235, 80, 70), True), (ent, (80, 160, 255), False)):
        for r in e_:
            if r[E("relation")] != 0:
                continue
            x, y = xy(r[E("x")], r[E("y")])
            st = r[E("structure")] > 0
            rad = 7 if st else 3
            if st:
                dr.rectangle([x - rad, y - rad, x + rad, y + rad], fill=col + (255,), outline=(0, 0, 0, 160))
            else:
                dr.ellipse([x - rad, y - rad, x + rad, y + rad], fill=col + (230,))
            if is_foe and (round(float(r[E("x")]), 3), round(float(r[E("y")]), 3)) in seen:
                dr.ellipse([x - rad - 4, y - rad - 4, x + rad + 4, y + rad + 4], outline=(255, 230, 80, 255), width=2)
    dr.text((20, 18), title, font=ft, fill=(245, 245, 245))
    t = f / 60
    x0 = size + 50
    dr.text((x0, 76), f"Game time  {int(t) // 60}:{int(t) % 60:02d}", font=ft, fill=(245, 245, 245))
    ba, bb = side(ent)
    fa, fbld = side(fent)
    rows = [("WarRoom-Net (blue)", (80, 160, 255), ba, bb, ent, sc), ("Easy computer (red)", (235, 80, 70), fa, fbld, fent, fsc)]
    y = 130
    for name, col, a, b_, e_, s_ in rows:
        dr.text((x0, y), name, font=fb, fill=col)
        dr.text((x0, y + 30), f"army  {int(a.sum())} units  ${e_[a, E('cost')].sum() * 1000:,.0f}", font=fs, fill=(220, 224, 230))
        dr.text((x0, y + 54), f"buildings  {int(b_.sum())}", font=fs, fill=(220, 224, 230))
        dr.text((x0, y + 78), f"money  ${s_[0]:,.0f}", font=fs, fill=(220, 224, 230))
        y += 120
    vis = sum(1 for r in ent if r[E("relation")] == 2 and r[E("ghost")] == 0)
    mem = sum(1 for r in ent if r[E("relation")] == 2 and r[E("ghost")] > 0)
    dr.text((x0, y + 4), f"enemy things the bot sees now: {vis}", font=fs, fill=(255, 230, 80))
    dr.text((x0, y + 28), f"remembered under fog: {mem}", font=fs, fill=(200, 200, 200))
    dr.text((x0, H - 70), "Dark = never seen by the bot; dim = seen before.", font=fs, fill=(160, 164, 170))
    dr.text((x0, H - 46), "Yellow ring = enemy the bot can see right now.", font=fs, fill=(160, 164, 170))
    return img


def main():
    bot_bin, foe_bin, out, title = sys.argv[1:5]
    import imageio_ffmpeg
    a, b = frames(bot_bin), frames(foe_bin)
    n = min(len(a), len(b))
    first = render(a[0], b[0], title)
    w = imageio_ffmpeg.write_frames(out, first.size, fps=30, quality=6, macro_block_size=8)
    w.send(None)
    for i in range(n):
        w.send(np.asarray(render(a[i], b[i], title).convert("RGB")).tobytes())
    for _ in range(60):
        w.send(np.asarray(render(a[n - 1], b[n - 1], title).convert("RGB")).tobytes())
    w.close()
    print(out, n, "seconds of game,", os.path.getsize(out) // 1024, "KB")


if __name__ == "__main__":
    main()
