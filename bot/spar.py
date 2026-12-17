"""Play against WarRoom-Net: the trainer opens on Vendetta with you on one side and the net on the other.

The bot's seat runs in live mode (-wrbot): the game never waits for the model; each observation goes out, the
net answers in a few milliseconds, and its orders apply on the frame they arrive (AM-5). Offline only: this is
War Room's own trainer, never GeneralsOnline.

    venv\\Scripts\\python -m bot.spar                       # you GLA, the bot USA
    venv\\Scripts\\python -m bot.spar --you FactionChina

After the game it prints the bot's opening beside the top USA players' (bot/d2_video.py's scorecard).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import bridge as B, d2_video as D2, ladder  # noqa: E402
from bot.imitate import Policy  # noqa: E402

OUT = r"D:\WarRoomEngine\bot\spar"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m bot.spar")
    ap.add_argument("--model", default=r"D:\WarRoomEngine\bot\models\d2B\best.pt")
    ap.add_argument("--you", default="FactionGLA", help="your side (a player template name)")
    ap.add_argument("--bot", default="FactionAmerica")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--test", action="store_true", help="hidden and fast, you idle: checks the live loop works")
    ap.add_argument("--seconds", type=float, default=0, help="end the game after this much game time (0 = never)")
    args = ap.parse_args(argv)
    out = os.path.join(OUT, time.strftime("spar_%Y%m%d_%H%M%S"))
    os.makedirs(out, exist_ok=True)
    drill = {"title": "Spar: WarRoom-Net", "map": D2.VENDETTA, "faction": args.you, "start": 1, "color": 1,
             "observer": False, "end_on_win": True, "seed": int(time.time()) % 100000, "you_slot": 0,
             "holograms": False, "steps": [], "session": os.path.join(out, "spar.session.json"),
             "bots": [{"slot": 1, "faction": args.bot, "start": 0, "color": 2}]}
    if args.seconds:
        drill["max_s"] = args.seconds
    dp = os.path.join(out, "spar.drill.json")
    with open(dp, "w", encoding="utf-8") as f:
        json.dump(drill, f, indent=1)
    exe = os.path.join(ladder.TRAINER, "WarRoomTrainer.exe")
    if args.test:
        cmd = [exe, "-wrdrill", dp, "-nologo", "-win", "-xres", "800", "-yres", "600", "-wrhidden", "-noaudio", "-wrbot", "spar"]
    else:
        from warroom import trainer
        w, h = trainer._screen_size()
        cmd = [exe, "-wrdrill", dp, "-nologo", "-win", "-xres", str(w), "-yres", str(h), "-wrbot", "spar"]
    proc = subprocess.Popen(cmd, cwd=ladder.TRAINER)
    env = B.Env("spar")
    pol = Policy(args.model, seed=args.seed)
    names = B.templates()
    log, worst = [], 0.0
    print("The bot is playing. Good luck.", flush=True)
    while True:
        obs = env.observe(timeout_s=3600, alive=lambda: proc.poll() is None)
        if obs is None:
            break
        t = time.perf_counter()
        orders = pol.act(obs)
        worst = max(worst, time.perf_counter() - t)
        log.append((obs.header["frame"], obs, orders, env.header()))
        env.act(orders)
    if proc.poll() is None:
        proc.wait(timeout=60)
    h = log[-1][3] if log else {}
    print(f"{len(log)} decisions over {log[-1][0] / 60 if log else 0:.0f} game seconds; orders sent {h.get('sent')}, "
          f"refused {h.get('illegal')}; slowest answer {worst * 1000:.0f} ms")
    mine = D2.opening(log, names)
    med, share, games = D2.pro_opening(names)
    print(f"\nThe bot's opening vs {games} winning top-USA games (median first appearance):")
    for k in sorted(med, key=med.get):
        if share[k] >= 0.5 and med[k] <= 270:
            b = mine.get(k)
            print(f"  {k:34s} pros {D2.mmss(med[k])}   bot {D2.mmss(b) if b is not None else '--'}")


if __name__ == "__main__":
    sys.exit(main())
