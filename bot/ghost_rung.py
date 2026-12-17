"""The ladder's second rung: open-loop ghosts of top players' real games against the stock computer players.

A ghost gives the orders a top player gave in a real game, when they gave them, without reacting. Here it plays
its real side and start, and the stock computer player at a level takes its real opponent's general and start.
The result says how far a top player's opening alone goes against each level, and the ghosts become fixed
references for the bot later (M4's gate: 80%+ against them).

Reads War Room's test copy of the data (WARROOM_DATA=D:\\WarRoomEngine\\wrdata) and only replays games our build
replays exactly (War Room's measuring job has the verdicts).

    python -m bot.ghost_rung --games 30 --level hard --parallel 6
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

os.environ.setdefault("WARROOM_DATA", r"D:\WarRoomEngine\wrdata")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import ladder  # noqa: E402
from warroom import paths, settings as settings_mod, trainer  # noqa: E402
from warroom.gamedata import GameData  # noqa: E402
from warroom.probuilds import BuildLibrary  # noqa: E402

EXACT_VERSIONS = {"216b3eea-81fb5632", "b9db8815-81fb5632"}
STORE = r"C:\WarRoomBot\Trainer\UserData\WarRoom\statefx.json"


class _App:
    """What trainer.make_ghost_drill needs from War Room: the build library and the game data."""

    def __init__(self):
        self.buildlib = BuildLibrary(None, None, None, None)
        s = settings_mod.load()
        game_dir = s.get("game_dir") or paths.find_game_dirs()[0]
        mod = s.get("mod_dir") or paths.go_game_data_dir()
        base = s.get("generals_dir") or paths.find_generals_dir(game_dir)
        self.gamedata = GameData.load(game_dir, [mod] if mod else [], base)


def candidates(app: _App, n: int, seed: int) -> list[tuple[int, int]]:
    """(game id, the winner's slot) for top players' wins on maps the trainer has, replaying exactly, 10+ minutes."""
    with open(STORE, encoding="utf-8") as f:
        verdicts = json.load(f)["games"]
    have = {m.lower() for m in ladder.RANKED}
    out = []
    for gid, g in app.buildlib.games.items():
        rec = verdicts.get(f"pro_{gid}")
        if not rec or rec.get("error") or g.get("version") not in EXACT_VERSIONS:
            continue
        if (g.get("map") or "").lower() not in have or (g.get("dur") or 0) < 600:
            continue
        win = [p for p in g.get("players") or [] if p.get("won") and p.get("top")]
        if len(win) == 1 and len(g.get("players") or []) == 2:
            out.append((int(gid), win[0]["slot"]))
    random.Random(seed).shuffle(out)
    return out[:n]


def ghost_vs_ai(app: _App, gid: int, slot: int, level: str, out: str, max_s: float) -> str:
    """Write a drill: the ghost in its real seat; the computer player as its real opponent; you only watch."""
    d = trainer.make_ghost_drill(app, gid, slot, holograms=False)
    d.pop("original", None)
    game = app.buildlib.game(gid)
    foe = next(p for p in game["players"] if p["slot"] != slot)
    d.update({"observer": True, "end_on_win": True, "max_s": max_s, "holograms": False, "steps": [],
              "their_workers": [], "their_spent": [],
              "ais": [{"slot": 2, "level": level, "faction": trainer.faction(foe.get("general"), foe.get("side")),
                       "start": d["start"], "color": 0}],
              "session": os.path.join(out, f"g_{gid}_{level}.session.json")})
    path = os.path.join(out, f"g_{gid}_{level}.drill.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1)
    return path


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m bot.ghost_rung")
    p.add_argument("--games", type=int, default=30)
    p.add_argument("--level", default="hard")
    p.add_argument("--parallel", type=int, default=6)
    p.add_argument("--max-s", dest="max_s", type=float, default=2400)
    p.add_argument("--timeout", type=float, default=900)
    p.add_argument("--seed", type=int, default=3)
    args = p.parse_args(argv)
    app = _App()
    out = os.path.join(ladder.OUT, time.strftime("ghosts_%Y%m%d_%H%M%S"))
    os.makedirs(out, exist_ok=True)
    pauser = ladder.Pauser()
    drills = []
    for gid, slot in candidates(app, args.games, args.seed):
        try:
            drills.append((gid, ghost_vs_ai(app, gid, slot, args.level, out, args.max_s)))
        except Exception as e:
            print(f"{gid}: {type(e).__name__}: {e}"[:200], flush=True)
    from concurrent.futures import ThreadPoolExecutor

    def one(item):
        gid, dp = item
        code = ladder.play(dp, timeout_s=args.timeout, pauser=pauser)
        r = ladder.result(dp.replace(".drill.json", ".session.json"))
        who = "no session" if not r else ("no winner" if r["winner"] is None else
                                          ("ghost" if r["sides"][r["winner"]].get("ghost") else args.level))
        print(f"{gid}: {who}, {r['length_s'] if r else 0:.0f} s (exit {code})", flush=True)

    with ThreadPoolExecutor(max_workers=args.parallel) as ex:
        list(ex.map(one, drills))
    pauser.stop.set()
    print(out)


if __name__ == "__main__":
    sys.exit(main())
