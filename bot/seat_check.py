"""Does the bot's view hear what a player hears? (29 Oct)

    python -m bot.seat_check 4454211 3928595

For each game and seat: the trainer replays it from that player's seat (bot/seat_watch.py) with the view's event log
on (WARROOM_EVENTS_LOG). What the game told that seat (its announcer lines and radar blips) is compared with the
events the view recorded for that player: per kind, how many, and how many at the same frame.
"""
from __future__ import annotations

import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import obs_spec as S, seat_watch as W  # noqa: E402

EV = {n: i + 1 for i, n in enumerate(S.EVENTS)}
# what the game tells a seat -> the view's event kind
RADAR_KIND = {3: "under_attack", 10: "unit_lost", 7: "battle_plan", 8: "stealth_found", 9: "stealth_revealed",
              6: "infiltration"}
EVA_KIND = {"SUPERWEAPONDETECTED": "superweapon_built", "SUPERWEAPONLAUNCHED": "superweapon_launched",
            "BUILDINGLOST": "building_lost"}


def told(path: str) -> list[tuple[int, str]]:
    out = []
    for line in open(path):
        p = line.rstrip("\n").split("\t")
        if p[1] == "radar" and int(p[2]) in RADAR_KIND:
            out.append((int(p[0]), RADAR_KIND[int(p[2])]))
        elif p[1] == "eva":
            if "GPS_SCRAMBLER" in p[2].upper() or "SNEAK_ATTACK" in p[2].upper():
                out.append((int(p[0]), "power_launched"))
            else:
                for k, v in EVA_KIND.items():
                    if p[2].upper().startswith(k):
                        out.append((int(p[0]), v))
    return out


def main(argv=None):
    from bot import jobs
    games = [g.strip() for g in ((argv if argv is not None else sys.argv[1:]) or ["4454211"])]
    bad = 0
    for gi, g in enumerate(games):
        jobs.update("seats", "Event check: what the game tells each seat vs the bot's view", gi, len(games), "games")
        for seat in (0, 1):
            out = os.path.join(W.OUT, f"{g}_{seat}")
            evlog = os.path.join(W.OUT, f"{g}_{seat}.events.tsv")
            if os.path.isfile(evlog):
                os.remove(evlog)
            os.environ["WARROOM_EVENTS_LOG"] = evlog
            W.main([g, "--seat", str(seat), "--every", "600"])
            player = None
            for line in open(os.path.join(out, "seat.drill.json")):
                if '"view_as"' in line:
                    player = int(line.split(":")[1].strip().rstrip(","))
            names = {v: k for k, v in EV.items()}
            mine = [(int(p[0]), names[int(p[1])]) for p in (ln.split("\t") for ln in open(evlog))
                    if int(p[2]) in (-1, player)]
            real = told(os.path.join(out, "told.tsv"))
            cr, cm = Counter(k for _, k in real), Counter(k for _, k in mine)
            # as multisets: several of a kind on one frame (11 stealth reveals in 3608945) are several (30 Oct; the set
            # intersection before counted them once and showed a difference that wasn't there)
            same = Counter(k for f, k in (Counter(real) & Counter(mine)).elements())
            print(f"\n{g} seat {seat} (player {player}): kind, told by the game, in the view, at the same frame")
            for k in S.EVENTS:
                if cr[k] or cm[k]:
                    flag = "" if cr[k] == cm[k] == same[k] else "   <-- differs"
                    bad += bool(flag)
                    print(f"  {k:22s} {cr[k]:5d} {cm[k]:5d} {same[k]:5d}{flag}")
    jobs.finish("seats")
    print(f"\n{bad} kinds differ")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
