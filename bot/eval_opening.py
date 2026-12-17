"""Score a model's opening against the top players': several games against Easy on Vendetta (USA, lockstep, fast),
each scored on whether and when it reached every step that most winning top-USA players reach by 4:30.

    venv\\Scripts\\python -m bot.eval_opening --model D:\\WarRoomEngine\\bot\\models\\d2B\\best.pt --games 8
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import bridge as B, d2_video as D2  # noqa: E402

OUT = r"C:\WarRoomBot\eval"
E = B.S.ENTITY.index


def audit(frames, names: list, session: dict | None = None) -> dict:
    """The mistakes no top player makes, measured from one player's observations [(frame, entities, ids)]:
    buildings left unfinished (no progress for 15 s), the most copies of each building it had at once, money sunk
    in buildings never finished, and the trade (units lost vs destroyed) from the game's own result.
    bot/validate_audit.py checks it passes top players' games and flags known-bad ones."""
    progress, flagged, tl = {}, set(), {}
    wasted, abandoned, most = 0.0, [], {}
    for f, ent, ids in frames:
        counts = {}
        for r in range(len(ids)):
            if ent[r, E("relation")] != 0 or not ent[r, E("structure")] or not ids[r]:
                continue
            nm = names[int(ent[r, E("template")])][0]
            if nm.startswith(("Tech", "Civilian")):
                continue                         # captured or neutral buildings: not something the player built
            counts[nm] = counts.get(nm, 0) + 1
            b, i = float(ent[r, E("built")]), int(ids[r])
            if b >= 1.0:
                continue
            last = progress.get(i)
            # a worker on it (walking there or building) means it isn't left: only no progress AND no worker counts
            if last is None or abs(last[1] - b) > 1e-4 or ent[r, E("has_builder")] > 0:
                progress[i] = (f, b)
            elif f - last[0] >= 15 * 60 and i not in flagged:
                flagged.add(i)
                abandoned.append((nm, round(b * 100), round(f / 60)))
                wasted += float(ent[r, E("cost")]) * 1000
        bucket = f // BUCKET
        for k, v in counts.items():
            most[k] = max(most.get(k, 0), v)
            tl.setdefault(bucket, {})
            tl[bucket][k] = max(tl[bucket].get(k, 0), v)
    out = {"abandoned": abandoned, "wasted": wasted, "most": most, "timeline": tl}
    bot = next((sd for sd in (session or {}).get("sides", []) if sd.get("name") == "WarRoom Bot"), {})
    out.update({k: bot.get(k) for k in ("units_lost", "units_destroyed", "buildings_lost", "money_earned", "defeated")})
    return out


BUCKET = 30 * 60            # the audit compares counts within 30-second windows of game time
RARE = 0.05                 # a mistake: something this faction's top players do in under 5% of games / of times


def frames_npz(d):
    off = np.concatenate([[0], np.cumsum(d["ent_n"])])
    for i in range(len(d["type"])):
        yield int(d["frame"][i]), d["ent"][off[i]:off[i + 1]].astype(np.float32), d["ids"][off[i]:off[i + 1]]


def pro_audits(names: list, files: list[str], faction: int) -> list[dict]:
    """The audit of every top-player game of one faction (the reference the bot is judged against)."""
    out = []
    for p in files:
        d = np.load(p)
        if int(d["scalars"][0][B.S.SCALAR.index("faction")]) == faction:
            out.append(audit(frames_npz(d), names))
    return out


def reference(audits: list[dict]) -> dict:
    """What top players do: how often they leave each building type unfinished with no worker on it (share of
    games), and the most copies of each building any of them had in each 30-second window."""
    ab, most = Counter(), {}
    for a in audits:
        for nm in {x[0] for x in a["abandoned"]}:
            ab[nm] += 1
        for bk, c in a["timeline"].items():
            for k, v in c.items():
                most[(bk, k)] = max(most.get((bk, k), 0), v)
    return {"games": len(audits), "abandon_rate": {k: v / max(1, len(audits)) for k, v in ab.items()}, "most": most}


def verdict(a: dict, ref: dict) -> list[str]:
    """The audit's findings that the top players of the same faction don't show: a building type left unfinished
    with nobody on it that they leave in under 5% of games, or more copies of a building than any of them had at
    that point of the game."""
    out = []
    for nm, pct, s in a["abandoned"]:
        if ref["abandon_rate"].get(nm, 0.0) < RARE:
            out.append(f"left {nm} unfinished at {pct}% with no worker ({s // 60}:{s % 60:02d}); top players do in "
                       f"{ref['abandon_rate'].get(nm, 0.0):.0%} of games")
    seen = set()
    for bk in sorted(a["timeline"]):
        if (bk + 1) * BUCKET / 60 > 270:
            break                            # the reference covers the first 4:30 only
        for k, v in a["timeline"][bk].items():
            lim = ref["most"].get((bk, k), 0)
            if v > max(1, lim) and k not in seen:
                seen.add(k)
                out.append(f"{v} {k} at {bk * BUCKET // 3600}:{(bk * BUCKET // 60) % 60:02d}; no top player had more "
                           f"than {lim} then")
    return out


def fails(findings: list[str]) -> bool:
    """A game fails the audit with 3+ findings or 2+ buildings left unfinished: set on held-out top players' games
    (0 of 100 USA, 4 of 360 overall fail) and the 28 Oct spar game (4 findings, 2 abandoned: fails)."""
    return len(findings) >= 3 or sum("unfinished" in x for x in findings) >= 2


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m bot.eval_opening")
    ap.add_argument("--model", required=True)
    ap.add_argument("--games", type=int, default=8)
    ap.add_argument("--seconds", type=float, default=270)
    ap.add_argument("--tag", default="")
    ap.add_argument("--temperature", type=float, default=0.8, help="sampling temperature of every head")
    ap.add_argument("--delay-temperature", type=float, default=None, help="the delay head's own (default: the same)")
    args = ap.parse_args(argv)
    names = B.templates()
    med, share, pro_games = D2.pro_opening(names)
    steps = [k for k in sorted(med, key=med.get) if share[k] >= 0.5 and med[k] <= args.seconds and med[k] > 0]
    out = os.path.join(OUT, time.strftime("eval_%Y%m%d_%H%M%S") + (f"_{args.tag}" if args.tag else ""))
    os.makedirs(out, exist_ok=True)
    games, repeats, sent, refused, decisions, audits = [], [], 0, 0, 0, []
    ref = reference(pro_audits(names, sorted(glob.glob(os.path.join(D2.DATA, '*.npz'))), D2.USA))
    t0 = time.time()
    for g in range(args.games):
        drill = {"title": "eval", "map": D2.VENDETTA, "faction": "FactionAmerica", "observer": True, "end_on_win": True,
                 "max_s": args.seconds, "seed": 1000 + g, "you_slot": 0, "holograms": False, "steps": [],
                 "session": os.path.join(out, f"g{g}.session.json"),
                 "bots": [{"slot": 1, "faction": "FactionAmerica", "start": g % 2, "color": 2}],
                 "ais": [{"slot": 2, "level": "easy", "faction": "FactionGLA", "start": 1 - g % 2, "color": 1}]}
        log = D2.play(drill, out, f"ev{g}", False, args.model, seed=g, temperature=args.temperature,
                      delay_temperature=args.delay_temperature)
        games.append(D2.opening(log, names))
        try:
            with open(drill["session"], encoding="utf-8") as f:
                session = json.load(f)
        except (OSError, ValueError):
            session = None
        audits.append(audit([(f, o.entities, o.ids) for f, o, _, _ in log], names, session))
        h = log[-1][3]
        sent += h["sent"]
        refused += h["illegal"]
        decisions += len(log)
        # wasted decisions: the same order type with the same units again within 5 s
        run, prev = 0, None
        for f, _, os_, _ in log:
            key = (os_[0].type, tuple(os_[0].units))
            if prev and key == prev[1] and f - prev[0] < 300:
                run += 1
            prev = (f, key)
        repeats.append(run / max(1, len(log)))
    res = {"model": args.model, "games": args.games, "pro_games": pro_games, "steps": {}}
    print(f"{args.games} games in {time.time() - t0:.0f} s; {decisions} decisions, orders sent {sent}, refused {refused}; "
          f"repeated orders {np.mean(repeats):.0%} of decisions")
    print(f"{'step (most winning top-USA players do it by 4:30)':52s} {'pros':>6s} {'bot reached':>12s} {'bot median':>11s}")
    hit = 0
    for k in steps:
        ts = [gm[k] for gm in games if k in gm]
        hit += len(ts)
        res["steps"][k] = {"pros_median": med[k], "pros_share": share[k], "bot_share": len(ts) / args.games,
                           "bot_median": float(np.median(ts)) if ts else None}
        print(f"  {k:50s} {D2.mmss(med[k]):>6s} {len(ts):>5d}/{args.games:<6d} {D2.mmss(np.median(ts)) if ts else '--':>11s}")
    res["coverage"] = hit / max(1, len(steps) * args.games)
    res["repeated"] = float(np.mean(repeats))
    print(f"opening coverage: {res['coverage']:.0%} of (step, game) pairs reached  (first appearances only: NOT evidence of a good build)")
    print(f"\nAUDIT: what fewer than {RARE:.0%} of {ref['games']} top USA players' games show (or more than any of them) (bot/validate_audit.py tests this check)")
    failed = 0
    for g, a in enumerate(audits):
        v = verdict(a, ref)
        bad = fails(v)
        failed += bad
        print(f"  game {g + 1}: {'FAIL' if bad else 'pass'} ({len(v)} findings) " + ("; ".join(v) if v else ""))
    print(f"  games failing the audit: {failed}/{args.games}   (rule: 3+ findings or 2+ abandoned buildings; "
          f"0/100 held-out top USA games fail it, 1.1% of all 360)")
    print(f"  trade against Easy over {D2.mmss(args.seconds)}: units lost {sum(a.get('units_lost') or 0 for a in audits)}, destroyed "
          f"{sum(a.get('units_destroyed') or 0 for a in audits)}; money earned median "
          f"${np.median([a.get('money_earned') or 0 for a in audits]):,.0f}  (a short game against Easy: not a strength test)")
    res["audit"] = [{k: v for k, v in a.items() if k != "timeline"} for a in audits]
    res["verdicts"] = [verdict(a, ref) for a in audits]
    with open(os.path.join(out, "result.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    sys.exit(main())
