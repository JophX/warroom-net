"""Strength, not looks: full games (up to 25 minutes) of a model against the stock computer players.

    venv\\Scripts\\python -m bot.eval_games --model D:\\WarRoomEngine\\bot\\models\\d2D\\best.pt --games 6
    venv\\Scripts\\python -m bot.eval_games --policy random --games 3 --levels easy     # the control

Bot USA on Vendetta against Easy, Medium and Hard of every side in turn, both start positions. Each game: who won
(the ladder's own result reader: one side left standing before the time limit), or no result, plus money earned
and units lost / destroyed. The control is D1's random-but-legal test bot: it should never win, which shows the
harness reports losses as losses.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import select
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import adjudicate as ADJ, bridge as B, d2_video as D2, ladder  # noqa: E402

OUT = os.path.join(ladder.ROOT, "eval")
SIDES = ["FactionGLA", "FactionChina", "FactionAmerica"]


class Resign(Exception):
    """Raised by a policy to end its game at once, at game time args[0] (s): a resign (Silver et al. 2017). Scored and counted as a
    LOSS (31 Oct: "losses should be losses"); it used to come back as won=None, a no-result like a time-out.
    args[1], when given, is the reason (bot/hopeless.py REASONS, "rule_c")."""


class Adjudicated(Exception):
    """Raised by a policy to end its game at once because bot/adjudicate.py called it (--adjudicate): args = (game time s, kind
    "decided"|"stalemate", won True|False|None, p).  A decided game is scored as the side it favours; a stalemate is a time-out (won None)."""


# (actfast-1011) bot.rl_actor --wait-select: between observations, two_seats sleeps in select() on the seats' sockets (woken by the
# game's next message) instead of polling them every 2 ms. The same seats are answered in the same order; only the idle wait changes.
# The 2 ms poll cost ~7% of a core for every second of a league game on hosta (actfast-1011 profile, the design notes). Off: as before.
WAIT_SELECT = False


def _wait_seats(envs, live) -> None:
    """Sleep until a live seat's socket has data (a message or its close) or 0.05 s passed; any seat without a socket: the 2 ms poll."""
    socks = []
    for e, ok in zip(envs, live):
        if not ok:
            continue
        s = getattr(e, "conn", None) or getattr(e, "srv", None)
        if s is None or getattr(e, "closed", False):
            time.sleep(0.002)
            return
        socks.append(s)
    if socks:
        select.select(socks, [], [], 0.05)
    else:
        time.sleep(0.002)


def two_seats(envs, policies, proc):
    """(League, 6 Nov) the lockstep loop of a game with two bots (bot/league.py): the game asks seat 0, then seat 1, each when its own
    next decision is due, so whichever env has an observation is answered. Seat 0's Resign/Adjudicated end the game (they propagate); seat
    0 closed = the game is over; seat 1 closed = it drops out (the engine plays on without it). Returns once the game is over."""
    live = [True] * len(envs)
    while live[0] and proc.poll() is None:
        moved = False
        for i, (e, pol) in enumerate(zip(envs, policies)):
            if not live[i] or not e.ready():
                continue
            obs = e.observe(timeout_s=600, alive=lambda: proc.poll() is None)
            if obs is None:
                live[i] = False
                continue
            e.act(pol(obs))
            moved = True
        if not moved:
            if WAIT_SELECT:
                _wait_seats(envs, live)
            else:
                time.sleep(0.002)


def one(drill: dict, out: str, tag: str, policy, bot_name: str = "WarRoom Bot", extra_env: dict | None = None, exe: str | None = None,
        policy2=None) -> dict:
    proc, env = B.start_trainer(drill, os.path.join(out, f"{tag}.drill.json"), tag, extra_env=extra_env, exe=exe)
    clean, quit_s = False, None
    resigned = None
    reason = None
    adj = None
    try:
        if policy2 is not None:       # two bots (the league): env is the list of both seats' environments, in the drill's order
            try:
                two_seats(env, [policy, policy2], proc)
            except Resign as e:
                resigned = float(e.args[0])
                reason = e.args[1] if len(e.args) > 1 else "resign"
            except Adjudicated as e:
                # (13 Nov) --adjudicate-league 1 raises this from seat 0 (two_seats lets it propagate). It was not caught here, so the
                # game left one() as an exception, rl_actor recorded it as an error (won/reward None, a cut segment with reward 0):
                # 368 league losses on 12 Nov 22:25-02:10 gave no -1. The same scoring as the single-seat branch below.
                adj = e.args
            obs = None
            env = env[0]
        while policy2 is None:
            obs = env.observe(timeout_s=600, alive=lambda: proc.poll() is None)
            if obs is None:
                break
            try:
                orders = policy(obs)
            except Resign as e:
                resigned = float(e.args[0])
                reason = e.args[1] if len(e.args) > 1 else "resign"
                break
            except Adjudicated as e:
                adj = e.args
                break
            env.act(orders)
        clean = False
        if adj is not None and obs is not None and B.supports_quit(exe):
            # (5 Nov, exe e1x2) end the game through the engine's own quit: it writes the .rep + sidecar. Else killed in the finally
            quit_s = env.header()["frame"] / 60.0
            clean = B.request_quit(env)
            if clean:
                try:
                    proc.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    clean = False
        if resigned is None and adj is None:
            proc.wait(timeout=120)
    except subprocess.TimeoutExpired:
        pass        # the game has reported and only its wine threads are left
    finally:
        if proc.poll() is None:     # a game left behind keeps its window's X clients: 82 of them filled the display, 30 Oct
            proc.kill()
            proc.wait()
        B.reap_explorers(proc)      # its idle explorer.exe (a game's desktop process) keeps an X client for good: 256 filled :84, 31 Oct
    code = proc.returncode     # why a game ended without a result (31 Oct: 7 of 60 died at 71-140 s, no message in the wine log)
    r = ladder.result(drill["session"], keep_you=bot_name != "WarRoom Bot") or {}
    sides = r.get("sides", [])
    bot = next((i for i, s in enumerate(sides) if s.get("name") == bot_name), None)      # a take-over game: the side carries the player's own name
    won = False if resigned is not None else adj[2] if adj is not None else None if r.get("winner") is None else (r["winner"] == bot)
    b = sides[bot] if bot is not None else {}
    stats_source = "engine" if b.get("money_earned") is not None else None
    if stats_source is None and (adj is not None or resigned is not None):      # killed before the engine wrote its stats: the samples have both sides' cash and spent
        smp = ADJ.stats_from_samples(drill["session"] + ".samples.jsonl")
        if smp.get("money_earned") is not None:
            b = {**b, **smp}
            stats_source = "samples"
    return {"stats_source": stats_source, "won": won, "length_s": resigned if resigned is not None else adj[0] if adj is not None else r.get("length_s"), "resigned": resigned,
            "adjudicated": adj[1] if adj is not None else None, "adj_t": adj[0] if adj is not None else None, "adj_p": adj[3] if adj is not None else None, "resign_reason": reason, "money_earned": b.get("money_earned"),
            "clean_quit": clean, "quit_s": quit_s if clean else None, "units_lost": b.get("units_lost"), "units_destroyed": b.get("units_destroyed"),
            "buildings_lost": b.get("buildings_lost"), "buildings_destroyed": b.get("buildings_destroyed"),
            "built": [x[0] for x in b.get("built", [])], "stats": {k: v for k, v in b.items() if isinstance(v, (int, float))}, "exit_code": code, "exe_md5": B.exe_md5(exe)}


def game(job: tuple) -> dict:
    """One game, in its own process: games side by side (--parallel) on a machine with cores to spare."""
    args, out, level, g = job
    if args.policy == "noop":
        policy = lambda obs: [B.Order(delay_frames=600)]
    elif args.policy == "random":
        rng, names = random.Random(g), B.templates()
        policy = lambda obs: B.random_policy(obs, rng, names)
    else:
        import numpy as np
        from bot.imitate import Policy, map_name_of, pick_plan, play_library
        from bot.policy_flags import roll_flags      # the roll's Policy flags (upgrade mask, button rules, legal menu), one place
        name = map_name_of(D2.VENDETTA)
        plan = None
        if args.plan:       # a top player's winning game on this map, a different one each game; None = the bot's own idea
            plan = pick_plan(name, "USA", SIDES[g % 3][7:].replace("America", "USA"), rng=np.random.default_rng(g), general="USA",
                             path=play_library(args.model))      # (v7) a v7 model: plans_v7.npz
        if args.plan and plan is None:
            raise RuntimeError(f"--plan but no plan for {name!r}")
        policy = Policy(args.model, seed=g, temperature=args.temperature, delay_temperature=args.delay_temperature,
                        map_name=name, plan=plan, **roll_flags(True)).act
    drill = {"title": "eval", "map": D2.VENDETTA, "faction": "FactionAmerica", "observer": True, "end_on_win": True,
             "max_s": args.minutes * 60, "seed": 2000 + args.seed_offset + g, "you_slot": 0, "holograms": False, "steps": [],
             "session": os.path.join(out, f"{level}{g}.session.json"),
             "bots": [{"slot": 1, "faction": "FactionAmerica", "start": g % 2, "color": 2}],
             "ais": [{"slot": 2, "level": level, "faction": SIDES[g % 3], "start": 1 - g % 2, "color": 1}]}
    r = one(drill, out, f"eg{level[0]}{g}", policy)
    r["opponent"], r["level"] = SIDES[g % 3], level
    print(f"  {level} game {g + 1} vs {SIDES[g % 3][7:]}: {'WON' if r['won'] else 'lost' if r['won'] is False else 'no result'}"
          f" at {(r['length_s'] or 0) / 60:.1f} min; earned ${r['money_earned'] or 0:,}; units lost {r['units_lost']}, "
          f"destroyed {r['units_destroyed']}; buildings lost {r['buildings_lost']}, destroyed {r['buildings_destroyed']}",
          flush=True)
    return r


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m bot.eval_games")
    ap.add_argument("--model", default="")
    ap.add_argument("--policy", default="model", choices=["model", "random", "noop"])
    ap.add_argument("--games", type=int, default=6, help="per level")
    ap.add_argument("--levels", default="easy,medium,hard")
    ap.add_argument("--minutes", type=float, default=25)
    ap.add_argument("--tag", default="")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--seed-offset", type=int, default=0, help="a different set of game setups")
    ap.add_argument("--delay-temperature", type=float, default=1.0)
    ap.add_argument("--plan", action="store_true", help="give the bot a top player's plan each game (default: none)")
    ap.add_argument("--parallel", type=int, default=1)
    args = ap.parse_args(argv)
    out = os.path.join(OUT, time.strftime("games_%Y%m%d_%H%M%S") + (f"_{args.tag}" if args.tag else ""))
    os.makedirs(out, exist_ok=True)
    jobs = [(args, out, level, g) for level in args.levels.split(",") for g in range(args.games)]
    t0 = time.time()
    with ProcessPoolExecutor(args.parallel) as pool:
        rows = list(pool.map(game, jobs))
    results = {}
    for level in args.levels.split(","):
        results[level] = [r for r in rows if r["level"] == level]
        w = sum(1 for r in results[level] if r["won"])
        l = sum(1 for r in results[level] if r["won"] is False)
        print(f"{level}: won {w}, lost {l}, no result {len(results[level]) - w - l} of {len(results[level])}", flush=True)
    with open(os.path.join(out, "result.json"), "w", encoding="utf-8") as f:
        json.dump({"model": args.model or args.policy, "plan": args.plan, "results": results}, f, indent=1)
    print(f"done in {time.time() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    sys.exit(main())
