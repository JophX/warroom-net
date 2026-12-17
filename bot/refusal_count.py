"""Plan v2 P1: what the game refuses when the bot really plays. Played games only; every game logs its frames, the orders
sent and refused, refused orders by type, and any stretch where the Policy has stopped giving orders.

    python -m bot.refusal_count --model <checkpoint> --games 12 --levels easy,hard --parallel 16 --out <results.jsonl>
    python -m bot.refusal_count --summary <results.jsonl>
"""
import argparse
import json
import os
import sys
import zlib
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

from bot import bridge as B, d2_video as D2, ladder, obs_spec as S
from bot.eval_games import SIDES, one
from bot.fogcheck import rows_out_of_view
import numpy as np
from bot.imitate import Policy, map_name_of, pick_plan, play_library
from bot import adjudicate as ADJ
from bot.eval_games import Adjudicated
from bot.online import parse_level, aggro_config, cheat_pct       # the very parse the RL roll uses (online.play): level string -> (AI level, oil, no_cheat)
from bot.policy_flags import roll_flags  # the very Policy flags the RL roll uses (online.play: Scored(..., **roll_flags(a.legal_menu), plan=plan))


def score(r: dict) -> float:
    """W/L/N -> reward exactly as online.play scores a played game (timeout_reward default -1): a decided game +-1 (ladder.result's winner,
    the same reader as RL's rl.outcome), a game that reached the time limit with no winner -1 (draw/time-out counts as a loss, 31 Oct),
    a game that never ran 0 (not a result)."""
    if r.get("won") is True:
        return 1.0
    if r.get("won") is False:
        return -1.0
    return -1.0 if r.get("length_s") else 0.0


MIN_GAME_S = 60          # a game that ends before this, or in which the bot sent no order, never played (5 Nov: hosta v7 hard game 57 was recorded with length_s 0, sent 0)


def failed_why(r: dict) -> str:
    """Why a result row is a game that never played ("" when it did). Same rule as bot.v7_gate.row_failed (tests/test_failed_row_5nov.py)."""
    if "sent" not in r:
        return ""
    if (r.get("length_s") or 0) < MIN_GAME_S:
        return f"length_s {r.get('length_s')} < {MIN_GAME_S}"
    if not r.get("sent"):
        return "sent 0"
    return ""


def game(job: tuple) -> dict:
    """One game; a game that never played (failed_why) is played once more with the same seed, and if it fails again its row says failed."""
    r = _game_once(job)
    why = failed_why(r)
    if why:
        print(f"game {r.get('game')} {r.get('level')} never played ({why}): played once more", flush=True)
        r = _game_once(job)
        why = failed_why(r)
        if why:
            r["failed"], r["failed_why"] = True, why
    return r


def _game_once(job: tuple) -> dict:
    a, work, level, g = job
    # (1 Nov) oil-capture smoke test: "easy+oil" plays the stock "easy" AI with the engine's one-shot capture
    # assist (WarRoomGhost.cpp oilCaptureUpdate, ais[].oil_capture) switched on; "level" in the result keeps the
    # "+oil" suffix so the two conditions are told apart, "ai_level" is what the game is actually told
    from bot import league as LG
    lg = None       # (League) "league:<member>": the second seat is that pool member (frozen, bot/league.py), not the built-in AI
    if LG.is_league(level):
        if ":" not in level or not getattr(a, "league_run", ""):
            raise RuntimeError("a league gate level is league:<member> and needs --league-run (the folder with LEAGUE_POOL.json and league/)")
        lg = LG.pick(a.league_run, g, level)
        ai_level, oil_capture, no_cheat = "hard", False, False
    else:
        ai_level, oil_capture, no_cheat = parse_level(level)
    aggro_cfg = aggro_config(level) if lg is None else None
    no_cheat = no_cheat or bool(getattr(a, "no_cheat", False))
    opp = a.opponent
    if not opp or opp.lower() in ("all", "random", "each"):
        opp = SIDES[g % 3]
    # (31 Oct) a top player's winning game on this map and match-up, as in eval_games --plan. Off by default
    plan = pick_plan(a.map_name or map_name_of(a.map), "USA", "USA", rng=np.random.default_rng(g), general="USA",
                     path=play_library(a.model)) if a.plan else None      # (v7) a v7 model: plans_v7.npz
    if a.plan and plan is None:
        raise RuntimeError("--plan but no plan for this map")
    # (3 Nov) the roll's own Policy configuration: upgrade mask, button rules (which load the power rules) and the legal menu come
    # from roll_flags(), so a gate cannot play a different bot from the RL games (gate 66 refusals/game v 2.0 in the roll)
    pol = Policy(a.model, plan=plan, seed=g, temperature=a.temperature, map_name=a.map_name or map_name_of(a.map),
                 units_decode=a.units_decode, move_bias=a.move_bias, blank_hist=getattr(a, "blank_hist", None) or None,
                 type_bias=getattr(a, "type_bias", None) or None, end_bias=getattr(a, "end_bias", None) or None, **roll_flags(a.legal_menu))
    refused, sent, sent_units = Counter(), Counter(), Counter()
    s = {"illegal": 0, "sent": 0, "last": [], "frames": 0, "idle_from": None, "idle": 0, "decisions": 0, "first_idle": None,
         "fog_seen": 0, "fog_leaks": 0}

    obs_w = lambda: s.get("map_w")
    adjud = ADJ.from_args(a, g, level) if lg is None else None       # None unless --adjudicate (bot/adjudicate.py): then the game is read every 30 game seconds
    s["adj_audit"] = bool(adjud.audit) if adjud is not None else None

    def act(obs):
        h = obs.header
        s["frames"] = h["frame"]
        s["map_w"] = h.get("map_w")
        for t, nu in zip(s["last"], s.get("last_n", [])):
            (refused if h["illegal"] > s["illegal"] else sent if h["sent"] > s["sent"] else Counter())[t] += 1
            if h["illegal"] <= s["illegal"] and h["sent"] > s["sent"]:
                sent_units[t] += nu      # (5 Nov) units named by the sent orders, per type: units per order in games (V7_REGRESSION)
        s["illegal"], s["sent"] = h["illegal"], h["sent"]
        seen, bad = rows_out_of_view(obs.entities, obs.planes[S.PLANE_NAMES.index("fog")], float(h.get("map_w") or 1000.0) / S.GRID)
        s["fog_seen"] += seen
        s["fog_leaks"] += len(bad)
        # the control: the same test with the fog plane turned 180 degrees must fire, or a clean result means nothing
        fog = obs.planes[S.PLANE_NAMES.index("fog")]
        s["fog_control"] = s.get("fog_control", 0) + len(rows_out_of_view(obs.entities, fog[::-1, ::-1], float(h.get("map_w") or 1000.0) / S.GRID)[1])
        clear = np.argwhere(fog == 255)
        for r in bad:
            e = obs.entities[r]
            cell = np.array([e[S.ENTITY.index("y")], e[S.ENTITY.index("x")]]) * S.GRID
            cells = int(np.ceil(np.abs(clear + 0.5 - cell).max(1).min())) if len(clear) else 99
            kind = "structure" if e[S.ENTITY.index("structure")] else "other"
            s.setdefault("fog_dist", Counter())[f"{kind} {cells}"] += 1
        for r in bad[:max(0, 40 - len(s.setdefault("fog_rows", [])))]:
            e = obs.entities[r]
            s["fog_rows"].append([h["frame"], int(e[S.ENTITY.index("template")]), round(float(e[S.ENTITY.index("x")]), 4), round(float(e[S.ENTITY.index("y")]), 4),
                                  int(e[S.ENTITY.index("structure")]), float(e[S.ENTITY.index("stealthed")]), int(obs.ids[r])])
        if adjud is not None and h["frame"] / 60.0 >= s.get("adj_next", 0.0):
            s["adj_next"] = h["frame"] / 60.0 + ADJ.STEP_S
            hit = adjud.check(ADJ.read_samples(drill["session"] + ".samples.jsonl"))
            if hit is not None:
                raise Adjudicated(hit["t"], hit["kind"], hit["won"], hit["p"])
        orders = pol.act(obs)
        s["last"] = [o.type for o in orders if o.type != "noop"]
        s["last_n"] = [len(o.units or []) for o in orders if o.type != "noop"]
        s["decisions"] += 1
        if not s["last"]:
            s["idle"] += 1
            if s["idle_from"] is None:
                s["idle_from"] = h["frame"]
                s["first_idle"] = s["first_idle"] if s["first_idle"] is not None else h["frame"]
        else:
            s["idle_from"] = None
        return orders

    lvl_code = ai_level[0] + ("o" if oil_capture else "") + ("n" if no_cheat else "")
    tag = f"rc{lvl_code}{g}_{zlib.crc32(work.encode()):08x}"     # names the bridge: runs side by side on one machine must differ
    drill = {"title": "refusals", "map": a.map, "faction": "FactionAmerica", "observer": True, "end_on_win": True, "cash": a.cash,
             "max_s": a.minutes * 60, "seed": 2000 + a.seed_offset + g, "you_slot": 0, "holograms": False, "steps": [],
             "session": os.path.join(work, f"{tag}.session.json"),
             "bots": [{"slot": 1, "faction": "FactionAmerica", "start": g % 2, "color": 2}],
             "ais": [{"slot": 2, "level": ai_level, "faction": opp, "start": 1 - g % 2, "color": 1,
                      "oil_capture": oil_capture, "no_cheat": no_cheat, **({"cheat_pct": cheat_pct(level)} if cheat_pct(level) < 100 else {}), **({"aggro": aggro_cfg} if aggro_cfg else {})}]}      # never fair_economy (a flat $250 / 5 s deposit for the AI): the rungs are medium_nocheat+oil / hard_nocheat+oil, as in online.play
    act2 = None
    if lg is not None:
        opp_pol = Policy(lg["path"], plan=None, seed=g + 5_000_003, temperature=a.temperature, map_name=a.map_name or map_name_of(a.map),
                         units_decode=a.units_decode, move_bias=a.move_bias, blank_hist=getattr(a, "blank_hist", None) or None,
                         type_bias=getattr(a, "type_bias", None) or None, end_bias=getattr(a, "end_bias", None) or None, **roll_flags(a.legal_menu))
        act2 = opp_pol.act
        drill.pop("ais")
        drill["bots"] = [drill["bots"][0], {"slot": 2, "faction": "FactionAmerica", "start": 1 - g % 2, "color": 1}]
    r = one(drill, work, tag, act, policy2=act2)
    r.update(league=lg["name"] if lg else None, level=level, game=g, opponent=opp, frames=s["frames"], decisions=s["decisions"], sent=s["sent"], illegal=s["illegal"],
             refused=dict(refused), sent_by_type=dict(sent), idle_decisions=s["idle"], first_idle_frame=s["first_idle"],
             masks=getattr(pol, "masks", 0), fog_seen=s["fog_seen"], fog_leaks=s["fog_leaks"], fog_rows=s.get("fog_rows", []), fog_control=s.get("fog_control", 0), fog_dist=dict(s.get("fog_dist", {})), map_w=obs_w(),
             # still idle at the end: the bot had stopped for good
             idle_to_end_from=s["idle_from"],
             # (5 Nov) the device the policy sampled on: cuda (bf16 autocast, cuda generator) and cpu (fp32, cpu generator) play different games from the same seed (PC v hosts, hard_aggro game 0: 648 s v 323 s)
             policy_device=getattr(pol, "dev", None))
    r["plan"] = (plan["gid"], plan["name"]) if plan else None
    r["type_logit_adjust"] = pol.type_w is not None      # (4 Nov fix 1) the training type weights were divided out of the type logits
    r["units_decode"], r["move_bias"], r["blank_hist"] = pol.units_decode, pol.move_bias, pol.blank_hist      # (5 Nov, V7_REGRESSION fixes A and B)
    r["sent_units_by_type"] = dict(sent_units)
    r["type_bias"], r["end_bias"] = pol.type_bias_src, pol.end_bias_src     # (5 Nov, round 2) the bias files that played, None = off
    r.setdefault("adjudicated", None), r.setdefault("adj_t", None), r.setdefault("adj_p", None)
    r["adj_audit"] = s["adj_audit"]
    r["adj_would"] = adjud.would if adjud is not None else None
    r["adj_hold"] = adjud.W if adjud is not None else None      # (5 Nov) the loss hold in force (s): W=60 rows are the old protocol, W=240 the new one
    r["adj_trace"] = list(adjud.trace_log) if adjud is not None and adjud.audit else None      # audit games: [[t, p], ...] every 30 s
    r["adj_would_win"] = adjud.would_win if adjud is not None else None      # the strict win rule's first hit when wins are off (measurement only)      # True: this game was never adjudicated, whatever the rule said
    r["reward"] = score(r)
    return r


def summary(path: str) -> None:
    rows = [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()]
    if not rows:
        print("no games")
        return
    refused, sent = Counter(), Counter()
    for r in rows:
        refused.update(r["refused"])
        sent.update(r["sent_by_type"])
    frames = sum(r["frames"] for r in rows)
    print(f"{len(rows)} games, {frames:,} frames; orders sent {sum(r['sent'] for r in rows):,}, refused {sum(r['illegal'] for r in rows):,}")
    print(f"fog test on the live view: {sum(r.get('fog_leaks', 0) for r in rows):,} enemy rows out of view among "
          f"{sum(r.get('fog_seen', 0) for r in rows):,} shown as in view")
    for t, n in refused.most_common():
        print(f"  {t:26s} refused {n:6d}  sent {sent[t]:6d}  ({100 * n / max(1, n + sent[t]):.1f}% refused)")
    for level in sorted({r["level"] for r in rows}):
        g = [r for r in rows if r["level"] == level]
        w, l = sum(r["won"] is True for r in g), sum(r["won"] is False for r in g)
        print(f"  {level}: scored as RL does (time-out = loss): {w} W / {len(g) - w} L of {len(g)} = {100 * w / len(g):.0f}% (gate: 70% over 60)")
        stopped = [r for r in g if r["idle_to_end_from"] is not None]
        med = sorted(r["buildings_destroyed"] or 0 for r in g)[len(g) // 2]
        print(f"  {level}: won {w}, lost {l}, no result {len(g) - w - l} of {len(g)}; buildings destroyed median {med}; "
              f"bot stopped for good in {len(stopped)}, median at "
              f"{sorted(r['idle_to_end_from'] for r in stopped)[len(stopped) // 2] / 60 if stopped else 0:.0f} s")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bot.refusal_count")
    ap.add_argument("--model", default="")
    ap.add_argument("--games", type=int, default=12, help="per level")
    ap.add_argument("--levels", default="easy,hard")
    ap.add_argument("--minutes", type=float, default=25)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--units-decode", default="asc", choices=["asc", "any"],
                    help="(5 Nov) the units pointer's row rule: asc = each pick after the last (before), any = any row not picked "
                         "yet (docs/V7_REGRESSION.md fix A)")
    ap.add_argument("--blank-hist", default="", choices=["", "all", "order", "order+gap"],
                    help="(it10) blank the same history inputs as training's --hist-drop 1.0 --hist-drop-fields; empty = off")
    ap.add_argument("--move-bias", type=float, default=0.0, help="(5 Nov) subtracted from the move type logit; 0 = off (fix B)")
    ap.add_argument("--type-bias", default="", help="(5 Nov, round 2) a bias_vectors.py file: its 'type' vector is subtracted from the "
                                                    "type logits; empty = off")
    ap.add_argument("--end-bias", default="", help="(5 Nov, round 2) a bias_vectors.py file: its 'end' vector, for the drawn type, is "
                                                   "added to the units pointer's END logit; empty = off")
    ap.add_argument("--seed-offset", type=int, default=100)
    ap.add_argument("--map", default=D2.VENDETTA, help="map path, as ladder.MAPS writes it")
    ap.add_argument("--map-name", default="", help="the map the model is told it is on, when --map is a test copy")
    ap.add_argument("--opponent", default="FactionAmerica", help="the AI's side (default: FactionAmerica; 'all' or 'random' for all three in turn)")
    ap.add_argument("--no-cheat", action="store_true", default=False, help="suppress SkirmishScripts money cheats and enable fair economy")
    ap.add_argument("--cash", type=int, default=10500, help="start money; the 3 oils map script sets 10,500, which the test copy has lost")
    ap.add_argument("--upgrade-mask", action="store_true", help="ignored: always on, as in the roll (bot/policy_flags.roll_flags)")
    ap.add_argument("--power-lock", action="store_true", help="ignored: in force through the button rules, as in the roll")
    ap.add_argument("--button-rules", action="store_true", help="ignored: always on, as in the roll")
    ap.add_argument("--no-legal-menu", dest="legal_menu", action="store_false", default=True, help="the legal menu is on, as in the roll; this turns it off (only to measure that)")
    ap.add_argument("--adjudicate", action="store_true", default=False, help="OFF by default: end decided games and dead stalemates early (bot/adjudicate.py, docs/ADJUDICATION.md)")
    ap.add_argument("--adjudicate-wins", action="store_true", default=False, help="also end games the predictor calls WON (strict rule). OFF: a bot that dominates but does not close out a game would be scored a win")
    ap.add_argument("--adjudicate-audit", type=float, default=0.0, help="share of games always played to the end, to keep measuring the adjudication error (e.g. 0.1)")
    ap.add_argument("--adjudicate-hold", type=float, default=None, help="seconds p must stay below p_lo before a loss is called (default bot/adjudicate_settings.json: 240; 60 until 5 Nov)")
    ap.add_argument("--adjudicate-model", default="", help="predictor weights (default bot/adjudicate_model.json)")
    ap.add_argument("--adjudicate-settings", default="", help="rule settings (default bot/adjudicate_settings.json)")
    ap.add_argument("--parallel", type=int, default=16)
    ap.add_argument("--plan", action="store_true", default=True, help="a top player's plan each game, as in the roll (default: on)")
    ap.add_argument("--no-plan", dest="plan", action="store_false", help="no plan (only to measure that)")
    ap.add_argument("--league-run", default="", help="(League) the folder with LEAGUE_POOL.json and league/ (the run root on the host); for levels league:<member>")
    ap.add_argument("--only", default="", help="only these games (e.g. 11,12,38), same seeds as in the full run")
    ap.add_argument("--out", default="")
    ap.add_argument("--work", default="")
    ap.add_argument("--summary", default="")
    a = ap.parse_args(argv)
    if a.summary:
        summary(a.summary)
        return 0
    work = a.work or os.path.join(ladder.ROOT, "eval", time.strftime("refusals_%Y%m%d_%H%M%S"))
    os.makedirs(work, exist_ok=True)
    only = {int(x) for x in a.only.split(",")} if a.only else None
    jobs = [(a, work, level, g) for level in a.levels.split(",") for g in range(a.games) if only is None or g in only]
    failed = 0
    with ProcessPoolExecutor(a.parallel) as pool, open(a.out, "a", encoding="utf-8") as f:
        for i, fut in enumerate(as_completed([pool.submit(game, j) for j in jobs])):
            try:
                r = fut.result()
            except Exception as e:      # one game that never started or crashed must not end the whole run (a full disk too); (5 Nov)
                # any exception: before, one game's JSONDecodeError raised out of this loop, and the pool's shutdown then waited for
                # the other 23 games and wrote none of their rows (hosta v7fixA). That game has no row: a resume plays it again
                print(f"[{i + 1}/{len(jobs)}] failed: {type(e).__name__}: {e}", flush=True)
                failed += 1
                if failed >= 8:      # something is wrong with the machine, and each failed game can leave a 522 MB crash dump
                    pool.shutdown(wait=False, cancel_futures=True)
                    raise SystemExit(f"stopped: {failed} failed starts in a row")
                continue
            failed = 0
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"[{i + 1}/{len(jobs)}] {r['level']} {r['game']}: won={r['won']} {r['frames'] / 60:.0f} s, sent {r['sent']}, refused {r['illegal']}, "
                  f"stopped {r['idle_to_end_from']}", flush=True)
    summary(a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
