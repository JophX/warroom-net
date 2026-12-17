"""System 3's actor (docs/RL_PIPELINE.md): ONE game on a host, its decisions leaving as segments of T while it is played (IMPALA's actor,
Espeholt et al. 2018: the policy runs where the game runs, here on the host's CPU, and its trajectories go to the learner as unrolls).

    python -m bot.rl_actor --run R --spool S --g G --level L --T 32 --out O        (tools/rl/actor_task.sh, one dispatcher task)

R/LATEST.json (the learner's last publish: v, md5, path) names the weights the game starts with. At every segment boundary the actor
reads it again (Segmenter.swap): new weights (another md5) are loaded into the Policy before the next segment's first decision is played,
a new version with the same weights (lr 0) only moves v. The game is online.play with a bot.segment.Segmenter as its seg_hook (no rows
pickle, no prescore), shaping 0 (a segment's rewards are final when it leaves), the time-out -1. A game
whose engine dies leaves its last segment as cut (bootstrapped by the learner, online.gae's rule). One JSON line per game goes to --out.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import sys
import time
import traceback
import uuid

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

MAP = "UserData\\Maps\\!1v1 cxn 3 oils test\\!1v1 cxn 3 oils test.map"
MAP_NAME = "!1v1 cxn 3 oils"


def read_latest(run: str, wait_s: float = 0.0) -> dict:
    """LATEST.json of the run (waits at most wait_s for it to appear: the learner's first publish)."""
    p = os.path.join(run, "LATEST.json")
    t_end = time.time() + wait_s
    while True:
        try:
            with open(p) as f:
                j = json.load(f)
            if j.get("path") and j.get("md5") is not None:
                return j
        except (OSError, ValueError):
            pass
        if time.time() >= t_end:
            raise SystemExit(f"rl_actor: no LATEST.json in {run} after {wait_s:.0f} s (the learner publishes it first)")
        time.sleep(2.0)


class Swapper:
    """Segmenter.swap: the newest published weights, loaded into the Policy only when their md5 differs (checked after the load)."""

    def __init__(self, run: str, v: int, md5: str, int8=None):
        self.run, self.v, self.md5 = run, int(v), md5
        self.int8 = int8                 # (actfast-1011) --int8: the new weights go into the float master, then quantized again
        self.loads = self.errors = self.calls = 0
        self.last_err = ""

    def __call__(self, pol):
        import torch
        from bot.impala import content_md5
        self.calls += 1
        try:
            j = read_latest(self.run)
        except SystemExit as e:
            self.errors += 1
            self.last_err = str(e)[:200]
            return None
        if j["md5"] != self.md5:
            try:
                ck = torch.load(j["path"], map_location="cpu", weights_only=False)
                got = content_md5(ck["state"], ck.get("value", {}))
                if got != j["md5"]:
                    raise ValueError(f"{j['path']}: content md5 {got} != LATEST's {j['md5']}")
                self.surgery(pol, ck)
                if self.int8 is not None and self.int8.master is not None:
                    self.int8.load(pol, ck["state"])
                else:
                    pol.net.load_state_dict(ck["state"])
            except Exception as e:           # an older file pruned, a half-written one: keep playing these weights, try again next time
                self.errors += 1
                self.last_err = repr(e)[:200]
                return None
            self.md5 = j["md5"]
            self.loads += 1
        self.v = max(self.v, int(j["v"]))
        return self.v, self.md5

    def surgery(self, pol, ck: dict) -> None:
        """(memory-1011) New weights with the record input (cfg "seen", bot/seen_mem.py) for a net built without it: the layer is added
        (zero last layer) to the net the load goes into (the int8 master, else the Policy's), so the strict load below takes it. This
        game's Policy has no record (seen_rec None: it was not kept from the start), so the layer stays shut (flag 0) until the game
        ends, and the segment recorder, built from the same start, writes no record either: the learner scores both alike."""
        w = int((ck.get("cfg") or {}).get("seen") or 0)
        net = self.int8.master if self.int8 is not None and self.int8.master is not None else pol.net
        if w and not getattr(net, "seen", 0):
            net.add_seen(w)
            self.surgeries = getattr(self, "surgeries", 0) + 1


def explore_game(a):
    """(explore-1011) This game's bot/explore.Game, or None: always None with --explore-p 0 (bot/explore is not even imported)."""
    if not a.explore_p or a.explore_p <= 0:
        return None
    from bot import explore as EX
    t = EX.choose(a.g, a.explore_p, EX.parse_temps(a.explore_temps))
    return None if t is None else EX.Game(t, EX.parse_heads(a.explore_heads), p=a.explore_p)


def explore_tag(xg, rec: dict) -> dict:
    """(explore-1011) {} for a game that did not explore; else {"explore": temperature} for the league / trig / behav rows, and the game's
    record line gets the full tag with the per-head count of tempered draws."""
    if xg is None:
        return {}
    rec["explore"] = xg.record()
    return {"explore": xg.temp}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bot.rl_actor")
    ap.add_argument("--run", required=True, help="the run's folder on this host (LATEST.json, weights/)")
    ap.add_argument("--spool", required=True, help="this host's spool (bot.stream serve reads <spool>/in)")
    ap.add_argument("--g", type=int, required=True, help="the game's index: its seeds (plan, start positions, engine seed)")
    ap.add_argument("--level", required=True)
    ap.add_argument("--T", type=int, default=64, help="decisions per segment (the unroll length; 64 = the old --chunk)")
    ap.add_argument("--out", required=True, help="one JSON line per game is appended here")
    ap.add_argument("--work", default="", help="the game's scratch folder (removed after the game); default <run>/work/<host>_g<G>_<pid>")
    ap.add_argument("--host", default=socket.gethostname().split(".")[0])
    ap.add_argument("--minutes", type=float, default=40.0)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--map", default=MAP)
    ap.add_argument("--map-name", default=MAP_NAME)
    ap.add_argument("--units-decode", default="", help="the Policy's unit pointer rule (imitate.UNIT_ORDERS); '' = the model's default")
    ap.add_argument("--end-bias", default="", help="a per-type END bias file (Policy end_bias); '' = none")
    ap.add_argument("--move-bias", type=float, default=0.0, help="subtracted from the move type logit (Policy move_bias); 0 = none")
    ap.add_argument("--adjudicate", action="store_true", help="the gate's learned adjudication (bot/adjudicate.py): a decided LOSS ends the "
                    "game (-1), a stalemate too (a time-out, -1); a decided win is never adjudicated in RL (the game plays on)")
    ap.add_argument("--adjudicate-audit", type=float, default=0.1, help="with --adjudicate: the share of games played to the end (by game number)")
    ap.add_argument("--adjudicate-league", type=int, default=0, choices=(0, 1, 2), help="with --adjudicate: league games (scripted families, past selves) get "
                    "their own fitted adjudicator (bot/adjudicate_model_league.json). 0 = none (as before: a league game is never adjudicated), 1 = a decided "
                    "LOSS / a stalemate ends the game (-1), 2 = audit only (every league game plays to the end, the call it would make is logged: adj_would)")
    ap.add_argument("--adjudicate-league-model", default="", help="--adjudicate-league: the model json ('' = bot/adjudicate_model_league.json)")
    ap.add_argument("--adjudicate-league-settings", default="", help="--adjudicate-league: the rule settings json ('' = bot/adjudicate_settings_league.json)")
    ap.add_argument("--pseudo-p", type=float, default=0.0, help="the plan pseudo-rewards (bot/plan_reward.py, AlphaStar's z rewards): each "
                    "stream is active in a game with this probability (AlphaStar: 0.25), drawn from the game number; 0 = none")
    ap.add_argument("--no-plan", action="store_true", help="every game without a plan (online play --no-plan: z_on 0, the plan input blank), "
                    "as the gate's --no-plan; the PlanTrack still records what was made. Default: a library plan, 10%% plan-off (online's default)")
    ap.add_argument("--explore-p", type=float, default=0.0, help="(explore-1011, the design review 4.4) the share of games that explore: "
                    "drawn from the game number; 0 = none (the default: every game as before). Recommended 0.15 (2-3 of 16 slots)")
    ap.add_argument("--explore-temps", default="1.0,1.15,1.3", help="an exploring game's temperature for the explored heads, one of these "
                    "per game (Ape-X's spread); the target policy's tape temperature stays --temperature")
    ap.add_argument("--explore-heads", default="type,tmpl", help="the draws taken at the explore temperature (bot/explore.HEADS)")
    ap.add_argument("--wait-latest-s", type=float, default=600.0)
    ap.add_argument("--keep-work", action="store_true")
    ap.add_argument("--wait-select", action="store_true", help="(actfast-1011) a league game's loop waits in select() on both seats' "
                    "sockets instead of polling them every 2 ms (bot/eval_games.WAIT_SELECT): the same game, less idle CPU")
    ap.add_argument("--int8", action="store_true", help="(actfast-1011) play with a dynamic-int8 copy of the policy net (and of a past league "
                    "member's): bot/actfast.py. The learner and the weights stay float32; the recorded log-probabilities are the int8 policy's own")
    ap.add_argument("--act-timers", action="store_true", help="actpy-1011: per-phase timers (bot/actpy.py) into the result line (act_timers); off = unchanged")
    ap.add_argument("--tpl-cache", action="store_true", help="actor-speed-1212: bridge.templates() reads templates.json once per file version (the scripted opponent re-read it every observation); same content")
    ap.add_argument("--act-lean", action="store_true", help="actpy-1011: skip the per-decision pickle+zlib of the raw observation (unused in segment mode)")
    ap.add_argument("--act-profile", default="", help="actpy-1011: cProfile of the game written to this file (.prof); for finding hot spots, not for production")
    a = ap.parse_args(argv)
    AT = None
    if a.act_timers:
        from bot import actpy as AP
        AT = AP.Timers()
        AT.mark("main_entry")
    import torch
    torch.set_num_threads(1)
    if AT:
        AT.mark("torch_imported")
    from bot import online as O
    from bot import segment as S
    if AT:
        AT.mark("online_imported")
    lat = read_latest(a.run, a.wait_latest_s)
    model, v0, md5 = lat["path"], int(lat["v"]), lat["md5"]
    cfg = torch.load(model, map_location="cpu", weights_only=False)["cfg"]
    if AT:
        AT.mark("latest_cfg_loaded")
    work = a.work or os.path.join(a.run, "work", f"{a.host}_g{a.g}_{os.getpid()}")
    os.makedirs(work, exist_ok=True)
    pa = O.build_parser().parse_args(["play", "--run", a.run, "--map", a.map, "--map-name", a.map_name, "--level", a.level, "--minutes",
                                      str(a.minutes), "--temperature", str(a.temperature), "--it", str(v0), "--weights", model]
                                     + (["--no-plan"] if a.no_plan else []))
    pa.act_timers, pa.act_lean = AT, a.act_lean
    if a.tpl_cache:
        from bot import bridge as _B
        _B.TPL_CACHE = True
    pa.shaping, pa.timeout_reward, pa.model = 0.0, -1.0, None      # segments leave with final rewards; the time-out is a loss
    if a.units_decode:
        pa.units_decode = a.units_decode
    if a.end_bias:
        pa.end_bias = a.end_bias
    if a.move_bias:
        pa.move_bias = a.move_bias
    if a.adjudicate:
        pa.adjudicate, pa.adjudicate_audit, pa.adjudicate_settings, pa.adjudicate_model = True, a.adjudicate_audit, "", ""
        pa.adjudicate_league, pa.adjudicate_league_model, pa.adjudicate_league_settings = a.adjudicate_league, a.adjudicate_league_model, a.adjudicate_league_settings
    ep = f"{a.host}-g{a.g}-{uuid.uuid4().hex[:8]}"
    if a.wait_select:
        from bot import eval_games as EG
        EG.WAIT_SELECT = True
    q8, q8_err = None, []
    if a.int8:
        from bot import actfast as AF
        q8 = AF.Int8()

        def policy_post(pol, who):
            # a failure keeps that net in float32 (counted in the game's line), never the game
            try:
                (q8 if who == "main" else AF.Int8()).install(pol)
            except Exception as e:
                q8_err.append(f"{who}: {type(e).__name__}: {e}"[:200])
        pa.policy_post = policy_post
    swap = Swapper(a.run, v0, md5, int8=q8)
    from bot import plan_reward as PR
    want = PR.active_streams(a.g, a.pseudo_p) if a.pseudo_p > 0 else np.zeros(PR.N_STREAMS, bool)
    xg = explore_game(a)            # (explore-1011) None in most games and always with --explore-p 0: nothing below changes then
    sink = S.SpoolWriter(a.spool)
    if xg is not None:
        from bot import explore as EX
        sink = EX.Header(sink, xg.tag())
    if a.int8:
        sink = AF.Header(sink)        # (actfast-1011) "int8": 1 in every segment header of an int8 game (the learner can split rho by it)
    emit = S.OppHeader(sink)      # (11 Nov, auxopp-1011) the opponent's identity in each segment header ("opp")
    seg = S.Segmenter(a.T, emit, model, {}, meta={"ep": ep, "g": a.g, "host": a.host, "level": a.level, "v": v0, "md5": md5,
                                                  "cfg_md5": S.cfg_md5(cfg), "pseudo_on": want}, swap=swap)
    emit.seg = seg
    if xg is not None:
        xg.wrap_install(seg)
    # (auxopp-1011) who the opponent is, for the learner's opponent-prediction head and the probes (bot/aux_opp.py, tools/probe_opp.py):
    # a game-AI level is known here (online.play's own choice, levels[g % n]); a league member is drawn inside online.play by
    # bot.league.pick, so that one call is wrapped for this game to record the member it draws (segment.recording_pick); put back after
    from bot import league as LG
    levels = a.level.split(",")
    lvl = levels[a.g % len(levels)]
    pick0 = LG.pick
    if LG.is_league(lvl):
        LG.pick = S.recording_pick(pick0, seg)
    elif lvl.startswith(("easy", "medium", "hard")):
        seg.opp = {"family": "gameai", "member": lvl}
    pa.seg_hook = seg
    t0 = time.time()
    res, err = None, ""
    prof = None
    if a.act_profile:
        import cProfile
        prof = cProfile.Profile()
        prof.enable()
    try:
        res = O.play((pa, model, a.g, os.path.join(work, f"g{a.g}.pkl")))
    except BaseException as e:               # the engine died (or the policy raised): what was played so far leaves as a cut segment
        err = "".join(traceback.format_exception_only(type(e), e))[-400:]
        traceback.print_exc()
        if seg.buf and seg.broken is None:
            seg.end(0.0, cut=True, result={"error": err[-200:]})
    LG.pick = pick0
    if prof is not None:
        prof.disable()
        prof.dump_stats(a.act_profile)
    rec = {"g": a.g, "ep": ep, "host": a.host, "level": a.level, "T": a.T, "v0": v0, "md5_0": md5, "v_end": swap.v, "md5_end": swap.md5,
           "swap_calls": swap.calls, "swap_loads": swap.loads, "swap_errors": swap.errors, "swap_err": swap.last_err,
           **({"seen_surgery": swap.surgeries} if getattr(swap, "surgeries", 0) else {}),
           "t_start": round(t0, 3), "t_end": round(time.time(), 3), "wall_s": round(time.time() - t0, 1), "error": err,
           "segments": seg.stats["segments"], "decisions": seg.stats["decisions"], "rows": seg.stats["rows"], "seg_bytes": seg.stats["bytes"],
           "rec_s": round(seg.stats["rec_s"], 2), "chain_bad": seg.stats["chain_bad"], "lost_decisions": seg.stats["lost_decisions"],
           "broken": seg.broken, "broken_tb": seg.stats.get("broken_tb", ""),
           # the plan pseudo-rewards: the streams drawn and active, the game's raw returns (every stream, decay included), the plan's
           # sizes, and what was made (first time each thing was made and kept; the first 60 made, in order) for the behaviour metrics
           "pseudo_want": [int(x) for x in want], "pseudo_on": [int(x) for x in seg.on], "pseudo_raw": [round(float(x), 5) for x in seg.pseudo_raw],
           "plan_sizes": list(seg.tg.sizes()) if seg.tg is not None else None, "no_plan": bool(a.no_plan),
           "made_first": [[k, i, None if t is None else round(t, 1)] for (k, i), t in seg.track.first_made().items()] if seg.track is not None else None,
           "made_seq": [list(x) for x in seg.track.seq[:60]] if seg.track is not None else None,
           # the critic's ground-truth inputs (bot/priv_critic.py): samples seen, errors
           "priv_samples": seg.priv.n_seen if seg.priv is not None else 0, "priv_errors": seg.stats.get("priv_errors", 0),
           "priv_err": seg.stats.get("priv_err", "")}
    from bot import bridge as _B
    rec["exe_md5"] = _B.exe_md5()     # ops-1011 (review 6.9): the engine build that played this game
    if a.int8:      # (actfast-1011) the int8 play: quantizations done (1 + hot swaps), errors (a net left in float32)
        rec.update(int8=1, int8_q=q8.quantized, int8_err=q8_err)
    # (actfast-1011) this process's CPU and its waited children's (the engine), for games per core
    tms = os.times()
    rec.update(cpu_s=round(tms.user + tms.system, 1), cpu_kids_s=round(tms.children_user + tms.children_system, 1))
    if res is not None:
        rec.update({k: res.get(k) for k in ("won", "length_s", "reward", "decisions", "resigned", "cut_reason", "plan_name", "plan_gid", "illegal",
                                            "sent", "desync", "no_samples", "adjudicated", "adj_t", "adj_p", "adj_audit", "adj_would", "adj_win_t",
                                            "adj_win_p", "types", "league", "trig", "behav")})
    xtag = explore_tag(xg, rec)     # (explore-1011) {} unless this game explored: then every row below says so (the curriculum drops them)
    if rec.get("league"):         # the PFSP win rate (bot/league.py): a time-out is not a win
        from bot import league as LG
        LG.record(a.run, a.host, rec["league"]["member"], rec.get("won"), a.g, rec.get("length_s"), v=v0, role=rec["league"].get("role", "past"),
                  jit=rec["league"].get("jit"), exe_md5=rec.get("exe_md5"), **xtag)
    if rec.get("trig"):           # dozer-gate-1011: one row per game of the main bot's trigger flags (tools/league/curriculum.py reads them)
        try:
            os.makedirs(os.path.join(a.run, "league"), exist_ok=True)
            with open(os.path.join(a.run, "league", f"trig_{a.host}.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps({"t": round(time.time(), 1), "g": a.g, "v": v0, **rec["trig"], **xtag}) + chr(10))
        except OSError:
            pass
    bh = rec.pop("behav", None)      # behav-1011: the league game's behaviour record, a sibling file (tools/league/adapt_report.py reads it)
    if bh:
        try:
            os.makedirs(os.path.join(a.run, "league"), exist_ok=True)
            with open(os.path.join(a.run, "league", f"behav_{a.host}.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps({"t": round(time.time(), 1), "g": a.g, "v": v0, **bh, **xtag}, separators=(",", ":")) + chr(10))
        except OSError:
            pass
    if AT:
        AT.mark("record_built")
        rec["act_timers"] = AT.report()
        print(AT.line(), flush=True)
    if a.act_lean and os.environ.get("WARROOM_ACT_LEAN_CHECK") == "1":
        from bot import actpy as AP2
        rec["act_lean_check"] = dict(AP2.MISMATCH)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(rec, default=str) + "\n")
    print(f"rl_actor {ep}: {rec.get('won')} at {rec.get('length_s')} s, {rec['segments']} segments, {rec['decisions']} decisions, "
          f"swaps {swap.loads}/{swap.calls}, broken {seg.broken}, error {err[-120:]!r}", flush=True)
    if not a.keep_work:
        shutil.rmtree(work, ignore_errors=True)
    return 0 if rec["segments"] > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
