"""Online training (plan v2 P4), on hosta: PPO from the imitation model against the game AI, anchored to it by KL.

bot/rl.py has its own copy of the action distribution, which lacks the memory core, the map and plan inputs and every mask
added since. Here there is one distribution, Policy._act itself: while the game runs it samples; to learn, the same code is
run again on the stored observation, each draw replaced by the stored choice and scored with the same masks. The first pass
of every game must reproduce the log-probabilities played with; a game that does not is dropped and counted.

Whole games are replayed in order, so the memory core sees what it saw in play: one process per game, CHUNK decisions per
update, memory carried and cut there (truncated backpropagation), as training on whole games does in bot/imitate.py.

    python -m bot.online train --model pass_18.pt --run <folder> --map <map> --map-name <name> --level easy --envs 16
    python -m bot.online watch --host user@compute-host.example.org --run <folder>        # the progress bar on this PC
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import pickle
import queue
import re
import shutil
import subprocess
import sys
import threading
import traceback
import time
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import control as CTL, jobs, obs_spec as S  # noqa: E402
from bot.eval_games import Adjudicated, Resign, one  # noqa: E402
from bot.hopeless import Hopeless  # noqa: E402
from bot.policy_flags import roll_flags  # noqa: E402
from bot.imitate import Net, OT, Policy, mlp, pick_plan, play_library  # noqa: E402
from bot.rl import building_lead, outcome, shape  # noqa: E402

E = S.ENTITY.index
MATCH = 1e-2    # log-probability played with v scored on replay; beyond this the replay is not the game that was played


class Desync(Exception):
    """A replay took another path through the policy than the game did: its log-probabilities would mean nothing."""


class Scored(Policy):
    """The Policy, keeping the log-probability of what it draws; given a trace, it draws the trace."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.attach(self.net)
        self.begin()

    def attach(self, net: Net) -> None:
        """Play through this net from now on (the learner's shared parameters)."""
        if getattr(net, "hist_split", False):
            raise NotImplementedError("bot/online.py: a hist_split net is not supported (its type logits read two passes)")
        self.net = net
        if not hasattr(net, "_decode0"):
            net._decode0 = net.unit_decode
        if hasattr(net, "_wr_hook"):
            net._wr_hook.remove()
        net._wr_hook = net.type_head.register_forward_pre_hook(self._core)
        net.unit_decode = self._decode

    def _placed(self, obs, tmpl: int, angle, o) -> bool:
        # the click's offset comes from the net, so newer weights could pass the test at another draw: its outcome is part of the trace
        ok = next(self.replay) if self.replay is not None and self.marked else super()._placed(obs, tmpl, angle, o)
        self.trace.append(ok)
        return ok

    def _click_angle_off(self, a_off: float) -> float:
        # the legal cells of a construct depend on the net's angle offset, so other weights would mask the cell that was played
        # (a log-probability near -1e4, a poisoned KL) or draw another number of times (31 Oct: killed a run): as played, always
        if self.replay is not None and self.off_marked:
            a_off = next(self.replay)
        self.trace.append(float(a_off))
        return a_off

    def _angle_point(self, x: float, y: float) -> tuple:
        # (4 Nov, angle_loc) the click a construct's rotation reads comes from the net's sub-cell offset: as played, always
        if self.replay is not None and self.off_marked:
            x, y = next(self.replay), next(self.replay)
        self.trace.append(float(x))
        self.trace.append(float(y))
        return x, y

    def _core(self, _mod, inp) -> None:
        self.c = inp[0]

    def begin(self, trace: list | None = None) -> None:
        self.replay = iter(trace) if trace is not None else None
        self.marked = trace is not None and any(type(t) is bool for t in trace)
        self.off_marked = trace is not None and any(type(t) is float for t in trace)
        self.trace, self.lp, self.c = [], torch.zeros(()), None

    def _sample(self, logits, temp=None) -> int:
        lg = torch.log_softmax(logits.float() / (temp or self.temp), -1)
        a = next(self.replay) if self.replay is not None else super()._sample(logits, temp)
        self.trace.append(a)
        self.lp = self.lp + lg[a]
        return a

    def _decode(self, ctx, ents, um, gen=None, temp: float = 1.0, greedy: bool = False, max_units: int = 32, forbid=None,
                order: str = "asc", end_bias: float = 0.0):
        # (5 Nov) order: the pointer's row rule the Policy plays with (units_decode); the draw and its score use the same rule,
        # so a trace drawn with "any" (rows in drawn order) is scored with "any" (imitate.UNIT_ORDERS). end_bias (round 2): the
        # Policy's END bias for the drawn type, in the draw and in its score alike
        kw = {**({"order": order} if order != "asc" else {}), **({"end_bias": end_bias} if end_bias else {})}
        L = ents.shape[1]
        if self.replay is not None:
            rows = next(self.replay)
            seq = torch.full((1, max_units), -1, dtype=torch.long, device=ents.device)
            seq[0, :len(rows)] = torch.as_tensor(rows, dtype=torch.long, device=ents.device)
        else:
            seq, _ = self.net._decode0(ctx, ents, um, gen=gen, temp=temp, greedy=greedy, max_units=max_units, forbid=forbid,
                                       **kw)
            rows = [int(x) for x in seq[0] if x >= 0]
        self.trace.append(rows)
        if um.any():
            k = len(rows)
            logits, mask = self.net.unit_teacher(ctx, ents, um, seq[:, :k], forbid=forbid, **kw)
            lg = torch.log_softmax(logits[0].float().masked_fill(~mask[0], -1e9) / temp, -1)
            chosen = rows + ([L] if k < max_units else [])     # the last step of a sequence chooses to end it
            self.lp = self.lp + lg[torch.arange(len(chosen)), torch.as_tensor(chosen)].sum()
        return seq, None

    def replay_one(self, obs, trace: list) -> None:
        self.begin(trace)
        books = getattr(self, "books_kept", False)      # (3 Nov, v6demo3: a "kept" model's tape died on _state0) Policy.act's books, as in play
        if books:
            self._books_refused(obs)
            state0 = self._state0 = self.state
            self._committed = False
        Policy._act.__wrapped__(self, obs)      # the same code as in play, without its no_grad
        if books and not self._committed:
            self.state = state0
        if next(self.replay, None) is not None:
            raise Desync(f"draws left over: {trace}")


# ---------------------------------------------------------------- games

def game_env(model: str) -> dict:
    """(3 Nov, run v6demo) the trainer environment this model was trained with (imitate.obs_env: WARROOM_BUTTON_STATE=1 for a cfg-btn model, the
    older view for pre-28-Oct models), for every game the RL path plays. A cfg-btn model needs the button exe (preflight.BTN_ENGINE, e1x): on any
    other exe it would fail at its first decision (imitate.live_button_codes), so it is refused here before the game starts."""
    from bot import imitate as I, preflight as PF
    env = I.obs_env(model)
    exe = os.environ.get("WARROOM_TRAINER_EXE", "")
    if env.get("WARROOM_BUTTON_STATE") and os.path.basename(exe).lower() not in {k.lower() for k in PF.BTN_ENGINES}:
        raise RuntimeError(f"{model} reads the engine's button state (cfg btn) but WARROOM_TRAINER_EXE is {exe!r}: it needs one of {sorted(PF.BTN_ENGINES)} "
                           f"(the roll sets WR_EXE for a cfg-btn model, bot/roll.py ensure_runners)")
    try:      # (3 Nov, v6demo2: every host game died at its first plan, C:\WarRoomBot\models\plans_net.npz is a PC path) a net-rule model needs its library
        cfg = torch.load(model, map_location="cpu", weights_only=False)["cfg"]
    except Exception:
        cfg = {}
    rule = cfg.get("plan_rule", "prefix")
    if (cfg.get("z_rep") or "fixed") != "fixed":
        I.play_library(cfg)      # (v7) raises unless WARROOM_PLANS_V7 is a file: a v7 model's plans come from plans_v7.npz
    elif rule == "net" and not os.path.isfile(I.PLANS_NET):
        raise RuntimeError(f"{model} has plan_rule net but WARROOM_PLANS_NET={I.PLANS_NET!r} is not a file (start_roll*.sh exports it; copy plans_net.npz there)")
    return env


def play(job: tuple) -> dict:
    """One game; the observation and draws of each decision go to a file for the learner."""
    a, model, g, path = job
    from bot import bridge as B
    # (31 Oct) a top player's winning game, one per seed: the model learned to play from plans (z), and with none it is on the 10% dropout path
    # (v7) a v7 model draws from plans_v7.npz (imitate.play_library); every other model from the library it always did
    plan = pick_plan(a.map_name, "USA", "USA", rng=np.random.default_rng(g), general="USA",
                     path=play_library(model)) if getattr(a, "plan", False) else None
    if getattr(a, "plan", False) and plan is None:
        raise RuntimeError("--plan but no plan for this map")
    # plan dropout (pass_18 was trained with 10% z_on=0): decided from the game seed g alone, here on the actor.  The learner never
    # re-decides: it builds its Policy with plan=None and, for a game that had a plan, restores state0 (snapshot of the actor's Policy,
    # z_bo/z_cum/z_on included); a plan-off game stores no state0 (plan None, no take-over) so the learner's plan=None Policy is the same.
    plan_off = bool(plan) and np.random.default_rng([g, 91]).random() < getattr(a, "plan_off_frac", 0.0)
    if plan_off:
        plan = None
    # (1 Nov) a take-over game (bot/takeover_rl.py): starts from a pro game at a moment F, as the pro's seat
    tk = None
    if getattr(a, "takeover_mix", 0) > 0 and np.random.default_rng([g, 62]).random() < a.takeover_mix:
        from bot import takeover_rl as TK
        tk = TK.sample(a, g)
        if tk is None:
            raise RuntimeError("--takeover-mix but no eligible game (bot.takeover_rl prepare)")
        sr = TK.seat_record(tk, *__import__("bot.imitate", fromlist=["vocab_sizes"]).vocab_sizes())
        if getattr(a, "plan", False):
            plan = None if plan_off else sr["plan"]          # the seat's own plan from that game (same dropout; state0 is the snapshot after restore either way)
        tk["burn"], tk["restored"] = 0, None
    # (system 3) a.seg_hook (bot/segment.Segmenter via bot/rl_actor.py): the game leaves in segments while it is played. Its Recorder
    # is built with exactly these Policy arguments; the play-rule flags are passed only when set, so the roll's call is unchanged
    pol_kw = dict(device="cpu", seed=g, temperature=a.temperature, map_name=a.map_name, **roll_flags(a.legal_menu), plan=plan,
                  **{k: getattr(a, k) for k in ("units_decode", "end_bias", "move_bias") if getattr(a, k, None) not in (None, "asc", "", 0, 0.0)})
    pol = Scored(model, **pol_kw)
    if getattr(a, "act_timers", None) is not None:
        a.act_timers.mark("policy_built")
    post = getattr(a, "policy_post", None)      # (actfast-1011) bot.rl_actor --int8: the actor plays an int8 copy of each net (bot/actfast.py)
    if post is not None:
        post(pol, "main")
    hook = getattr(a, "seg_hook", None)
    if hook is not None:
        hook.kw.update(pol_kw)
        if hasattr(hook, "install"):      # (system 3) the plan pseudo-rewards' tracker in the Policy, before its first decision
            hook.install(pol)
    if tk is not None:
        TK.v7_books(pol, sr, tk["F0"])      # (v7) the seat's start and made counts before the burn-in too (restore sets them again)
    rows, types = [], Counter()
    # scored where it is played: the value and the stored memory cost nothing here, and the learner does not wait for them
    pre = getattr(a, "model", None) is not None
    vals, chunks, cur = [], [], None
    if pre:
        value = mlp(pol.net.d, pol.net.d, 1)
        value.load_state_dict(torch.load(model, map_location="cpu", weights_only=False)["value"])
    from bot import actpy as AP
    lean_rows = AP.lean_rows(a, hook, pre)
    if getattr(a, "act_lean", False):
        AP.install_fast(os.environ.get("WARROOM_ACT_LEAN_CHECK") == "1")
    s = {"sell": 0, "last_sale": 0, "last_sell_f": None, "illegal": 0, "sent": 0, "resigned": 0, "would_cut": 0, "would_cut_reason": None, "would_cut_t": None, "cut_reason": None, "cut_t": None}
    # resign (31 Oct; AlphaGo Zero's resign with a never-resign share to measure false resigns, Silver et al. 2017):
    # from --resign-t on, no money earned in the last 60 s and less than --resign-money for --resign-hold s. Scored as the
    # time-out it would become: the same -1, so it steers nothing; the -1 lands at the stall, not 35 minutes of decisions after
    control = bool(getattr(a, "resign_every", 0)) and g % a.resign_every == 0
    dead = [None]
    # hopeless states (bot/hopeless.py, 31 Oct): exact rules (certain) and the fitted window rule; a cut is a scored loss with its
    # reason. The control games run the same checks and never cut, so a false cut stays measurable (would_cut_but_won_by).
    levels = a.level.split(",")   # Opus, DESIGN_NOTES #2: a Medium/Hard mix, by repeating a level in the list for its share (e.g. "medium,medium,hard" = 2:1)
    lvl = levels[g % len(levels)]
    from bot import league as LG
    league_opp = None
    if LG.is_league(lvl):      # (League, 6 Nov) seat 1 is a frozen pool member (bot/league.py), not the built-in AI
        league_opp = LG.pick(a.run, g, lvl, v=getattr(a, "it", None))
        ai_level, oil_capture, no_cheat = "hard", False, False      # the window hopeless rule is for Medium/Easy games only
    else:
        ai_level, oil_capture, no_cheat = parse_level(lvl)
    # (L1, 1 Nov) the window rule runs on Medium (and Easy) games only: --hopeless 1 in a mix has exact rules everywhere
    hopeless = Hopeless(window=getattr(a, "hopeless", 1) == 1 and tk is None and ai_level != "hard", W=getattr(a, "hopeless_window", 480), p=getattr(a, "hopeless_p", "0.005"))         if getattr(a, "hopeless", 1) else None
    # (system 3) --adjudicate: the gate's learned adjudication (bot/adjudicate.py, docs/ADJUDICATION.md) ends a decided LOSS (-1) and a
    # stalemate (a time-out, -1); a decided win is NOT adjudicated (the game plays on: see act()); an audit game (--adjudicate-audit share,
    # by game number) is played to the end and keeps the call it would have made (adj_would). Off unless asked: the roll's games are unchanged
    adjud = None
    if getattr(a, "adjudicate", False):
        from bot import adjudicate as ADJ
        # a league game does not adjudicate (the adjudicator was fitted on bot v built-in AI games) but still reads both sides' samples for the critic
        adjud = ADJ.from_args(a, g, lvl) if league_opp is None else None
        if adjud is None and league_opp is not None and int(getattr(a, "adjudicate_league", 0) or 0):
            # (12 Nov, adj-league-1212; the design notes) --adjudicate-league 1: a league game gets its own fitted adjudicator (bot/adjudicate_model_league.json,
            # adjudicate_settings_league.json); 2: the same, audit-only (every league game is played to the end, adj_would logs the call). Default 0: as before
            adjud = ADJ.from_args_league(a, g, lvl, int(a.adjudicate_league))
        s.update(adj_audit=bool(adjud.audit) if adjud else False, adj_next=0.0, adjudicated=None, adj_t=None, adj_p=None, adj_would=None, adj_win_t=None, adj_win_p=None)

    def act(obs):
        nonlocal cur
        if tk is not None and tk["restored"] is None:
            # burn-in: the policy sees the game but sends nothing until F and BURN_N decisions (bot/takeover_rl.py)
            if obs.header["frame"] < tk["F"] or tk["burn"] < TK.BURN_N:
                pol.begin()
                o = pol.act(obs)[0]
                tk["burn"] += 1
                return [B.Order(delay_frames=int(min(60, max(10, o.delay_frames))))]
            tk["restored"] = TK.restore(pol, sr, tk["F0"])
            tk["first_f"] = obs.header["frame"]
        raw = None if lean_rows else zlib.compress(pickle.dumps(obs, protocol=pickle.HIGHEST_PROTOCOL), 1)     # actpy-1011: --act-lean skips it in segment mode
        if pre and cur is None:
            cur = [len(rows), None, len(vals), 0, snapshot(pol)]
        first = snapshot(pol) if (plan or tk is not None or hook is not None) and not rows else None     # what a replay from the start must begin with: the game's plan
        pol.begin()
        f = obs.header["frame"]
        t = f / 60.0
        why = hopeless.look(obs, t) if hopeless is not None else None
        if why is None and getattr(a, "resign_hold", 0):      # the old rule C: off unless --resign-hold is given (it cut two games that won)
            stall = t >= a.resign_t and obs.scalars[S.SCALAR.index("income")] <= 0 and obs.scalars[S.SCALAR.index("money")] < a.resign_money
            dead[0] = (t if dead[0] is None else dead[0]) if stall else None
            if dead[0] is not None and t - dead[0] >= a.resign_hold:
                why = "rule_c"
        if why is not None:
            if not s["would_cut"]:
                s["would_cut"], s["would_cut_reason"], s["would_cut_t"] = 1, why, t
            if not control and rows:
                s["resigned"], s["cut_reason"], s["cut_t"] = 1, why, t
                raise Resign(t, why)
        if (adjud is not None or (league_opp is not None and "adj_next" in s)) and t >= s["adj_next"]:
            s["adj_next"] = t + ADJ.STEP_S
            trace = ADJ.read_samples(drill["session"] + ".samples.jsonl")
            if hook is not None and hasattr(hook, "samples"):
                hook.samples(trace)          # (5 Nov, system 3) both sides' ground truth for the learner's critic only (bot/segment.py)
            hit = adjud.check(trace) if adjud is not None else None
            if hit is not None and hit["won"] is True and not getattr(a, "adjudicate_wins", False):
                # (4 Nov, the operator's RL rule) a decided WIN is never adjudicated in RL: rewarding "dominating but not finishing"
                # would teach the bot's main weakness (not closing games out), and an audit game showed a false win call on a game that
                # timed out. The game plays on; the first such call is kept for the predictor's record
                if s.get("adj_win_t") is None:
                    s["adj_win_t"], s["adj_win_p"] = hit["t"], hit["p"]
                hit = None
            if hit is not None and rows:
                s["adjudicated"], s["adj_t"], s["adj_p"] = hit["kind"], hit["t"], hit["p"]
                raise Adjudicated(hit["t"], hit["kind"], hit["won"], hit["p"])
        st_before = pol.state      # (system 3) the memory state this decision starts from, unless the Policy rolls it back (books_kept)
        orders = pol.act(obs)
        rows.append({"obs": raw, "trace": pol.trace, "lp": float(pol.lp), "core": pol.c is not None, "f": f, "reward": 0.0})
        if first:
            rows[-1]["state0"] = first
        if hook is not None:
            hook.row(obs, rows[-1], pol, st_before)
        if pre and pol.c is not None:
            with torch.no_grad():
                vals.append(float(value(pol.c.float()).squeeze()))
            cur[3] += 1
            if cur[3] == a.chunk:
                cur[1] = len(rows)
                chunks.append(tuple(cur))
                cur = None
        s["illegal"], s["sent"] = obs.header["illegal"], obs.header["sent"]
        trig.update(obs, orders)
        if behav is not None:
            behav.update(obs, orders)
        o = orders[0]
        if o.type != "noop":
            types[o.type] += 1
        if o.type == "sell":
            s["sell"] += 1
            s["last_sell_f"] = f
        return orders

    from bot.triggers import TrigTracker      # dozer-gate-1011: what the main bot does that a family could exploit
    trig = TrigTracker([n[0] for n in B.templates()], S.ENTITY)
    behav = None      # behav-1011: league games keep a compact behaviour record (bot/behav.py)
    if league_opp is not None:
        from bot.behav import BehavTracker
        fam = str(league_opp.get('path', ''))
        fam = fam[len(LG.SCRIPTED):] if LG.is_scripted(league_opp) else 'policy'
        behav = BehavTracker([n[0] for n in B.templates()], S.ENTITY, S.SCALAR,
                             {'member': league_opp['name'], 'family': fam, 'level': league_opp.get('level'), 'strategy': league_opp.get('strategy'),
                              'slow': league_opp.get('slow'), 'spawn': 1 - g % 2})
    tag = f"ol{a.it}_{g}"
    work = os.path.dirname(path)
    bot_name = "WarRoom Bot"
    drill = None
    if tk is not None:
        drill = TK.make_drill(a, tk, os.path.join(work, f"{tag}.session.json"), unique=f"{os.getpid()}_{a.it}_{g}")
        bot_name = tk["name"]
    drill = drill or {"title": "online", "map": a.map, "faction": "FactionAmerica", "observer": True, "end_on_win": True, "cash": a.cash,
             "max_s": a.minutes * 60, "seed": 7000 + g, "you_slot": 0, "holograms": False, "steps": [],
             "session": os.path.join(work, f"{tag}.session.json"),
             "bots": [{"slot": 1, "faction": "FactionAmerica", "start": g % 2, "color": 2}],
             "ais": [{"slot": 2, "level": ai_level, "faction": "FactionAmerica", "start": 1 - g % 2, "color": 1,
                      "oil_capture": oil_capture, "no_cheat": no_cheat, **({"cheat_pct": cheat_pct(lvl)} if cheat_pct(lvl) < 100 else {}), **({"aggro": aggro_config(lvl)} if aggro_config(lvl) else {})}]}      # never fair_economy; the level string keeps its flags in the result
    act2 = None
    if league_opp is not None:
        # seat 1: the frozen member, a plain Policy from its own observation (same masks, same engine legality); no hook, no rows.
        # (8 Nov, opus-league) a scripted member (bot/league.py scripted_seat) plays seat 2's spawn, 1 - g % 2, its take-over off
        if LG.is_scripted(league_opp):
            opp_act = LG.scripted_seat(league_opp, 1 - g % 2, seed=g)      # botfix-1011: the game's seed varies the script's timings
        else:
            opp_pol = Policy(league_opp["path"], **{**pol_kw, "seed": g + 5_000_003, "plan": None})
            if post is not None:
                post(opp_pol, "opp")
            opp_act = opp_pol.act
        opp_n = s["league_opp"] = {"decisions": 0, "sent": 0, "illegal": 0, "types": Counter()}

        def act2(obs):
            o2 = opp_act(obs)
            opp_n["decisions"] += 1
            opp_n["sent"], opp_n["illegal"] = obs.header["sent"], obs.header["illegal"]
            if o2 and o2[0].type != "noop":
                opp_n["types"][o2[0].type] += 1
            return o2
        drill = {k: v for k, v in drill.items() if k != "ais"}
        drill["bots"] = [drill["bots"][0], {"slot": 2, "faction": "FactionAmerica", "start": 1 - g % 2, "color": 1}]
    act_t = getattr(a, "act_timers", None)       # actpy-1011: per-phase timers (--act-timers), wrapped from outside
    if act_t is not None:
        from bot import imitate as IM
        act_t.game(pol, hook, B, IM)
        act = act_t.act_wrapper(act)
        if act2 is not None:
            act2 = act_t.wrap(act2, "opp_act")     # the league opponent (a Policy or a scripted seat) runs in this process too
        act_t.mark("play_ready")
    try:
        r = one(drill, work, tag, act, bot_name=bot_name, extra_env=game_env(model), policy2=act2)
    finally:
        if tk is not None:
            TK.cleanup(drill)
        if act_t is not None:
            act_t.mark("game_over")
            act_t.restore()
    if adjud is not None:
        s["adj_would"] = adjud.would
    rew, info = outcome(drill["session"], bot_name)
    ai0 = (drill.get("ais") or [{}])[0]
    # it sold its last building: the game's defeat rule counts only some buildings (FireBases, Patriots don't), and a sold
    # building is gone 6.0 s after the order (BuildAssistant.cpp:168), so a loss within 7 s of its last sell order is that
    if r["won"] is False and not s["resigned"] and s["last_sell_f"] is not None and (r["length_s"] or 0) * 60 - s["last_sell_f"] <= 7 * 60:
        s["last_sale"] = 1
    if rew == 0.0 and r["won"] is not None:              # the session lacked the sides' samples; the trainer's own result stands
        rew = 1.0 if r["won"] else -1.0
    ended_s = r["length_s"]
    if tk is not None and r["won"] is None and ended_s is not None and ended_s < drill["max_s"] - 5:
        # a take-over game the engine ended before our limit with no side defeated (seen 1 Nov: at the real game's own end, when the
        # ghost is the real winner): not the bot's doing, so not punished as a time-out. Handled like a stopped game (the learner
        # bootstraps from the value there: won None, length None = "cut")
        r["length_s"], rew = None, 0.0
    elif r["won"] is None and r["length_s"] is not None:  # the time limit, no winner: punished (31 Oct), as a loss by default
        rew = a.timeout_reward
    if tk is not None:      # a take-over game's own record, for the log row (bot/takeover_rl.py)
        s["takeover"] = {"gid": tk["gid"], "slot": tk["slot"], "name": tk["name"], "F_s": tk["F"] / 60, "F0_s": tk["F0"] / 60, "seed": g,
                         "seat_won": tk["won"], "ended_s": ended_s, "burn": tk["burn"], "first_f": tk.get("first_f"), "restored": tk["restored"],
                         "dur_s": tk["dur"]}
    s["no_samples"] = int(not info["bot"] and not s["resigned"])   # a resigned game is killed before the trainer writes its samples
    played = len(rows) > 0
    if played:
        if info["bot"]:
            shape(rows, info, a.shaping, a.gamma, a.decision_s if a.time_discount else None)
        rows[-1]["reward"] += rew
        if hook is not None:      # (system 3) the last segment: terminal (won, lost, time-out) or cut (the engine died: bootstrapped)
            hook.end(rew, r["won"] is None and r["length_s"] is None,
                     {"won": r["won"], "length_s": r["length_s"], "reward": rew, "decisions": len(rows), "resigned": s["resigned"],
                      "cut_reason": s["cut_reason"], "level": lvl})
        if hook is None or getattr(hook, "keep_rows", False):
            with open(path, "wb") as f:
                pickle.dump([dict(x) for x in rows], f, protocol=pickle.HIGHEST_PROTOCOL)
        if pre:
            if cur is not None and cur[3]:
                cur[1] = len(rows)
                chunks.append(tuple(cur))
            try:
                s["ref_s"] = prescore(a, model, path, rows, vals, chunks)
            except (Desync, IndexError, StopIteration) as e:      # one game lost and counted, not the run
                print(f"game {g}: replay out of step, not learned from: {e!r}"[:300], flush=True)
                s["desync"] = 1
                played = False
    return {"game": g, "path": path if played else None, "reward": rew, "won": r["won"], "length_s": r["length_s"], "decisions": len(rows),
            "war_factory": any("WarFactory" in b for b in r["built"]), "buildings_destroyed": r["buildings_destroyed"] or 0,
            "buildings_lost": r["buildings_lost"] or 0, "units_lost": r["units_lost"] or 0, "units_destroyed": r["units_destroyed"] or 0,
            "trig": trig.finish(),
            "behav": None if behav is None else behav.finish(trig, r["won"], r["length_s"]),
            "types": dict(types), "lead_end": building_lead(info, 1e9) if info["bot"] else 0,
            "plan_gid": plan["gid"] if plan else None, "plan_name": plan["name"] if plan else None,
            "league": None if league_opp is None else {"jit": dict(getattr(opp_act, "jit_vals", None) or {}) or None, "member": league_opp["name"], "role": league_opp["role"], "p": league_opp["p"], "w": league_opp["w"],
                                                         **{k: (dict(v) if k == "types" else v) for k, v in s["league_opp"].items()}},
            "level": lvl if tk is None else "takeover", "ai": {"no_cheat": bool(ai0.get("no_cheat")), "oil": bool(ai0.get("oil_capture"))},
            "max_s": drill.get("max_s", a.minutes * 60),
            "samples": {"bot": (info["bot"] or {}).get("samples", []), "foe": (info["foe"] or {}).get("samples", [])}, **s}


def fold_rewards(rewards, kept) -> np.ndarray:
    """(R0) The rewards of the decisions that ran the net. A skipped row (no entities: no core, imitate.py:2331) carries its reward to
    the previous kept decision, or to the next one when none is kept yet, so the terminal +-1 that play() adds to rows[-1] is never lost.
    Asserts the sums match (UPGO and the critic gate both read the terminal reward)."""
    out, pend = [], 0.0
    for r, k in zip(rewards, kept):
        if k:
            out.append(float(r) + pend)
            pend = 0.0
        elif out:
            out[-1] += float(r)
        else:
            pend += float(r)
    if out:
        assert abs(sum(out) - sum(float(r) for r in rewards)) < 1e-6 * max(1.0, len(rewards)), "fold_rewards: the reward sum changed"
    return np.array(out)


def prescore(a, weights: str, path: str, rows: list, vals: list, chunks: list) -> float:
    """What the learner needs of a game that the game itself did not give: the imitation model's log-probabilities (the KL
    anchor), and a check that the learner's replay gives what was played: the first, middle and last chunks, each from its
    stored memory, with the very weights the game was played with, so the check holds however stale the game is by then."""
    t0 = time.time()
    args = dict(device="cpu", temperature=a.temperature, map_name=a.map_name, **roll_flags(a.legal_menu))
    ref = Scored(a.model, **args)
    if rows and "state0" in rows[0]:
        restore(ref, rows[0]["state0"])
    lref, worst = [], 0.0
    with torch.no_grad():
        for x in rows:
            ref.replay_one(pickle.loads(zlib.decompress(x["obs"])), x["trace"])
            if x["core"]:
                lref.append(float(ref.lp))
        again = Scored(weights, **args)
        for i0, i1, _, _, snap in {id(c): c for c in (chunks[0], chunks[len(chunks) // 2], chunks[-1])}.values() if chunks else ():
            restore(again, snap)
            for x in rows[i0:i1]:
                again.replay_one(pickle.loads(zlib.decompress(x["obs"])), x["trace"])
                if again.c is not None:
                    worst = max(worst, abs(float(again.lp) - x["lp"]))
    core = [x for x in rows if x["core"]]
    with open(path + ".score", "wb") as f:
        pickle.dump({"lref": np.array(lref), "v": np.array(vals), "reward": fold_rewards([x["reward"] for x in rows], [bool(x["core"]) for x in rows]),
                     "played": np.array([x["lp"] for x in core]), "chunks": chunks, "check": worst,
                     "f": np.array([x["f"] for x in core], np.int64)}, f, protocol=pickle.HIGHEST_PROTOCOL)
    return time.time() - t0


# ---------------------------------------------------------------- the learner: one process per game

def worker(w: int, a: dict, cfg: dict, shared: list, vshared: list, gbuf, inbox, outbox) -> None:
    """One learner process; it replays the games it is given, each in order with its own memory."""
    torch.set_num_threads(1)
    # Policy runs under bfloat16 autocast when its device is exactly "cuda" (imitate.py), which moves the log-probabilities
    # ~0.03 off those played on hosta's CPU (measured 30 Oct); "cuda:0" is the same GPU in float32 (worst 7e-5)
    dev = "cuda:0" if a["device"] == "cuda" else a["device"]
    # cuDNN convolutions default to TF32 on this card: worst 0.03 off the played log-probabilities, 7e-5 without (31 Oct)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    net = Net(**cfg).to(dev).eval()
    value = mlp(net.d, net.d, 1).to(dev)
    for m in net.modules():         # one layer, no dropout: train mode changes nothing but lets cuDNN run the backward
        if isinstance(m, nn.LSTM):
            m.train()
    params = list(net.parameters()) + list(value.parameters())
    src = shared + vshared
    if dev == "cpu":
        for p, s in zip(params, src):
            p.data = s              # the learner's shared memory itself
    pol_args = dict(device=dev, temperature=a["temperature"], map_name=a["map_name"], **roll_flags(a["legal_menu"]))
    pol, cache = None, {}
    while True:
        cmd, arg = inbox.get()
        if cmd == "stop":
            return
        if dev != "cpu":            # a GPU copy of the shared parameters, as the optimizer left them
            with torch.no_grad():
                for p, s in zip(params, src):
                    p.copy_(s)
        if cmd == "score":
            # what the current parameters say of every decision, what the imitation model says, and the value estimate
            out = {}
            for k, path in arg.items():
                with open(path, "rb") as f:
                    game = pickle.load(f)
                pol = Scored(a["model"], **pol_args)
                pol.attach(net)
                ref = Scored(a["model"], **pol_args)
                if game and "state0" in game[0]:
                    restore(pol, game[0]["state0"])
                    restore(ref, game[0]["state0"])
                lp, lref, v, f_, have, fr = [], [], [], [], [], []
                # the policy's memory where each chunk starts, so the chunks can be learned from apart (R2D2's stored
                # state, Kapturowski 2019): (first row, end row, first scored decision, decisions, the state)
                chunks, cur = [], None
                with torch.no_grad():
                    for i, x in enumerate(game):
                        if cur is None:
                            cur = [i, None, len(lp), 0, snapshot(pol)]
                        obs = pickle.loads(zlib.decompress(x["obs"]))
                        pol.replay_one(obs, x["trace"])
                        ref.replay_one(obs, x["trace"])
                        if pol.c is None:
                            continue
                        lp.append(float(pol.lp)); lref.append(float(ref.lp)); f_.append(x["reward"]); have.append(x["lp"]); fr.append(x["f"])
                        v.append(float(value(pol.c.float()).squeeze()))
                        cur[3] += 1
                        if cur[3] == a["chunk"]:
                            cur[1] = i + 1
                            chunks.append(tuple(cur)); cur = None
                if cur is not None and cur[3]:
                    cur[1] = len(game)
                    chunks.append(tuple(cur))
                out[k] = {"lp": np.array(lp), "lref": np.array(lref), "v": np.array(v), "reward": np.array(f_), "played": np.array(have),
                          "chunks": chunks, "f": np.array(fr, np.int64)}
            outbox.put((w, out))
        elif cmd == "chunk":
            # [(path, first row, end row, the stored state, old log-probabilities, advantages, returns)]: each chunk from
            # its stored memory; the gradients add up over them, the learner divides by the total count
            for p in params:
                p.grad = None
            if pol is None:
                pol = Scored(a["model"], **pol_args)
                pol.attach(net)
            out, st, total = [], Counter(), 0
            for path, i0, i1, snap, *tg in arg:
                if path not in cache:
                    if len(cache) >= 4:
                        cache.pop(next(iter(cache)))
                    with open(path, "rb") as f:
                        cache[path] = pickle.load(f)
                game = cache[path]
                restore(pol, snap)
                old_, adv_, ret_ = (torch.as_tensor(t, dtype=torch.float32, device=dev) for t in tg)
                loss, count = torch.zeros((), device=dev), 0
                try:
                    for x in game[i0:i1]:
                        pol.replay_one(pickle.loads(zlib.decompress(x["obs"])), x["trace"])
                        if pol.c is None:
                            continue
                        old, A, R = old_[count], adv_[count], ret_[count]
                        count += 1
                        diff = pol.lp.float() - old
                        ratio = torch.exp(diff)
                        pg = -torch.min(ratio * A, ratio.clamp(1 - a["clip"], 1 + a["clip"]) * A)
                        vl = 2 * nn.functional.smooth_l1_loss(value(pol.c.detach().float()).squeeze(), R, reduction="none")      # Huber, MSE near zero: 31 Oct, one update on outlier returns took plan_a's value head to -1;      # the value head does not reach into what imitation taught
                        loss = loss + pg + 0.5 * vl
                        st["pg"] += float(pg); st["v"] += float(vl); st["kl_old"] += -float(diff); st["clip"] += float(abs(float(ratio) - 1) > a["clip"])
                except (StopIteration, IndexError):      # the draws no longer fit this decision: counted, never fatal
                    st["diverged"] += 1
                    continue
                assert count == len(old_), (path, i0, count, len(old_))      # the chunk is the one scored
                if count:
                    loss.backward()
                total += count
            if total:
                gbuf.copy_(torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in params]).cpu())
            outbox.put((w, {"count": total, "stats": dict(st)}))


# what of the Policy is the game so far (its memory, plan, counters); the rest is the net, the rules and this decision
NOT_STATE = {"net", "gen", "replay", "marked", "trace", "lp", "c", "last", "upg_rules", "btn", "power_needs", "place"}


def snapshot(pol) -> bytes:
    return pickle.dumps({k: v for k, v in pol.__dict__.items() if k not in NOT_STATE}, protocol=pickle.HIGHEST_PROTOCOL)


def restore(pol, snap: bytes) -> None:
    pol.__dict__.update(pickle.loads(snap))


def step_seconds(f) -> np.ndarray:
    """Game seconds from each decision to the next (60 frames = 1 s); the last decision gets the gap before it."""
    d = np.diff(np.asarray(f, np.float64)) / 60.0
    return np.append(d, d[-1] if len(d) else 0.0)


def gae(rew: np.ndarray, val: np.ndarray, gamma: float, lam: float, cut: bool = False, dt=None, ref_s: float = 1.0) -> np.ndarray:
    """cut: the game was stopped (our time limit, or the engine died), not ended.  Its last state is not terminal: the return
    goes on from the value there, so a stopped game is worth what its position is worth, not 0 (Pardo et al. 2018, Time
    Limits in Reinforcement Learning: treating the limit as terminal teaches the policy to run the clock)."""
    adv, g = np.zeros(len(rew), np.float32), 0.0
    if dt is not None:
        # --time-discount: the decisions are not equally far apart (a rally_point spam looks again after 0.2 s, a build wait
        # after 10 s), so a step of dt game seconds discounts by gamma^(dt/ref_s) and lam^(dt/ref_s): gamma and lam are per
        # ref_s seconds, and the horizon is fixed in game time (semi-Markov GAE; dt = ref_s gives the old formula exactly)
        gm, lm = np.power(gamma, np.asarray(dt, np.float64) / ref_s), np.power(lam, np.asarray(dt, np.float64) / ref_s)
    for i in range(len(rew) - 1, -1, -1):
        nv = val[i + 1] if i + 1 < len(rew) else val[i] if cut and len(rew) else 0.0
        if dt is not None:
            g = rew[i] + gm[i] * nv - val[i] + gm[i] * lm[i] * g
            adv[i] = g
            continue
        g = rew[i] + gamma * nv - val[i] + gamma * lam * g
        adv[i] = g
    return adv


def upgo(rew, val, gamma, cut=False, dt=None, ref_s=1.0):
    n = len(rew); G = np.zeros(n, np.float32)
    if n == 0:
        return G
    g = np.full(n, gamma) if dt is None else np.power(gamma, np.asarray(dt, np.float64) / ref_s)
    vn = np.append(val[1:], val[-1] if cut else 0.0)     # V after each decision, bootstrapped as gae() does (:449)
    q = rew + g * vn                                      # each decision's one-step return
    G[-1] = q[-1]
    for i in range(n - 2, -1, -1):
        G[i] = rew[i] + g[i] * (G[i + 1] if q[i + 1] >= val[i + 1] else val[i + 1])
    return G


def parse_level(level: str) -> tuple:
    """--level entry -> (the AI's level name, oil_capture, no_cheat), as bot/refusal_count.py reads it: "+oil" turns the engine's oil-capture
    assist on, "+nocheat" / "_nocheat" / "nocheat" switch the AI's money cheats off, and what is left is the level the game is told
    ("medium+oil" -> medium; "hard_nocheat+oil" -> hard). Never fair_economy."""
    aggro = "aggro" in level          # (5 Nov) hard_aggro = hard + money cheats off + oil assist + the pro push schedule (aggro_config())
    oil = "+oil" in level or aggro
    nocheat = "+nocheat" in level or "nocheat" in level or (aggro and "_cheat" not in level)      # (6 Nov) "hard_aggro_cheat25": the push schedule WITH the money handouts at 25% (cheat_pct); plain hard_aggro stays no-cheat
    base = re.sub(r"_cheat\d+", "", level).replace("+oil", "").replace("+nocheat", "").replace("_nocheat", "").replace("_aggro", "")
    return base, oil, nocheat


def cheat_pct(level: str) -> int:
    """(6 Nov) the graded cheat rungs: "hard_cheat25+oil" = the stock Hard whose scripted money handouts land at 25% (engine aggro7,
    ais[].cheat_pct, WarRoomGhost.cpp scaleMoneyCheat); every other level = 100 (stock Hard) or irrelevant (nocheat = 0 lands)."""
    m = re.search(r"_cheat(\d+)", level)
    return int(m.group(1)) if m else 100


def aggro_config(level: str):
    """The push-schedule object for the drill's ais[].aggro when the level string is hard_aggro, else None (bot/aggro_config.json, built
    from the pro statistics by tools/make_aggro_config.py)."""
    if "aggro" not in level:
        return None
    cfg = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "aggro_config.json"), encoding="utf-8"))
    return {k: cfg[k] for k in ("push_t_s", "min_units", "min_value", "gap_s", "rebuild_s", "duration_s", "hurt_frac", "bank_caps", "spend_templates")}


def time_args(s: dict, a) -> tuple:
    """(dt, ref_s) for gae(): the game seconds between the decisions of a game, or (None, 1.0) = the old per-decision discount."""
    if not getattr(a, "time_discount", 0):
        return None, 1.0
    if "f" not in s:
        raise SystemExit("--time-discount 1 needs the decisions' frames ('f') in the scored game; this game was scored without them")
    return step_seconds(s["f"]), a.decision_s


class Learner:
    def __init__(self, a, ck: dict):
        self.a = a
        self.net = Net(**ck["cfg"]).eval()
        self.net.load_state_dict(ck["state"])
        self.value = mlp(self.net.d, self.net.d, 1)
        if "value" in ck:
            self.value.load_state_dict(ck["value"])
        self.pp, self.vp = list(self.net.parameters()), list(self.value.parameters())
        for p in self.pp + self.vp:
            p.share_memory_()
        self.size = sum(p.numel() for p in self.pp + self.vp)
        # the value head starts from nothing, the policy from what it knows: each at its own rate
        self.opt = torch.optim.AdamW([{"params": self.pp, "lr": a.lr}, {"params": self.vp, "lr": a.value_lr}], weight_decay=0.0)
        if "opt" in ck:
            self.opt.load_state_dict(ck["opt"])
            for g, lr in zip(self.opt.param_groups, (a.lr, a.value_lr)):
                g["lr"] = lr            # a resumed run takes the rates it was asked for, not the saved ones
        ctx = mp.get_context("spawn")
        self.outbox = ctx.Queue()
        self.inbox, self.buf, self.procs = [], [], []
        shared = dict(model=a.model, temperature=a.temperature, map_name=a.map_name, chunk=a.chunk, clip=a.clip, device=a.device,
                      legal_menu=a.legal_menu)
        self.W = a.learners or a.envs
        for w in range(self.W):
            q, b = ctx.Queue(), torch.zeros(self.size).share_memory_()
            proc = ctx.Process(target=worker, args=(w, shared, ck["cfg"], [p.data for p in self.pp], [p.data for p in self.vp], b, q, self.outbox), daemon=True)
            proc.start()
            self.inbox.append(q); self.buf.append(b); self.procs.append(proc)

    def _all(self, cmd: str, per_game: dict) -> dict:
        """Send each process its games' part of a command; the answers, by game."""
        split = {}
        for k, x in per_game.items():
            split.setdefault(k % self.W, {})[k] = x
        for w, part in split.items():
            self.inbox[w].put((cmd, part))
        out = {}
        for _ in split:
            w, r = self.outbox.get(timeout=3600)
            out[w] = r
        return out

    def score(self, paths: list, metas=None) -> dict:
        return {k: s for r in self._all("score", dict(enumerate(paths))).values() for k, s in r.items()}

    def update(self, scored: dict, it: int, a, paths: dict) -> dict:
        adv, ret = {}, {}
        for k, s in scored.items():
            # the KL to the imitation model is paid at every decision, in the reward (bot/rl.py; the anchor is always the start)
            r = s["reward"] - kl_adv_cost(s, a)
            adv[k] = gae(r, s["v"], a.gamma, a.lam, s.get("cut", False), *time_args(s, a))
            ret[k] = adv[k] + s["v"]
        flat = np.concatenate(list(adv.values()))
        mean = flat.mean()
        std = flat.std() + 1e-8      # K1 (Opus, 1 Nov): one scale for both terms, every iteration; the KL price does not depend on it
        items = []
        for k, s in scored.items():
            for i0, i1, n0, cnt, snap in s["chunks"]:
                sl = slice(n0, n0 + cnt)
                items.append((paths[k], i0, i1, snap, s["played"][sl], (adv[k][sl] - mean) / std, ret[k][sl]))
        rng = np.random.default_rng(a.seed + it)
        total, steps, M = Counter(), 0, a.minibatch or len(scored)
        per_ep = -(-len(items) // M)
        for ep in range(a.epochs):
            order = rng.permutation(len(items))
            for b in range(per_ep):
                batch = [items[j] for j in order[b * M:(b + 1) * M]]
                split = {}
                for j, x in enumerate(batch):
                    split.setdefault(j % self.W, []).append(x)
                for w, part in split.items():
                    self.inbox[w].put(("chunk", part))
                used, n = [], 0
                for _ in split:
                    w, r = self.reply()
                    if r["count"]:
                        used.append(w)
                    n += r["count"]
                    total.update(r["stats"])
                if n:
                    g = sum(self.buf[w] for w in used) / n
                    at = 0
                    for p in self.pp + self.vp:
                        p.grad = g[at:at + p.numel()].reshape(p.shape).clone()
                        at += p.numel()
                    nn.utils.clip_grad_norm_(self.pp, a.max_grad)
                    nn.utils.clip_grad_norm_(self.vp, a.max_grad)
                    self.opt.step()
                    steps += 1
                total["n"] += n
                progress(a, it, f"learning, pass {ep + 1} of {a.epochs}", (ep + (b + 1) / per_ep) / a.epochs)
        n = max(1, total.pop("n"))
        return {"steps": steps, "chunks": len(items), **{k: round(v / n, 5) for k, v in total.items()}}

    def reply(self):
        """A learner's answer; a dead learner stops the run at once instead of hanging it for an hour (31 Oct)."""
        while True:
            try:
                return self.outbox.get(timeout=30)
            except queue.Empty:
                if not all(p.is_alive() for p in self.procs):
                    raise RuntimeError("a learner died")

    def checkpoint(self, cfg: dict, it: int) -> dict:
        return {"cfg": cfg, "state": self.net.state_dict(), "value": self.value.state_dict(), "opt": self.opt.state_dict(), "iter": it}

    def close(self) -> None:
        for q in self.inbox:
            q.put(("stop", None))


def kl_cost(s: dict, a) -> np.ndarray:
    """The KL paid per decision. One decision never costs more than a lost game (reward -1): 31 Oct, a state where the net's
    activations explode cost 40 (plan_b it22, one decision in 44 games), and dividing by that scale shrank every other game's advantage 3.6 times."""
    return np.minimum(a.kl * (s["played"] - s["lref"]), 1.0)


def kl_adv_cost(s: dict, a) -> np.ndarray:
    """The KL cost that goes into the reward (and so the advantage and the value targets). --kl-in-loss 1: none, it is a loss term
    instead (kl_loss_term); default 0 = the cost per decision, as before."""
    if getattr(a, "kl_in_loss", 0):
        return np.zeros(len(s["played"]), np.float32)
    return kl_cost(s, a)


def return_stats(scored: dict, a) -> dict:
    """Per-iteration diagnostics of the critic and of what the advantage is made of (pooled over the decisions of the games learned from):
    critic_ev = 1 - Var(return - V) / Var(return), return = the lambda-return that is the value target;
    kl_var_share = Cov(adv_kl, adv) / Var(adv): the share of the advantage variance that comes from the KL cost paid in the reward
      (adv_kl = adv - the advantage of the result alone; 0 with --kl-in-loss 1, where no cost is in the reward; the shares of the
      cost and the rest add to 1);
    v_start = the mean value at the first decision of a game; ret_start = the mean return there; ret_std."""
    if not scored:
        return {}
    adv, adv0, vs = [], [], []
    for s in scored.values():
        dt, ref = time_args(s, a)
        cut = s.get("cut", False)
        adv.append(gae(s["reward"] - kl_adv_cost(s, a), s["v"], a.gamma, a.lam, cut, dt, ref))
        adv0.append(gae(s["reward"], s["v"], a.gamma, a.lam, cut, dt, ref))
        vs.append(s["v"])
    A, A0, V = np.concatenate(adv).astype(np.float64), np.concatenate(adv0).astype(np.float64), np.concatenate(vs).astype(np.float64)
    R = A + V
    var = lambda x: float(np.var(x))
    ev = 1.0 - var(A) / var(R) if var(R) > 0 else None
    share = float(np.mean((A - A0) * (A - A.mean()))) / var(A) if var(A) > 0 else 0.0
    return {"critic_ev": None if ev is None else round(ev, 4), "kl_var_share": round(share, 4),
            "v_start": round(float(np.mean([v[0] for v in vs if len(v)])), 4), "ret_start": round(float(np.mean([(x + y)[0] for x, y in zip(adv, vs) if len(y)])), 4),
            "ret_std": round(float(R.std()), 4)}


PHASES = ((0, 300), (300, 600), (600, 1200), (1200, float("inf")))      # game seconds, tau = f / 60


def win_by_level(results: list) -> dict:
    """Per full level string ("medium+oil", "hard_nocheat+oil"), this iteration: [won, lost, no result, games]."""
    out: dict = {}
    for r in results:
        o = out.setdefault(str(r.get("level")), [0, 0, 0, 0])
        o[0 if r["won"] is True else 1 if r["won"] is False else 2] += 1
        o[3] += 1
    return out


def kl_by_level(good: dict, metas: list) -> dict:
    """K4: per level, the mean of played - lref over that level's learned games."""
    by: dict = {}
    for k, s in good.items():
        by.setdefault(metas[k].get("level") if k < len(metas) else None, []).append(s["played"] - s["lref"])
    return {str(l): float(np.mean(np.concatenate(x))) for l, x in by.items() if x and sum(len(y) for y in x)}


def at_300(s: dict, m: dict, cut: bool) -> tuple:
    """D1 (DESIGN_NOTES, 1 Nov B1 re-decision): at i300, the last decision with tau <= 300 s (tau = f / 60): ({critic: V_c there} for each critic present,
    V_P's own 14 state columns there = priv_p columns 8-21, B1's COLS).  (None, None) when the game ended before 300 s (length_s < 300), was cut,
    has no samples (a side without any) or no privileged features, or has no decision up to 300 s.  Short games are counted and left out, as in B1."""
    sm = m.get("samples") or {}
    ls = m.get("length_s")
    if cut or "priv_p" not in s or not (sm.get("bot") and sm.get("foe")) or (ls is not None and float(ls) < 300.0):
        return None, None
    idx = np.flatnonzero(np.asarray(s["f"], np.float64) / 60.0 <= 300.0)
    if len(idx) == 0:
        return None, None
    i = int(idx[-1])
    v = {x: float(s[key][i]) for x, key in (("f", "v"), ("l", "v_l"), ("p", "v_p")) if key in s}
    return v, [float(y) for y in np.asarray(s["priv_p"])[i, 8:22]]


def critic_games(good: dict, metas: list, a) -> list:
    """Section 4's logging: per learned game (scored before the update, so each game is held out from the critic that scored it)
    its level, outcome and, per critic present (f always; l, p with --priv-critic 1), per phase of tau = f/60
    [n, sum G, sum G^2, sum V, sum (G - V)^2], G = the discounted return of r = reward - kl_adv_cost. Cut games get no "ph".
    D1: "v300" ({critic: V at i300}) and "x300" (V_P's 14 state columns at i300), see at_300."""
    out = []
    for k, s in good.items():
        m = metas[k] if k < len(metas) else {}
        cut = bool(s.get("cut", False))
        row = {"g": m.get("game"), "level": m.get("level"), "ai": m.get("ai"), "won": m.get("won"), "resigned": bool(m.get("resigned")),
               "takeover": bool(m.get("takeover")), "cut": cut, "priv_ok": bool(s["priv_ok"]) if "priv_ok" in s else None, "plan": m.get("plan_name")}
        row["v300"], row["x300"] = at_300(s, m, cut)
        if not cut:
            r = s["reward"] - kl_adv_cost(s, a)
            G = gae(r, np.zeros_like(r), a.gamma, 1.0, False, *time_args(s, a)).astype(np.float64)
            tau = np.asarray(s["f"], np.float64) / 60.0
            ph = {}
            for x, key in (("f", "v"), ("l", "v_l"), ("p", "v_p")):
                if key not in s:
                    continue
                V = np.asarray(s[key], np.float64)
                ph[x] = []
                for lo, hi in PHASES:
                    sel = (tau >= lo) & (tau < hi)
                    ph[x].append([int(sel.sum()), float(G[sel].sum()), float((G[sel] ** 2).sum()), float(V[sel].sum()), float(((G - V)[sel] ** 2).sum())])
            row["ph"] = ph
        out.append(row)
    return out


def kl_loss_term(lp, lref, ratio, a, scale):
    """--kl-in-loss 1: the per-decision KL-to-imitation penalty as a loss term, torch, per decision (to be summed like the pg term).
    k1 (default, the sampled-token form kl_cost uses): cost = min(kl * (lp - lref), 1) as a constant times the ratio, so its gradient
      is cost * grad lp, the score-function gradient of KL(pi || ref) with no discounting or GAE mixing it into other decisions.
    k3 (--kl-est k3): kl * (exp(d) - 1 - d), d = lref - lp, capped at 1: the low-variance estimator, whose gradient is that of KL(ref || pi).
    `scale` = 1 / std of the advantages, so the term is in the units of the (standardised) advantage in the pg term, as it was in the advantage."""
    import torch
    if getattr(a, "kl_est", "k1") == "k3":
        d = lref - lp
        term = torch.clamp(a.kl * (torch.exp(d) - 1 - d), max=1.0)
    else:
        term = torch.clamp(a.kl * (lp.detach() - lref), max=1.0) * ratio
    return term * scale


def progress(a, it: int, what: str, done: float) -> None:
    """One line the watcher on the PC turns into a bar (bot/jobs.py runs there: nothing to see on hosta)."""
    tmp = os.path.join(a.run, f"progress.json.{threading.get_ident()}")      # the player and the learner both report (31 Oct: one name killed a run)
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"iter": it, "iters": a.iters if a.cmd == "train" else 0, "what": what, "done": done, "t": time.time(), **(getattr(a, "progress_extra", None) or {})}, f)
        os.replace(tmp, os.path.join(a.run, "progress.json"))
    except OSError as e:      # 31 Oct: /scratch full for a moment, and a progress bar killed two runs: a report never stops the work
        print("progress not written:", e, flush=True)
    if getattr(a, "remote", None):      # learning on this PC: the bar is drawn here
        jobs.update("online_" + os.path.basename(a.run.rstrip("/\\")), "online " + os.path.basename(a.run.rstrip("/\\")), it + done, a.iters, "iterations")


def _game_files(path: str) -> tuple[str, str]:
    """(the game's done-marker with its result, its packed copy in the outbox) for a game file g<k>.pkl."""
    d, base = os.path.split(path)
    return os.path.join(d, base[:-4] + ".done.json"), os.path.join(d, "outbox", base[:-4] + ".wrp")


def finished_game(path: str):
    """remote9 (resume): the result of a game that finished in an earlier run of this iteration with the same weights (the start script
    wipes the work dir when the weights differ), else None. Finished = its done-marker is there and its game file too (unpacked, or packed in the outbox)."""
    done, wrp = _game_files(path)
    if not (os.path.exists(done) and (os.path.exists(path) or os.path.exists(wrp))):
        return None
    try:
        with open(done, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def games(a, now: str, work: str, it: int | None = None) -> list:
    """The iteration's games, side by side, with the weights in `now`. Games a previous run of this iteration finished with the same
    weights are not played again (remote9); a game that never finished starts clean."""
    it = a.it if it is None else it
    os.makedirs(work, exist_ok=True)
    stride, k0 = getattr(a, "stride", 0) or a.envs, getattr(a, "k0", 0)      # remote9: this host plays games k0 .. k0+envs-1 of an iteration of `stride` games (seed and game file by the global index)
    jobs_ = [(a, now, a.seed + it * stride + k0 + k, os.path.join(work, f"g{k0 + k}.pkl")) for k in range(a.envs)]
    results, todo = [], []
    keep = os.path.exists(os.path.join(work, "WEIGHTS_FP"))      # only the start script's work dirs say which weights their games were played with
    for j in jobs_:
        r = finished_game(j[3]) if keep else None
        if r is not None:
            results.append(r)
            continue
        for x in _game_files(j[3]) + (j[3],):      # a half-finished game of the earlier run: its pickle must not be packed as this one
            try:
                os.remove(x)
            except OSError:
                pass
        todo.append(j)
    if results:
        print(f"iteration {it}: {len(results)} games already finished with these weights are kept, {len(todo)} to play", flush=True)
    if not todo:
        return results
    with ProcessPoolExecutor(len(todo)) as pool:
        futs = {pool.submit(play, j): j for j in todo}
        for fut in as_completed(futs):
            try:
                r = fut.result()
            except (TimeoutError, OSError, ValueError) as e:
                print("failed game:", repr(e), flush=True)
                continue
            results.append(r)
            done = _game_files(futs[fut][3])[0]
            with open(done + ".tmp", "w", encoding="utf-8") as f:
                json.dump(r, f)
            os.replace(done + ".tmp", done)
            progress(a, it, f"playing, {len(results)} of {a.envs} games done", 0.0)
    return results


def roll_host(a) -> int:
    """On hosta/hostb (remote10): the rolling slot runner, see bot/roll.py."""
    from bot import roll
    return roll.run_host(a)


def play_iter(a) -> int:
    """On hosta, for a learner on the PC: one iteration's games with the weights given; PLAYED when all are in."""
    work = os.path.join(a.run, "work", f"it{a.it:04d}")
    results = games(a, a.weights, work)
    with open(os.path.join(work, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f)
    with open(os.path.join(work, "PLAYED"), "w") as f:
        f.write("played\n")
    return 0




def ssh(a, cmd: str, timeout: float = 60) -> str:
    try:
        return subprocess.run(["ssh", "-x", "-o", "BatchMode=yes", a.remote, cmd], capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL).stdout
    except subprocess.TimeoutExpired:
        return ""


SESSIONS: dict = {}


def _split(a) -> bool:
    return bool(getattr(a, "remote2", None)) and int(getattr(a, "remote2_envs", 0) or 0) > 0


def _host(a, n: int, split: bool = True):
    """A copy of the args that points the transport at host n (1: hosta, 2: hostb); split: hosta plays envs - remote2_envs of the games."""
    import copy
    h = copy.copy(a)
    s2 = int(getattr(a, "remote2_envs", 0) or 0)
    if n == 2:
        h.remote, h.remote_run, h.remote_play, h.remote_tree = a.remote2, a.remote2_run, a.remote2_play, a.remote2_tree
        h.remote_python = a.remote2_python or a.remote_python
        h.host_tag, h.host_envs, h.host_k0, h.host_env = "s", s2, a.envs - s2, a.remote2_env
    else:
        h.host_tag, h.host_envs, h.host_k0, h.host_env = "", (a.envs - s2 if split else a.envs), 0, getattr(a, "remote_env", "")
    h.host_split = split
    return h


def _start_games(h, it: int, weights: str) -> None:
    extra = f" --k0 {h.host_k0} --stride {h.envs}" if h.host_split else ""
    from bot import transport
    fp = transport.FP.get((getattr(h, "host_tag", ""), it), "")      # the start script keeps/wipes the iteration's work dir by it
    ssh(h, f"cd {h.remote_run} && {h.host_env} WEIGHTS_FP={fp} GPU_RUN={h.remote_run} ENVS={h.host_envs} MINUTES={h.minutes} setsid nohup bash {h.remote_play} {it} {weights} "
           f"--level {h.level} --hopeless {h.hopeless}{extra} > {h.remote_run}/play_{it:04d}.log 2>&1 < /dev/null &", timeout=30)


H2_CHECK = ('for d in {run}/work/it*; do [ -d "$d" ] || continue; p=$(cat "$d/play.pid" 2>/dev/null); '
            'if [ -n "$p" ] && kill -0 "$p" 2>/dev/null; then echo BUSY; elif [ -z "$(find "$d" -maxdepth 0 -mmin -45)" ]; then rm -rf "$d"; fi; done; '
            'test -f {py} && echo OK')      # a dir with a live player is BUSY; an old one goes; a young one stays (the start script keeps its games if the weights are the same)


def _host2_ready(a) -> bool:
    """Host 2 answers and has no earlier iteration of ours still playing (a dropped one may be): else host 1 plays all the games."""
    h = _host(a, 2)
    out = ssh(h, H2_CHECK.format(run=h.remote_run, py=h.remote_python), timeout=40)
    ok = "OK" in out and "BUSY" not in out
    if not ok:
        print(f"host 2 ({a.remote2}) not used this iteration: {out.strip()[:80] or 'no answer'}", flush=True)
    return ok


def _start_host2(a, it: int, ck: dict) -> dict:
    """In a thread: push the same weights to host 2, start its share, start its pull. A failure leaves session None (logged); never raises."""
    box = {"abandon": False, "session": None, "err": None}

    def run():
        try:
            from bot import transport
            h = _host(a, 2)
            transport.push_weights(h, it, ck)
            if box["abandon"]:
                return
            sess = transport.Session(h, it, a.learner)
            _start_games(h, it, f"{h.remote_run}/now_{it:04d}.pt")
            sess.start()
            box["session"] = sess
            if box["abandon"]:
                sess.cancel()
        except Exception as e:
            box["err"] = repr(e)[:200]
            print("host 2 start failed:", box["err"], flush=True)
    th = threading.Thread(target=run, daemon=True)
    th.start()
    box["th"] = th
    return box


def launch(a, it: int, ck: dict) -> dict:
    """Start iteration it's games on hosta (and hostb) with these weights (no optimizer state: a third of the bytes)."""
    remote = f"{a.remote_run}/now_{it:04d}.pt"
    split = _split(a) and getattr(a, "fast_transport", False) and _host2_ready(a)
    h1 = _host(a, 1, split)
    box2 = None
    if getattr(a, "fast_transport", False):      # bot/transport.py: resumable push, optional fp16; the pull starts with the games
        from bot import transport
        box2 = _start_host2(a, it, ck) if split else None
        ck = transport.push_weights(h1, it, ck)
        SESSIONS[it] = transport.Session(h1, it, a.learner)
    else:
        local = os.path.join(a.run, f"send_{it:04d}.pt")
        torch.save({k: v for k, v in ck.items() if k != "opt"}, local)
        subprocess.run(["scp", "-q", local, f"{a.remote}:{remote}"], check=True, timeout=900, stdin=subprocess.DEVNULL)
        os.remove(local)
    # the remote script runs `python -m bot.online play` with this run's map, level and envs; it deletes the weights after
    _start_games(h1, it, remote)
    if it in SESSIONS:
        SESSIONS[it].start()
    if split:
        box2["th"].join(timeout=a.remote2_start_timeout)
        if box2["th"].is_alive():
            box2["abandon"] = True
            print(f"host 2 not started within {a.remote2_start_timeout:.0f}s: iteration {it} on hosta's share alone", flush=True)
        SESSIONS[it] = (SESSIONS[it], box2)
    return ck


def _wait_pair(a, it: int, s1, box2) -> tuple[list, str]:
    """Host 1's games as before (its failure is the run's); host 2's join them if they are in within --remote2-grace of host 1's, else dropped and logged."""
    from bot import transport, gpu_learner as G
    results, local = s1.wait()
    t1 = dict(transport.TIMES)
    sess = box2["session"]
    info = {"h2_games": 0.0, "h2_dropped": 1.0, "h2_last": 0.0}
    why = box2["err"] or ("never started" if sess is None else None)
    if sess is not None:
        sess.th.join(timeout=a.remote2_grace)
        if sess.th.is_alive():
            why = f"still playing {a.remote2_grace:.0f}s after host 1 finished"
        elif sess.err or sess.results is None:
            why = f"pull failed: {sess.err!r}"
        else:
            r2, _ = sess.wait()
            results = results + r2
            info.update(h2_games=float(len(r2)), h2_dropped=0.0, h2_last=transport.TIMES.get("pull_last", 0.0))
            why = None
    if why:
        print(f"HOST 2 DROPPED for iteration {it} ({why}); learning on host 1's {len(results)} games", flush=True)
        if sess is not None:
            sess.cancel()
            for name in list(sess.got):
                G.PRE.pop(os.path.join(local, f"g{int(name[1:].split('.')[0])}.pkl"), None)
    transport.TIMES.clear()
    transport.TIMES.update(t1)
    transport.TIMES.update(info)
    return results, local


def fetch(a, it: int) -> tuple[list, str]:
    """Wait for hosta's games of iteration it, bring them here in one stream and clear them there."""
    import tarfile
    if it in SESSIONS:
        s = SESSIONS.pop(it)
        return _wait_pair(a, it, *s) if isinstance(s, tuple) else s.wait()
    rw = f"{a.remote_run}/work/it{it:04d}"
    while True:
        out = ssh(a, f"ls {rw}/PLAYED 2>/dev/null; cat {a.remote_run}/progress.json 2>/dev/null")
        if "PLAYED" in out:
            break
        try:
            p = json.loads(out.strip().splitlines()[-1])
            if p.get("iter") == it:
                progress(a, it, p["what"] + " on hosta", 0.0)
        except (ValueError, IndexError, KeyError):
            pass
        time.sleep(15)
    local = os.path.join(a.run, "work", f"it{it:04d}")
    os.makedirs(local, exist_ok=True)
    proc = subprocess.Popen(["ssh", "-x", a.remote, f"tar cf - -C {rw} ."], stdout=subprocess.PIPE, stdin=subprocess.DEVNULL)
    with tarfile.open(fileobj=proc.stdout, mode="r|") as tar:
        tar.extractall(local)               # our own games from hosta (this Python predates extract filters)
    proc.stdout.read()                      # tar pads to a full record after the end marker; unread, ssh blocks writing it
    proc.wait(timeout=600)
    ssh(a, f"rm -rf {rw}")
    with open(os.path.join(local, "results.json"), encoding="utf-8") as f:
        results = json.load(f)
    for r in results:
        r["path"] = os.path.join(local, os.path.basename(r["path"])) if r["path"] else None
    return results, local


def _pull_targets(a, pool) -> list:
    """(remote run dir, ssh target) per play host: where each host's logs live."""
    hs = pool.hosts if pool is not None else [_host(a, 1, False)] + ([_host(a, 2)] if getattr(a, "remote2", None) else [])
    seen, out = set(), []
    for h in hs:
        if (h.remote, h.remote_run) not in seen:
            seen.add((h.remote, h.remote_run))
            out.append((h.remote_run, h.remote))
    return out


def _pull_iteration_logs(a, pool, name: str, it: int, box: dict) -> None:
    """Background thread, once per finished iteration: bot.pull_logs copies every host's logs to C:/WarRoomBot/gpu_run_<name>/remote_logs. Never raises, never blocks training."""
    try:
        from bot import pull_logs
        res = {}
        for run, target in _pull_targets(a, pool):
            r = pull_logs.pull_all(run, name, hosts=[target])
            res.update({k: (len(v) if isinstance(v, list) else str(v)[:120]) for k, v in r.items()})
        box["last"] = {"iter": it, "hosts": res}
    except Exception as e:
        box["last"] = {"iter": it, "error": repr(e)[:150]}


def train(a) -> int:
    from bot import learner_lock        # (4 Nov, class fix) one learner on the PC, on any device; a no-op on a host (no C:\WarRoomBot)
    learner_lock.acquire("bot.online train", out=a.run)
    os.makedirs(a.run, exist_ok=True)
    last = os.path.join(a.run, "last.pt")
    ck = torch.load(last if os.path.exists(last) else a.model, map_location="cpu", weights_only=False)
    cfg, it0 = ck["cfg"], ck.get("iter", -1) + 1
    vo_done = int(ck.get("value_only_done", 0))      # --value-only-iters: learning iterations already done value-only (rides in last.pt, so a restart carries on the count)
    if getattr(a, "value_only_iters", 0) and not getattr(a, "gpu_learner", False):
        raise SystemExit("--value-only-iters is implemented in the GPU learner only (--gpu-learner)")
    priv_on, adv_c, upgo_w = int(getattr(a, "priv_critic", 0)), getattr(a, "adv_critic", "f"), float(getattr(a, "upgo", 0) or 0)
    if (priv_on or adv_c != "f" or upgo_w > 0) and not getattr(a, "gpu_learner", False):
        raise SystemExit("--priv-critic 1, --adv-critic l|p and --upgo are implemented in the GPU learner only (--gpu-learner)")
    if adv_c != "f" and not priv_on:
        raise SystemExit("--adv-critic l|p needs --priv-critic 1 (the advantage critic must exist)")
    if getattr(a, "gpu_learner", False):      # pass 1 and 2 batched on the GPU (bot/gpu_learner.py); default off
        from bot.gpu_learner import GpuLearner
        learner = GpuLearner(a, ck)
    else:
        if getattr(a, "kl_in_loss", 0):
            raise SystemExit("--kl-in-loss 1 is implemented in the GPU learner only (--gpu-learner)")
        learner = Learner(a, ck)
    a.learner = learner
    rolling = bool(getattr(a, "roll", 0))
    pool = None
    if rolling:      # remote10: rolling actors (bot/roll.py); the games never wait for a round, the learner takes the first n finished of each level
        if not (a.remote and getattr(a, "fast_transport", False) and getattr(a, "gpu_learner", False)):
            raise SystemExit("--roll 1 needs --remote, --fast-transport and --gpu-learner")
        if getattr(a, "takeover_mix", 0) > 0:
            raise SystemExit("--roll 1 does not combine with --takeover-mix")
        from bot import roll as R
        pool = R.RollPool(a, learner, cfg, it0, ck.get("learned_g", []))
        a.vdir = os.path.join(a.run, "ckpts")      # GpuLearner.score: each game's own weights for the replay check
        print(f"rolling actors: slots {[(h.remote, h.slots) for h in pool.hosts]}, per iteration {pool.quota}, {len(pool.learned)} games learned so far", flush=True)
        pool.start(ck if "iter" in ck else {**ck, "iter": it0 - 1})
    hist = CTL.load_hist(a.run)      # the finished iterations' kl, win rates, control and guard (D4/D5)
    ctl = CTL.Control(a, a.run, hist)
    log = open(os.path.join(a.run, "log.jsonl"), "a", encoding="utf-8")
    alarms = 0
    pending, bg = {}, ThreadPoolExecutor(a.depth + 1)
    pull_box, pull_thread = {}, None      # pull_logs after each iteration (background); its newest finished summary rides in the next log line as "pulled"
    pull_name = getattr(a, "pull_name", "") or os.path.basename(os.path.normpath(a.run))

    def start(k: int) -> None:
        nw = os.path.join(a.run, f"now_{k:04d}.pt")
        torch.save(learner.checkpoint(cfg, it - 1), nw)
        pending[k] = bg.submit(games, a, nw, os.path.join(a.run, "work", f"it{k:04d}"), k)

    for it in range(it0, a.iters):
        a.it = it
        t0 = time.time()
        ctl_rec = ctl.boundary(it, a, priv_on, bool(getattr(a, "gpu_learner", False)))      # D4: <run>/control.json, a SystemExit on an unknown key or value
        adv_c, upgo_w = a.adv_critic, float(a.upgo or 0)
        if ctl_rec["changed"] and hasattr(learner, "_selftested"):
            learner._selftested = False      # K2's selftest runs at the first update after a change
        if ctl_rec["changed"] or ctl_rec["start"]:
            print("control.json:", json.dumps(ctl_rec), flush=True)
        stale = False
        if rolling:
            results = pool.take(it)
            learner.it_now = it
            work = None
            stale = True      # every game was played with some earlier version; the replay check uses the version each was played with (GpuLearner.score)
        elif a.remote:
            if it == it0 or not a.pipeline:
                sent = learner.checkpoint(cfg, it - 1)
                sent = launch(a, it, sent)
                if hasattr(learner, "played_with"):      # the replay check with the very weights played with, stale or not
                    learner.played_with(it, sent)
            results, work = fetch(a, it)
            if a.pipeline and it + 1 < a.iters:
                # the next games start now, with the weights before this update: one update stale (as in IMPALA's actors,
                # Espeholt 2018); the PPO ratio is taken against the log-probability they were played with, so it stays exact
                sent = learner.checkpoint(cfg, it - 1)
                sent = launch(a, it + 1, sent)
                if hasattr(learner, "played_with"):
                    learner.played_with(it + 1, sent)
            stale = a.pipeline and it != it0
        else:
            work = os.path.join(a.run, "work", f"it{it:04d}")
            if it not in pending:
                start(it)
            results = pending.pop(it).result()
            os.remove(os.path.join(a.run, f"now_{it:04d}.pt"))
            if a.pipeline:
                # games start --depth updates ahead and play while these are learned: as stale as that (IMPALA's actors,
                # Espeholt 2018); the PPO ratio is taken against what they were played with. A game takes longer to play and
                # score than an update takes to learn, so with 1 the learner would wait for them (31 Oct)
                for k in range(it + 1, min(it + a.depth + 1, a.iters)):
                    if k not in pending:
                        start(k)
            stale = a.pipeline and it != it0
        t1 = time.time()
        # a game with no decisions died before it began (31 Oct: the Wine server went at 03:20 and 41 of 48 games came back empty):
        # it is a failed game, not a no-result; and the few survivors of such an iteration are no fair sample of the policy
        results = [r for r in results if not r.get("no_samples")]
        paths = [r["path"] for r in results if r["path"]] if len(results) * 2 >= a.envs else []
        metas = [r for r in results if r["path"]] if paths else []      # parallel to paths: level, ai, samples, ... (P1)
        if all(os.path.exists(p + ".score") for p in paths):
            if priv_on and paths:
                raise SystemExit("--priv-critic 1: the .score files carry no cores (the game side must not run with --model)")
            res = {}
            for k, p in enumerate(paths):
                with open(p + ".score", "rb") as f:
                    res[k] = pickle.load(f)
        else:
            res = learner.score(paths, metas)
        for k, r in enumerate(r for r in results if r["path"] and paths):
            if k in res:
                res[k]["cut"] = r["won"] is None and r["length_s"] is None     # the engine died: neither won, lost nor timed out
        worst = {k: s["check"] if "check" in s else float(np.abs(s["lp"] - s["played"]).max()) if len(s["lp"]) else 0.0 for k, s in res.items()}
        # the replay must give the log-probabilities played with; with stale games the weights moved since, so the check is
        # made on the first iteration of every start (the code on hosta v the code here) and the difference is logged as drift
        good = {k: s for k, s in res.items() if worst[k] < a.match or (stale and "check" not in s)}
        if a.check:
            print("replay v play, worst log-probability difference per game:", [f"{v:.1e}" for v in worst.values()], flush=True)
        n_scored = len(res)
        if priv_on:      # I5: decisions after a finished game's end would mean tau is not on the sample clock
            priv_bad = sum(int(bool(s.get("priv_bad"))) for s in res.values())
            if n_scored and priv_bad > 0.02 * n_scored:
                raise SystemExit(f"priv_bad {priv_bad} of {n_scored} games > 2%: decisions after the game's end, so the privileged features could come from the future")
        priv_fallback = sum(int(not s.get("priv_ok")) for s in good.values()) if priv_on and adv_c == "p" else 0
        if priv_fallback > 0.02 * max(1, len(good)):
            raise SystemExit(f"priv_fallback {priv_fallback} of {len(good)} learned games > 2%: find the cause (no --adv-critic p before E1)")
        critic = critic_games(good, metas, a) if good else []
        a.value_only = bool(good) and vo_done < getattr(a, "value_only_iters", 0)      # the critic warm-up: only the value loss trains, the policy is not touched
        selftest_trip = None
        try:
            stats = learner.update(good, it, a, dict(enumerate(paths))) if good else {}
        except SystemExit as e:
            if type(e).__name__ != "SelfTestFailed" or not ctl_rec["changed"]:
                raise
            # D5 (c): the K2 selftest failed on the first update after a control.json change: revert it (the selftest runs before any step) and go on
            selftest_trip = ctl.revert_selftest(it, a, str(e))
            adv_c, upgo_w = a.adv_critic, float(a.upgo or 0)
            ctl_rec.update(applied=CTL.applied_of(a), changed=False)
            stats = learner.update(good, it, a, dict(enumerate(paths)))
        vo_now = a.value_only
        if vo_now:
            vo_done += 1
        rec = {"iter": it, "games": len(results), "learned_from": len(good), "replay_mismatch": len(res) - len(good), "worst_diff": max(worst.values(), default=0.0),
               "won": sum(r["won"] is True for r in results), "lost": sum(r["won"] is False for r in results),
               "no_result": sum(r["won"] is None for r in results), "failed": max(0, a.envs - len(results)),
               "per_game": [[r["won"], r["length_s"], r["buildings_destroyed"], r["buildings_lost"], r["lead_end"]] for r in results],
               "seeds": [r.get("game") for r in results], "levels": [r.get("level") for r in results], "win_by_level": win_by_level(results), "plan_ids": [r.get("plan_gid") for r in results], "plan_names": [r.get("plan_name") for r in results],      # parallel to per_game; seed g = --seed + it * envs + k (the engine's own seed is 7000 + g)
               **({"takeover": [r.get("takeover") for r in results], "takeover_games": sum(bool(r.get("takeover")) for r in results)} if getattr(a, "takeover_mix", 0) > 0 else {}),
               "value_only": vo_now, "value_only_done": vo_done, **return_stats(good, a),
               "war_factory": sum(r["war_factory"] for r in results), "destroyed_median": float(np.median([r["buildings_destroyed"] for r in results])) if results else 0,
               "buildings_lost": float(np.mean([r["buildings_lost"] for r in results])) if results else 0,
               "units_lost": float(np.mean([r["units_lost"] for r in results])) if results else 0, "units_destroyed": float(np.mean([r["units_destroyed"] for r in results])) if results else 0,
               "last_building_sold": sum(r["last_sale"] > 0 for r in results), "no_samples": sum(r.get("no_samples", 0) for r in results), "sells": sum(r["sell"] for r in results),
               "decisions": sum(r["decisions"] for r in results), "refused": sum(r["illegal"] for r in results),
               "length_s": float(np.median([r["length_s"] or 0 for r in results])) if results else 0,
               "kl_to_imitation": float(np.mean(np.concatenate([s["played"] - s["lref"] for s in good.values()]))) if good else None,
               "adv_critic": adv_c, "upgo": upgo_w, "kl_by_level": kl_by_level(good, metas), "critic_games": critic,
               **({"priv_fallback": priv_fallback, "priv_bad": priv_bad} if priv_on else {}),
               "kl_worst": float(np.max(np.concatenate([s["played"] - s["lref"] for s in good.values()]))) if good else None,      # one masked cell shows here, not in the mean
               "kl_capped": sum(int((a.kl * (s["played"] - s["lref"]) > 1.0).sum()) for s in good.values()),
               "desync": sum(r.get("desync", 0) for r in results),
               "resigned": sum(r.get("resigned", 0) for r in results), "would_cut": sum(r.get("would_cut", 0) for r in results),
               "would_cut_but_won": sum(bool(r.get("would_cut")) and not r.get("resigned") and r["won"] is True for r in results),
               "cut_by": dict(Counter(r["cut_reason"] for r in results if r.get("resigned"))),
               "would_cut_by": dict(Counter(r["would_cut_reason"] for r in results if r.get("would_cut"))),
               "would_cut_but_won_by": dict(Counter(r["would_cut_reason"] for r in results if r.get("would_cut") and not r.get("resigned") and r["won"] is True)),
               "types": dict(sum((Counter(r["types"]) for r in results), Counter())),
               "play_s": round(t1 - t0), "learn_s": round(time.time() - t1), "ref_s": round(max((r.get("ref_s", 0) for r in results), default=0)), "depth": a.depth, "stale": stale, "learners": a.learners or a.envs, "device": a.device, "minibatch": a.minibatch or len(good), "legal_menu": a.legal_menu, **stats}
        rec["control"] = ctl_rec
        slim = {k: rec[k] for k in ("iter", "kl_to_imitation", "win_by_level", "control")}
        rec["guard"] = ctl.after_iteration(hist + [slim])      # D5: (a), (b) every iteration; a trip writes the previous values back to control.json
        if selftest_trip:
            rec["guard"]["selftest_trip"] = selftest_trip
        hist.append({**slim, "guard": {"trip": rec["guard"].get("trip")}})
        if rolling:
            rs = getattr(learner, "roll_stats", {})
            rec.update(pool.rec_fields(it, results, getattr(learner, "dropped", None)))
            rec.update(rs)
            rec.update(pool.slot_update(it, results, len(results) - int(rs.get("stale_dropped", 0)), float(rec["learn_s"]), int(rs.get("stale_dropped", 0))))      # DESIGN_NOTES 3 Nov
            ts = getattr(learner, "tape_stats", None)
            if ts is not None:      # tapes of this iteration: how many were built before the 22/22 point, and the seconds learn waited for the rest
                rec["tape"] = {k: round(v, 1) for k, v in ts.items()}
                ts.clear()
        if getattr(a, "fast_transport", False):
            from bot import transport
            rec["transport"] = {k: round(v, 1) for k, v in transport.TIMES.items()}
        if getattr(a, "remote", None) and not getattr(a, "no_pull_logs", False):
            rec["pulled"] = pull_box.get("last")      # key "pulled": the newest finished pull (the previous iteration's: this iteration's starts when it is complete); None before the first
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)
        ckpt = learner.checkpoint(cfg, it)
        ckpt["value_only_done"] = vo_done
        if rolling:
            ckpt["learned_g"] = pool.learned_with(results)      # in the same file as the weights: a game is learned exactly when this is saved
        torch.save(ckpt, last + ".tmp")
        os.replace(last + ".tmp", last)
        if rolling:
            pool.commit(results)
            if it + 1 < a.iters:
                pool.publish({k: v for k, v in ckpt.items() if k not in ("opt", "learned_g")}, it + 1)      # the next games start with it
        if getattr(a, "fast_transport", False) and a.remote and a.pipeline and not rolling and it + 2 < a.iters:
            # launch(it + 2) will play with exactly this checkpoint (one update stale): push it now, behind the next games
            from bot import transport
            ck_next = {k: v for k, v in ckpt.items() if k != "opt"}
            transport.prepush(_host(a, 1, _split(a)), it + 2, ck_next)
            if _split(a):
                transport.prepush(_host(a, 2), it + 2, ck_next)
        if (it + 1) % a.keep_every == 0:
            torch.save({k: v for k, v in ckpt.items() if k != "opt"}, os.path.join(a.run, f"it{it + 1:04d}.pt"))
        if a.check and good:
            after = learner.score(paths)
            up, down = [], []
            for k, s in good.items():
                d = after[k]["lp"] - s["played"]
                r = s["reward"] - kl_adv_cost(s, a)
                ad = gae(r, s["v"], a.gamma, a.lam, s.get("cut", False), *time_args(s, a))
                up.append(d[ad > 0]); down.append(d[ad <= 0])
            print(f"after the update, change in log p: advantage > 0 {np.concatenate(up).mean():+.5f}, advantage <= 0 {np.concatenate(down).mean():+.5f}", flush=True)
        if hasattr(learner, "release_tapes"):      # remote9: the tapes of this iteration go now (after the update and the --check rescore), not when the next iteration's games are all in
            learner.release_tapes()
            res = good = stats = critic = None
        if work:
            shutil.rmtree(work, ignore_errors=True)
        if getattr(a, "remote", None) and not getattr(a, "no_pull_logs", False) and (pull_thread is None or not pull_thread.is_alive()):
            pull_thread = threading.Thread(target=_pull_iteration_logs, args=(a, pool, pull_name, it, pull_box), daemon=True)      # iteration it is complete here
            pull_thread.start()
        alarms = alarms + 1 if rec["no_result"] + rec["failed"] >= a.stop_no_result * a.envs else 0
        if alarms >= a.stop_after:
            print(f"STOPPED at iteration {it}: {alarms} iterations in a row with {a.stop_no_result:.0%} of games without a result", flush=True)
            break
    learner.close()
    if rolling:
        pool.stop()
    progress(a, a.iters, "stopped", 1.0)
    with open(os.path.join(a.run, "DONE"), "w") as f:
        f.write("done\n")
    return 0


def watch(a) -> int:
    """On the PC: the run's progress as a bar, and a line for each iteration finished. One ssh a minute."""
    name = "online_" + os.path.basename(a.run.rstrip("/"))
    while True:
        cmd = f"cat {a.run}/progress.json; echo; tail -n 1 {a.run}/log.jsonl; ls {a.run}/DONE 2>/dev/null"
        try:
            out = subprocess.run(["ssh", "-x", a.host, cmd], capture_output=True, text=True, timeout=40, stdin=subprocess.DEVNULL).stdout.splitlines()
            p = json.loads(out[0])
            jobs.update(name, name, p["iter"] + p["done"], p["iters"], "iterations")
            if out[-1].endswith("DONE"):
                jobs.finish(name)
                return 0
        except (subprocess.TimeoutExpired, IndexError, ValueError, OSError):
            pass
        time.sleep(60)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m bot.online")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = argparse.ArgumentParser(add_help=False)      # how the games are played, wherever they are
    g.add_argument("--run", required=True, help="train: carries on from <run>/last.pt if it is there")
    g.add_argument("--map", required=True)
    g.add_argument("--map-name", required=True)
    g.add_argument("--level", default="medium_nocheat+oil,hard_nocheat+oil", help="comma list, slot/game g plays entry g mod n; each entry: easy|medium|hard, optionally _nocheat (or +nocheat) and +oil (parse_level)")
    g.add_argument("--envs", type=int, default=16)
    g.add_argument("--minutes", type=float, default=40)
    g.add_argument("--cash", type=int, default=10500)
    g.add_argument("--temperature", type=float, default=0.8)
    g.add_argument("--seed", type=int, default=10000)
    g.add_argument("--iters", type=int, default=30)
    g.add_argument("--time-discount", type=int, default=1, help="1: discount by game time, gamma^(dt/--decision-s) and lam^(dt/--decision-s) per decision, dt = game seconds to the next decision; 0: per decision (old)")
    g.add_argument("--decision-s", type=float, default=20.0, help="with --time-discount: the seconds one decision stands for, i.e. the gap at which --gamma and --lam apply = the median gap in plan_a it0055 (44 games, 48368 decisions); the horizon in game time is 1/(1-gamma*lam) x this = 12.8 s; raise it to look further ahead")
    g.add_argument("--gamma", type=float, default=0.999)       # the shaping is added to each game's rewards where it is played
    g.add_argument("--legal-menu", dest="legal_menu", action="store_true", default=True, help="every order only with what the game takes (imitate.UNITS_OF, queue room); ON by default")
    g.add_argument("--no-legal-menu", dest="legal_menu", action="store_false", help="turn --legal-menu off")
    g.add_argument("--hopeless", type=int, default=2, help="end hopeless games as a scored loss (bot/hopeless.py): 1 exact rules + window rule, 2 exact rules only, 0 off")
    g.add_argument("--hopeless-window", type=int, default=480, help="the window rule's length in game seconds (180, 300 or 480: the fits in bot/hopeless_fit.json)")
    g.add_argument("--hopeless-p", default="0.005", help="the share of the fit set's won games the window rule may cut: 0.005, 0.01, 0.02 or 0.05")
    g.add_argument("--resign-hold", type=float, default=0, help="OLD rule C, off by default (it cut 2 of 372 games that won): resign after this many s of no income and money < --resign-money (0: off)")
    g.add_argument("--resign-t", type=float, default=300, help="not before this game time (s): p95 of the first income in won games")
    g.add_argument("--resign-money", type=float, default=1000, help="below the cheapest purchase that brings income (the capture upgrade here)")
    g.add_argument("--resign-every", type=int, default=10, help="every n-th game never resigns: false resigns stay measurable (0: none)")
    g.add_argument("--timeout-reward", type=float, default=-1.0, help="a game that reaches --minutes with no winner (31 Oct: punish draws and time-outs)")
    g.add_argument("--plan", dest="plan", action="store_true", default=True, help="each game with a top player's plan on this map and match-up (imitate.pick_plan); ON by default")
    g.add_argument("--no-plan", dest="plan", action="store_false", help="turn --plan off")
    g.add_argument("--plan-off-frac", type=float, default=0.10, help="with --plan: the share of games played with plan=None (z_on 0), drawn from the game seed; pass_18 was trained with a 10%% plan dropout")
    g.add_argument("--shaping", type=float, default=0.0, help="reward per building of lead change: potential-based (Ng 1999)")
    g.add_argument("--takeover-mix", type=float, default=0.0, help="(1 Nov) the share of games per iteration that start from a take-over: a pro game of --takeover-src from a moment F, the bot plays the pro's seat on (bot/takeover_rl.py); 0: none, as before")
    g.add_argument("--takeover-src", default="", help="folder of the pro replays <gid>.rep.gz for this map (USA v USA, '!1v1 cxn 3 oils')")
    g.add_argument("--takeover-npz", default=os.environ.get("WARROOM_TAKEOVER_NPZ") or __import__("bot.takeover_rl", fromlist=["x"]).DEFAULT_NPZ, help="comma-separated folders of the extracted <gid>_<slot>.npz (the pro's decisions: history and plan)")
    g.add_argument("--takeover-frames-min", type=float, default=60.0, help="F is drawn uniformly in [min, max] game seconds. A CHOICE: the failures to practise are early collapse (sells its own supply/production at 20-90 s, 12.5%% of games) and stalls (6-10 min, 37%%)")
    g.add_argument("--takeover-frames-max", type=float, default=600.0)
    g.add_argument("--takeover-limit-min", type=float, default=12.0, help="a take-over game ends this many game minutes after F (a choice); time-out = --timeout-reward")
    g.add_argument("--takeover-guard-s", type=float, default=120.0, help="the game must last this long past F: the ghost plays the real opponent's orders only up to the replay's end")
    g.add_argument("--k0", type=int, default=0, help="remote9, play: the first game index of this host's share of an iteration (seed = --seed + it * stride + k0 + k, file g<k0+k>.pkl)")
    g.add_argument("--stride", type=int, default=0, help="remote9, play: the games of a whole iteration over all hosts (0: --envs)")
    p = sub.add_parser("play", parents=[g], help="on hosta: one iteration's games for a learner on the PC")
    p.add_argument("--it", type=int, required=True)
    p.add_argument("--weights", required=True)
    r = sub.add_parser("roll", parents=[g], help="on hosta/hostb (remote10): rolling slots, one game after the other in each, for a learner on the PC")
    r.add_argument("--slots", type=int, required=True, help="games played side by side on this host (a multiple of the number of levels: slot s plays level s mod n)")
    r.add_argument("--g-base", type=int, default=0, help="first global game index on this host (the learner gives each host its own range); the next index is kept in <run>/roll/next_g.json")
    r.add_argument("--host-tag", default="", help="'' hosta, 's' hostb")
    r.add_argument("--max-backlog", type=int, default=0, help="no new games while this many finished games wait for the learner (0: 4 x slots)")
    r.add_argument("--weights-dir", default=None)
    r.add_argument("--autosize", type=int, default=0, help="1: --slots is only the ceiling; the slots played are re-measured every --autosize-s from the cores and RAM the other users leave free")
    r.add_argument("--autosize-s", type=float, default=600.0)
    r.add_argument("--cores-per-game", type=float, default=0.73, help="measured on hosta")
    r.add_argument("--mb-per-game", type=float, default=1000.0, help="RSS of one game (wine included) until enough games run to measure it")
    r.add_argument("--core-frac", type=float, default=0.95, help="share of the cores the others leave free that the games may fill")
    r.add_argument("--ram-frac", type=float, default=0.80, help="games x RSS plus the others' memory stay under this share of the host's RAM")
    r.add_argument("--min-slots", type=int, default=0)
    r.add_argument("--prefixes", default="", help="comma list of WINEPREFIXes; slot s uses prefixes[s // --per-server] (one Wine server holds at most 88 games)")
    r.add_argument("--per-server", type=int, default=88)
    t = sub.add_parser("train", parents=[g])
    t.add_argument("--model", required=True, help="the imitation model: the start, and always the KL anchor")
    t.add_argument("--device", default="cpu", help="cuda: the learner on this PC's GPU, in float32")
    t.add_argument("--learners", type=int, default=0, help="learner processes; 0: one per game")
    t.add_argument("--remote", default=None, help="ssh host that plays the games (hosta); the learning is done here")
    t.add_argument("--remote-run", default=None, help="the run's folder there")
    t.add_argument("--remote-play", default=None, help="script there: <script> <iteration> <weights> runs `bot.online play`")
    t.add_argument("--remote-env", default="", help="remote9: 'K=V K2=V2' put before the play script on host 1")
    t.add_argument("--remote2", default=None, help="remote9: second play host (hostb), same weights; it plays --remote2-envs of the --envs games of an iteration, host 1 the rest (the batch keeps its size)")
    t.add_argument("--remote2-run", default=None)
    t.add_argument("--remote2-play", default=None)
    t.add_argument("--remote2-tree", default=None)
    t.add_argument("--remote2-python", default="/scratch/user/venv/bin/python")
    t.add_argument("--remote2-envs", type=int, default=0, help="host 2's share (even: the level is game index mod the level list)")
    t.add_argument("--remote2-env", default="", help="'K=V K2=V2' put before the play script on host 2")
    t.add_argument("--remote2-grace", type=float, default=180.0, help="s host 2 may take after host 1's games are all in; later, its games are dropped and the iteration learns on host 1's")
    t.add_argument("--remote2-start-timeout", type=float, default=300.0, help="s for host 2's weights push and start; later it sits the iteration out")
    t.add_argument("--roll", type=int, default=1, help="remote10: rolling actors. Slots (--slots here, --remote2-slots on host 2) stay full, a finished game is replaced at once with the newest weights on that host; "
                   "an iteration = the first --envs/len(levels) finished, unlearned games of each level. --envs is the learner's batch, not a slot count. Needs --gpu-learner --fast-transport")
    t.add_argument("--slots", type=int, default=44, help="--roll: slots on host 1 (hosta)")
    t.add_argument("--pull-name", default="", help="remote logs go to C:/WarRoomBot/gpu_run_<name>/remote_logs after every iteration; default: the run folder's name")
    t.add_argument("--no-pull-logs", action="store_true", help="do not pull the hosts' logs after each iteration")
    t.add_argument("--roll-hosts", default="", help="--roll: JSON file, more play hosts after hosta and --remote2: [{tag,remote,run,play,tree,slots,flags,env,python}]")
    t.add_argument("--remote2-slots", type=int, default=30, help="--roll: slots on host 2 (hostb)")
    t.add_argument("--roll-flags", default="", help="--roll: extra flags for `bot.online roll` on host 1 (e.g. '--autosize 1 --prefixes /a,/b')")
    t.add_argument("--remote2-roll-flags", default="", help="--roll: the same for host 2")
    t.add_argument("--roll-check", choices=("first", "all"), default="first", help="--roll: replay check with each game's own weights (ckpts/v<v>.pt) on the first iteration of a start only (the spec), or on every iteration; "
                   "games played with the current weights are always checked for free (pass 1 against what was played)")
    t.add_argument("--max-staleness", type=int, default=2, help="--roll: a game more than this many policy updates old is not learned (no tape, no loss; its result still counts); -1: off. Guard only: slots are matched to the learner (DESIGN_NOTES 3 Nov)")
    t.add_argument("--slot-control", dest="slot_control", action="store_true", default=True, help="--roll: size the actor slots each iteration so the games finished per iteration match the games learned (default; roll.SlotController)")
    t.add_argument("--no-slot-control", dest="slot_control", action="store_false", help="--roll: play all --slots always")
    t.add_argument("--roll-batch-max", type=int, default=0, help="--roll: learn every finished game up to this many per update, in the levels' mix (actors faster than the learner: a larger batch, not stale games; OpenAI Five 2019); 0: exactly --envs")
    t.add_argument("--roll-tape-wait", type=float, default=0, help="--roll: seconds take() waits for a selected game's missing host tape before building it on the PC")
    t.add_argument("--roll-tape-ahead", type=int, default=0, help="--roll: finished games whose tapes are recorded ahead of the learner (memory); 0: 2 x --envs")
    t.add_argument("--no-pipeline", dest="pipeline", action="store_false", help="wait for each update before the next games (default: they play while the last update is learned)")
    t.add_argument("--depth", type=int, default=2, help="games start this many updates ahead")
    t.add_argument("--epochs", type=int, default=2)
    t.add_argument("--chunk", type=int, default=64, help="decisions per game per update; memory is cut there")
    t.add_argument("--minibatch", type=int, default=0, help="chunks per update, drawn from all games at random; 0: as many as games")
    t.add_argument("--lr", type=float, default=1e-5)
    t.add_argument("--value-lr", type=float, default=1e-3)
    t.add_argument("--max-grad", type=float, default=0.5)
    t.add_argument("--clip", type=float, default=0.2)
    t.add_argument("--kl", type=float, default=0.10, help="the decision, 30 Oct")
    t.add_argument("--kl-in-loss", type=int, default=1, help="1: the KL-to-imitation penalty is a per-decision loss term (--kl), not part of the reward/advantage (needs --gpu-learner); 0: as before")
    t.add_argument("--kl-est", choices=("k1", "k3"), default="k1", help="--kl-in-loss 1: k1 = the sampled-token form kl_cost uses (default), k3 = exp(d)-1-d")
    t.add_argument("--selftest", type=int, default=1, help="K2: at the first update of every start, check on one minibatch that the policy gradient scales exactly 1/s with the advantage scale s (pg, KL term, UPGO) and that the critics and the policy are gradient-separate; SystemExit if not (needs --gpu-learner)")
    t.add_argument("--upgo", type=float, default=0.0, help="c_U, the weight of the UPGO policy term (AlphaStar); 0: off (needs --gpu-learner)")
    t.add_argument("--priv-critic", type=int, default=1, help="1: two more value heads, V_L (level, AI variant, clock) and V_P (plus both sides' state), on the detached core (bot/priv.py; needs --gpu-learner)")
    t.add_argument("--adv-critic", choices=("f", "l", "p"), default="l", help="which critic gives the advantage: f the plain one, l V_L, p V_P (p only after E1; needs --priv-critic 1)")
    t.add_argument("--lam", type=float, default=0.95)
    t.add_argument("--value-only-iters", type=int, default=1, help="the first N learning iterations of a run (counted from the resumed iteration; the count is kept in last.pt) train only the value loss: policy-gradient and KL terms weight 0, the policy is not updated (the games are still played with it). Needs --gpu-learner")
    t.add_argument("--match", type=float, default=MATCH)
    t.add_argument("--keep-every", type=int, default=5)
    t.add_argument("--stop-no-result", type=float, default=0.7)
    t.add_argument("--stop-after", type=int, default=3)
    t.add_argument("--check", action="store_true", help="also print the replay match and whether an update moved the choices the right way")
    t.add_argument("--fast-transport", action="store_true", help="remote2: games packed on hosta (bot.outbox) and pulled while they play, tapes recorded as they arrive, weights pushed resumably")
    t.add_argument("--weights-fp16", type=int, default=0, help="--fast-transport: weights sent as fp16 (the PC replays with the same rounded numbers)")
    t.add_argument("--remote-tree", default="/scratch/user/wr_k4", help="--fast-transport: PYTHONPATH root on hosta that holds bot/ with outbox.py")
    t.add_argument("--remote-python", default="/scratch/user/venv/bin/python")
    t.add_argument("--gpu-learner", action="store_true", help="with --remote --device cuda: both passes batched on this PC's GPU (bot/gpu_learner.py)")
    t.add_argument("--tape-procs", type=int, default=6, help="--gpu-learner: processes that record the games' masks (CPU)")
    t.add_argument("--gpu-mb", type=int, default=1, help="--gpu-learner: chunks per GPU forward in pass 2 (memory: 1 keeps the peak near 1.8 GB)")
    w = sub.add_parser("watch")
    w.add_argument("--host", required=True)
    w.add_argument("--run", required=True)
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    if getattr(a, "remote2", None) and getattr(a, "roll", 0):
        if not (a.remote2_run and a.remote2_play and a.remote2_tree and a.remote2_slots > 0):
            sys.exit("--remote2 with --roll needs --remote2-run/-play/-tree and --remote2-slots")
    elif getattr(a, "remote2", None):
        if not (a.remote2_run and a.remote2_play and a.remote2_tree and 0 < a.remote2_envs < a.envs and a.remote2_envs % 2 == 0):
            sys.exit("--remote2 needs --remote2-run/-play/-tree and an even --remote2-envs below --envs")
    for k in ("remote_run", "remote_play", "remote_tree", "remote_python", "remote2_run", "remote2_play", "remote2_tree", "remote2_python"):
        v = getattr(a, k, None)      # Git Bash rewrites /scratch/... into C:/Program Files/Git/scratch/... when it starts python.exe
        if v is not None and (not v.startswith("/") or ":" in v or "\\" in v):
            sys.exit(f"--{k.replace('_', '-')} {v!r} is not an hosta path; launch from PowerShell or set MSYS_NO_PATHCONV=1 on the python command")
    return {"train": train, "play": play_iter, "watch": watch, "roll": roll_host}[a.cmd](a)


if __name__ == "__main__":
    try:
        code = main()
    except Exception:
        # 31 Oct: the main thread died, the game threads held the process up and 88 games played on for nobody.
        # Out at once, with a code of its own: ol_sell.sh clears the games and resumes from last.pt
        traceback.print_exc()
        sys.stdout.flush()
        os._exit(70)
    sys.exit(code)
