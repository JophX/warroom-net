"""regress3nov game wrapper (3 Nov 2026). Lives beside bot/ in each tree it plays (not in it). Runs that tree's bot.refusal_count exactly as
the gates do and records, WITHOUT changing any behaviour (it only reads the observations, the orders the policy returned and the policy's
plan state), a trace to <work>/r3_trace.json:
  - plan: the done vector the model is shown (Policy.plan_done after each decision), when each entry changed, the first open entry (the
    model's z_next: imitate.encode_v3 takes the first entry not done) and its blocked run, by the rule of imitate.PlanState.screen (an
    upgrade, or a unit/building not in obs.buildable), so both trees are measured the same way;
  - orders: make and cancel orders by (type, template) with frames; sell orders (buildings per order);
  - own objects: distinct engine ids per own template (Command Centers, Power Plants, derricks made or captured), upgrade state changes
    (0 none, 1 being researched, 2 done).
On a tree with imitate.PlanState (HEAD) it also records the PlanState events exactly as v10games/p18demo/p18demo_game.py did.

Ablation switches (environment; each unset = the tree's own behaviour, so an arm without them plays the tree unchanged). They change
ONE input of the model each, for the regression ablations of docs/REGRESSION_3NOV.md, and live here so bot/ stays as the demo played it:
  WARROOM_PLAN_REOPEN=0      PlanState: a cancel reopens nothing (training's z_k never reopens; tree_A had no reopen)
  WARROOM_PLAN_UPSYNC=1      PlanState: an upgrade entry is done iff the game shows that upgrade started or done (tree_A, 31 Oct)
  WARROOM_PLAN_TRACK=marks   z_done = the marks themselves, not their prefix (tree_A)
  WARROOM_PLAN_TRACK=zk      z_done = arange < the make orders the game took (training's literal z_k, _file_parts), capped at the plan
  WARROOM_PLAN_TRACK=none    no plan at all (HEAD's refusal_count --no-plan: z_on 0, training's plan-free 25% of games); HEAD's
                             --plan is on by default, so leaving --plan out (wave 1 arm HNP) did NOT switch it off
  WARROOM_PLAY_WON=0|1       the `won` input (play: 1; training: 0 on 43% of rows)
  WARROOM_COUNTS_SCALE=PATH  History counts x factor[type] (counts_factors.py: training counts every pro click, play the sent orders)
  WARROOM_STYLE_GAMES=PATH   the style input of the plan's own player (style_inputs.py: training's StyleBook tokens of up to K_MAX other
                             games of that player), handed to Policy as style_games, so Policy.__init__ sets it where it always does;
                             unset = play's zeros (training's k = 0 case). A plan whose player has no other game plays unchanged
usage: python r3_trace.py <refusal_count args>"""
import inspect
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

import bot.imitate as I
import bot.refusal_count as rc
from bot import bridge as B, obs_spec as S

PLAN_FPS = 60
STUCK_S = {1: 90.0, 2: 81.0}       # the pros' p99 blocked run (imitate.PLAN_STUCK_S at HEAD); measurement only
T = {"ev": [], "sell": [], "orders": Counter(), "make": [], "up": [], "done_ev": [], "next": [], "f": 0,
     "stuck": {"longest_stuck_s": 0.0, "longest_entry": None, "stuck_over_p99": 0, "blocked_s": 0.0}}
OWN = defaultdict(set)
ST = {"g": None, "over": set(), "pd": None, "up": None, "k": None, "f": None}
MAKE_T = ("construct", "queue_unit", "queue_upgrade")
CANCEL_T = ("cancel_construct", "cancel_unit", "cancel_upgrade")
TI, REL = S.ENTITY.index("template"), S.ENTITY.index("relation")
AB_KEYS = ("WARROOM_PLAN_TRACK", "WARROOM_PLAN_REOPEN", "WARROOM_PLAN_UPSYNC", "WARROOM_PLAY_WON", "WARROOM_COUNTS_SCALE", "WARROOM_STYLE_GAMES")
AB = {k: os.environ.get(k, "") for k in AB_KEYS}

if hasattr(I, "PlanState") and (AB["WARROOM_PLAN_TRACK"] in ("zk", "marks") or AB["WARROOM_PLAN_REOPEN"] or AB["WARROOM_PLAN_UPSYNC"]):
    _MAKE = (I.OT["construct"], I.OT["queue_unit"], I.OT["queue_upgrade"])
    _CANCEL = (I.OT["cancel_construct"], I.OT["cancel_unit"], I.OT["cancel_upgrade"])

    class AblPlanState(I.PlanState):
        """HEAD's PlanState with the switches above; the same calls from Policy (order, refused, screen) at the same places."""

        def __init__(self, bo):
            super().__init__(bo)
            self.zk, self.zk_last = 0, False

        def order(self, typ, tmpl):
            if AB["WARROOM_PLAN_REOPEN"] == "0" and typ in _CANCEL:
                self.last = self.last_cancel = None
                self.zk_last = False
                return
            super().order(typ, tmpl)
            self.zk_last = typ in _MAKE and tmpl >= 0
            self.zk += int(self.zk_last)

        def refused(self):
            super().refused()
            if self.zk_last:
                self.zk -= 1
            self.zk_last = False

        def screen(self, frame, upgrades, buildable):
            if AB["WARROOM_PLAN_UPSYNC"] == "1" and len(self.up) and upgrades is not None:
                self.marked[self.up] = np.asarray(upgrades)[self.idx[self.up]] > 0
            return super().screen(frame, upgrades, buildable)

        def done(self):
            if AB["WARROOM_PLAN_TRACK"] == "zk":
                return np.arange(self.n) < min(self.zk, int((self.kind > 0).sum()))
            if AB["WARROOM_PLAN_TRACK"] == "marks":
                return self.marked.copy()
            return super().done()

    I.PlanState = AblPlanState

if AB["WARROOM_PLAY_WON"] in ("0", "1"):
    import torch
    _observation_batch = I.observation_batch

    def observation_batch(*a, **k):
        b = _observation_batch(*a, **k)
        b["won"] = torch.full_like(b["won"], int(AB["WARROOM_PLAY_WON"]))
        return b

    I.observation_batch = observation_batch

if AB["WARROOM_COUNTS_SCALE"]:
    with open(AB["WARROOM_COUNTS_SCALE"]) as _fh:
        _FAC = np.asarray(json.load(_fh)["factor"], np.float32)
    _features = I.History.features

    def features(self, ids, frame):
        since, ltype, counts = _features(self, ids, frame)
        return since, ltype, counts * _FAC[:len(counts)]

    I.History.features = features

_SZ = None
if AB["WARROOM_STYLE_GAMES"]:
    import bot.style as _style
    _SZ = np.load(AB["WARROOM_STYLE_GAMES"])

    def logs_of(files, k_max=None):
        """Policy.__init__ reads style_games through bot.style.logs_of (imported at the call): the precomputed tokens of the gid."""
        gid = str(files[0])
        return _SZ[f"tok_{gid}"], int(_SZ[f"k_{gid}"])

    _style.logs_of = logs_of

if hasattr(I, "PlanState"):
    MAKE = (I.OT["construct"], I.OT["queue_unit"], I.OT["queue_upgrade"])
    CANCEL = (I.OT["cancel_construct"], I.OT["cancel_unit"], I.OT["cancel_upgrade"])
    _order, _refused = I.PlanState.order, I.PlanState.refused

    def order(self, typ, tmpl):
        fo = self.first_open() if typ in MAKE else None
        _order(self, typ, tmpl)
        if typ in MAKE and tmpl >= 0:
            T["ev"].append(dict(f=T["f"], k="make", typ=int(typ), tmpl=int(tmpl), entry=self.last, first_open=fo))
        elif typ in CANCEL and tmpl >= 0:
            T["ev"].append(dict(f=T["f"], k="cancel", typ=int(typ), tmpl=int(tmpl), entry=self.last_cancel))

    def refused(self):
        if self.last is not None or self.last_cancel is not None:
            T["ev"].append(dict(f=T["f"], k="refused", entry=self.last, cancel_entry=self.last_cancel))
        _refused(self)

    I.PlanState.order, I.PlanState.refused = order, refused


def _trace(pol, obs, f, orders):
    for o in orders:
        if o.type in MAKE_T or o.type in CANCEL_T:
            T["orders"][f"{o.type}:{o.tmpl}"] += 1
            T["make"].append([f, o.type, int(o.tmpl)])
        elif o.type == "sell":
            T["sell"].append(dict(f=f, n=len(o.units), target=int(o.target_row)))
    ent = obs.entities
    n = min(len(ent), len(obs.ids))
    if n:
        own = ent[:n, REL] == 0
        for t, i in zip(ent[:n][own, TI].astype(np.int64).tolist(), np.asarray(obs.ids)[:n][own].tolist()):
            OWN[t].add(i)
    up = getattr(obs, "upgrades", None)
    if up is not None:
        u = np.asarray(up).astype(np.int64)
        prev = ST["up"] if ST["up"] is not None else np.zeros_like(u)
        for k in np.nonzero(u != prev)[0].tolist():
            T["up"].append([f, k, int(prev[k]), int(u[k])])
        ST["up"] = u.copy()
    pd, bo = getattr(pol, "plan_done", None), getattr(pol, "plan_bo", None)
    if pd is None or bo is None:
        return
    pd = np.asarray(pd, bool)
    prev = ST["pd"] if ST["pd"] is not None else np.zeros_like(pd)
    for k in np.nonzero(pd != prev)[0].tolist():
        T["done_ev"].append([f, k, int(pd[k])])
    ST["pd"] = pd.copy()
    kind, idx = np.asarray(bo)[:, 0], np.asarray(bo)[:, 1]
    left = (kind > 0) & ~pd
    k = int(np.argmax(left)) if left.any() else -1
    if k != ST["k"]:
        T["next"].append([f, k])
        ST["k"] = k
    blocked = k >= 0 and (kind[k] == 2 or not (np.asarray(obs.buildable) == idx[k]).any())
    if blocked and ST["f"] is not None and ST["g"] is not None and ST["g"][0] == k:
        T["stuck"]["blocked_s"] += (f - ST["f"]) / PLAN_FPS
    ST["f"] = f
    if blocked:
        if ST["g"] is None or ST["g"][0] != k:
            ST["g"] = (k, f)
        run = (f - ST["g"][1]) / PLAN_FPS
        if run > T["stuck"]["longest_stuck_s"]:
            T["stuck"]["longest_stuck_s"], T["stuck"]["longest_entry"] = run, k
        if run > STUCK_S[int(kind[k])] and k not in ST["over"]:
            ST["over"].add(k)
            T["stuck"]["stuck_over_p99"] += 1
    else:
        ST["g"] = None


class TracePolicy(I.Policy):
    def __init__(self, *a, **k):
        plan = k.get("plan")
        gid = str(plan.get("gid")) if isinstance(plan, dict) else None
        if _SZ is not None and gid and f"tok_{gid}" in _SZ.files and not k.get("style_games"):
            k["style_games"] = [gid]
            T["style"] = dict(gid=gid, k=int(_SZ[f"k_{gid}"]))
        super().__init__(*a, **k)
        T["style_on"] = "style_tok_u" in (getattr(self, "extra", None) or {})

    def act(self, obs):
        f = int(obs.header["frame"])
        T["f"] = f
        T["pol"] = self
        orders = super().act(obs)
        try:
            _trace(self, obs, f, orders)
        except Exception as e:          # noqa: BLE001  the trace must never change or stop a game
            T.setdefault("trace_err", repr(e)[:300])
        return orders


# HEAD's fogcheck.rows_out_of_view needs a cell argument refusal_count does not pass (and reads a Windows path): the fog-leak diagnostic
# is switched off there, as in p18demo_game.py. It is a count only (no effect on play). tree_A's two-argument version is left as it is.
if len(inspect.signature(rc.rows_out_of_view).parameters) > 2:
    def rows_out_of_view(ent, fog, cell=None):
        return 0, []
    rc.rows_out_of_view = rows_out_of_view

_game = rc.game


def _names():
    try:
        tm = [t[0] for t in B.templates()]
    except Exception:                   # noqa: BLE001
        tm = []
    try:
        with open(os.path.join(os.environ.get("WARROOM_TRAINER", ""), "UserData", "WarRoom", "upgrades.json"), encoding="utf-8") as fh:
            un = [u[0] for u in json.load(fh)]
    except Exception:                   # noqa: BLE001
        un = []
    return tm, un


def game(job):
    a, work, level, g = job
    r = _game(job)
    try:
        _finish(r, work, level, g)
    except Exception as e:              # noqa: BLE001  the result row of a played game is never lost to the trace
        r["r3"] = dict(error=repr(e)[:300])
    return r


def _finish(r, work, level, g):
    pol = T.get("pol")
    tm, un = _names()
    own = {(tm[t] if 0 <= t < len(tm) else str(t)): len(v) for t, v in OWN.items()}
    bo = np.asarray(getattr(pol, "plan_bo", np.zeros((0, 2))))
    out = dict(level=level, g=g, ev=T["ev"], sell=T["sell"], orders=dict(T["orders"]), make=T["make"], done_ev=T["done_ev"], next=T["next"],
               stuck=T["stuck"], own=own, trace_err=T.get("trace_err"),
               up=[[f, k, a_, b_, un[k] if 0 <= k < len(un) else str(k)] for f, k, a_, b_ in T["up"]],
               kind=bo[:, 0].tolist() if len(bo) else [], idx=bo[:, 1].tolist() if len(bo) else [],
               idx_name=[(un[int(i)] if k == 2 and 0 <= int(i) < len(un) else tm[int(i)] if 0 <= int(i) < len(tm) else str(int(i))) for k, i in bo.tolist()] if len(bo) else [],
               env=AB, plan_class=type(getattr(pol, "plan_tr", None)).__name__, style=T.get("style"), style_on=T.get("style_on"))
    tr = getattr(pol, "plan_tr", None)
    if tr is not None:
        out.update(count=tr.count, n=int(tr.n), marked=tr.marked.tolist(), first_open=tr.first_open(), zk=getattr(tr, "zk", None))
    r["r3"] = dict(cc=own.get("AmericaCommandCenter", 0), pp=own.get("AmericaPowerPlant", 0),
                   derricks=sum(v for k, v in own.items() if "derrick" in k.lower()),
                   sells=sum(x["n"] for x in T["sell"]), sell_orders=len(T["sell"]), longest_stuck_s=round(T["stuck"]["longest_stuck_s"], 1),
                   stuck_over_p99=T["stuck"]["stuck_over_p99"], blocked_s=round(T["stuck"]["blocked_s"], 1),
                   plan_n=int((bo[:, 0] > 0).sum()) if len(bo) else 0, trace_err=T.get("trace_err"),
                   ab={k: v for k, v in AB.items() if v}, plan_class=out["plan_class"], style=T.get("style"), style_on=T.get("style_on"))
    with open(os.path.join(work, "r3_trace.json"), "w") as fh:
        json.dump(out, fh)


game.__module__ = "bot.refusal_count"
game.__qualname__ = "game"
rc.game = game
rc.Policy = TracePolicy

if __name__ == "__main__":
    argv = sys.argv[1:]
    if AB["WARROOM_PLAN_TRACK"] == "none":
        argv = [x for x in argv if x != "--plan"] + ["--no-plan"]
    sys.exit(rc.main(argv))
