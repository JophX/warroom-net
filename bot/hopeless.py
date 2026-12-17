"""Hopeless states: end a game at once, scored as a LOSS (won=False, reason logged), when it can no longer be won or nothing happens.

Two kinds, both pure functions of the observation (no game files at run time: bot/hopeless_rules.json was read from the game's own
files by bot/hopeless_rules.py, bot/hopeless_fit.json was fitted on games by rl/hopeless_w/heur.py and online_fit.py):

1. EXACT rules (certain; each had 0 false losses over the 372 scanned games, wins included):
   no_armed_no_maker : no armed unit anywhere (inside Chinooks and buildings too, and queued ones), no Dozer (queued too), no completed
                       structure that can produce an armed unit or a Dozer, no superweapon structure.  Under-construction buildings
                       count for nothing here: without a Dozer nobody finishes them.  Losing the Dozer alone is not enough while a
                       completed producer lives; the Command Center makes Dozers.
   broke_builder_only: no armed unit, no producer and no producer scaffold, a Dozer lives, but money plus the value of every own
                       structure (a sale returns at most the cost) is below the cheapest producer: it cannot build one.
   broke_no_army     : no armed unit, no superweapon, no producer scaffold, no unit that can bring money in (supply truck, Chinook, worker,
                       hacker), no income for NO_INCOME_S s of game time (the observation's 60 s income was 0 at every look), and the most it
                       can still spend is below what the cheapest armed unit needs: money + sell_pct x cost of every completed own structure +
                       what a cancel returns (scaffolds, queued things, counted at full cost) < the cheapest armed unit its completed armed
                       producer makes, or, with no armed producer, < the cheapest armed producer a Dozer builds plus the cheapest armed unit
                       it makes (the Dozer or a Dozer-making structure must exist, else no_armed_no_maker holds).  sell_pct, the producers
                       and the prices come from the game's files (bot/hopeless_rules.py).  Own things of an unknown template block the cut.
   broke_no_army_kept: NOT exact.  broke_no_army with the value of every structure that makes an armed unit or a Dozer left out of the
                       sale bound (only the other structures are sold, at sell_pct).
2. WINDOW rule (a heuristic fitted on data): the last W s of game time hold too little going on.  Activity per look is what was spent,
   what was created (value of new own units and buildings), damage dealt to visible enemies (hp lost x cost) and enemy things that
   vanished; the window sums go through log1p, are weighted by weights learned by logistic regression (eventually won v not), and the
   cut is below a threshold chosen so that at most p of the fit set's won games ever fell below it (Silver et al. 2017 resign).
   Movement orders, rally points and income do not count: income alone is no sign of a game going anywhere.
"""
import json
import os
from collections import deque

import numpy as np

from bot import obs_spec as S

HERE = os.path.dirname(os.path.abspath(__file__))
E = {k: i for i, k in enumerate(S.ENTITY)}
SC = {k: i for i, k in enumerate(S.SCALAR)}
REASONS = ("no_armed_no_maker", "broke_builder_only", "window", "broke_no_army", "broke_no_army_kept")
NO_INCOME_S = 120.0


class Rules:
    """The game's own facts as lookup tables over the template vocabulary."""

    def __init__(self, path=None):
        with open(path or os.path.join(HERE, "hopeless_rules.json"), encoding="utf-8") as f:
            r = json.load(f)
        n = 1 + max(max(r[k]) for k in ("armed_unit", "dozer", "producer", "superweapon", "structure"))
        n = max(n, 1 + max(int(i) for i in r["cost"]))
        mk = lambda ids: np.isin(np.arange(n + 1), ids)           # (the last slot is the answer for unknown templates, -1)
        self.armed, self.dozer, self.producer = mk(r["armed_unit"]), mk(r["dozer"]), mk(r["producer"])
        self.superweapon, self.structure = mk(r["superweapon"]), mk(r["structure"])
        self.cost = np.zeros(n + 1)
        for i, c in r["cost"].items():
            self.cost[int(i)] = c
        self.cheapest = float(r["cheapest_producer_cost"])
        self.income_unit = mk(r["income_unit"])
        self.sell_pct = float(r["sell_pct"])
        self.armed_from = np.full(n + 1, np.inf)             # per armed producer: the cheapest armed unit it makes
        for i, c in r["cheapest_armed_from"].items():
            self.armed_from[int(i)] = c
        self.armed_path = float(r["cheapest_armed_path"])
        self.n = n


class Census:
    __slots__ = ("armed", "armed_q", "unknown_inside", "doz", "doz_q", "prod", "super", "prod_scaf", "sval", "money",
                 "income", "unknown", "income_units", "scaf_val", "q_val", "armed_from", "sval_np")


def census(obs, R):
    """What the player owns, counted for the exact rules."""
    ent = obs.entities
    c = Census()
    tm = ent[:, E["template"]].astype(np.int64)
    tm = np.where((tm >= 0) & (tm < R.n), tm, R.n)
    own = ent[:, E["relation"]] == 0
    st = ent[:, E["structure"]] > 0.5
    unit = own & ~st
    fin = ent[:, E["built"]] >= 1.0
    c.armed = int((unit & R.armed[tm]).sum())
    c.doz = int((unit & R.dozer[tm]).sum())
    # a transport or building holding units whose rows we might not see: count them as armed (the safe side)
    c.unknown_inside = int((own & (ent[:, E["contained"]] > 0)).sum())
    c.prod = int((own & st & fin & R.producer[tm]).sum())
    c.super = int((own & st & fin & R.superweapon[tm]).sum())
    c.prod_scaf = int((own & st & ~fin & (R.producer[tm] | R.superweapon[tm])).sum())
    c.sval = float(R.cost[tm][own & st & fin].sum())
    # for broke_no_army: what is still unaccounted for, what a cancel returns, the cheapest armed unit the completed armed producers make
    c.unknown = int((own & (tm == R.n)).sum())
    c.income_units = int((unit & R.income_unit[tm]).sum())
    c.sval_np = float(R.cost[tm][own & st & fin & ~R.producer[tm]].sum())      # completed structures that make neither an armed unit nor a Dozer
    c.scaf_val = float(R.cost[tm][own & st & ~fin].sum())
    c.armed_from = float(R.armed_from[tm][own & st & fin].min()) if (own & st & fin).any() else float("inf")
    q = obs.queue
    qa = qd = 0
    if q is not None:
        k = q[:, 0] == 1
        qi = np.where(k, q[:, 1].round().astype(np.int64), R.n)
        qi = np.where((qi >= 0) & (qi < R.n), qi, R.n)
        qa, qd = int((k & R.armed[qi]).sum()), int((k & R.dozer[qi]).sum())
        c.q_val = float(R.cost[qi][k].sum())
    else:
        c.q_val = 0.0
    c.armed_q, c.doz_q = qa, qd
    c.income = float(obs.scalars[SC["income"]])
    c.money = float(obs.scalars[SC["money"]])
    return c


def exact(c, R, no_income_s=0.0):
    """The reason the state is certainly lost, or None.  no_income_s: how long (s of game time) the income has been 0 (kept by Hopeless)."""
    army = c.armed + c.armed_q + c.unknown_inside
    if army == 0 and c.doz + c.doz_q == 0 and c.prod == 0 and c.super == 0:
        return "no_armed_no_maker"
    if army == 0 and c.doz > 0 and c.prod == 0 and c.super == 0 and c.prod_scaf == 0 and c.money + c.sval < R.cheapest:
        return "broke_builder_only"
    if (army == 0 and c.super == 0 and c.prod_scaf == 0 and c.unknown == 0 and c.income_units == 0 and c.income <= 0
            and no_income_s >= NO_INCOME_S and c.doz + c.doz_q + c.prod > 0):
        spend = c.money + R.sell_pct * c.sval + c.scaf_val + c.q_val
        if spend < min(c.armed_from, R.armed_path):         # (inf when it owns no armed producer: then the path from nothing)
            return "broke_no_army"
        # (1 Nov, not exact) the same, but a structure that makes armed units or Dozers (the Command Center too) is taken as kept, not sold:
        # selling the only Dozer-maker is no plan, and the bot that sits there broke has not found it in 11 minutes.  A time-out scores
        # like a loss, so only a cut game that would have been won costs anything: 0 of the 158 won scanned games.
        if c.money + R.sell_pct * c.sval_np + c.scaf_val + c.q_val < min(c.armed_from, R.armed_path):
            return "broke_no_army_kept"
    return None


class Window:
    """Rolling activity over the last W s of game time: spent, created, dealt, killed (see the module doc)."""
    NAMES = ("spent", "created", "dealt", "killed")

    def __init__(self, R, fit=None, W=None, p=None):
        if fit is None:
            with open(os.path.join(HERE, "hopeless_fit.json"), encoding="utf-8") as f:
                fit = json.load(f)
        W = float(W if W is not None else fit["default_W"])
        f = fit["windows"][str(int(W))]
        self.R, self.W = R, W
        self.w = np.array([f["weights"][n] for n in self.NAMES])
        self.theta = float(f["theta"][p or fit["default_p"]])
        self.q = deque()
        self.sum = np.zeros(4)
        self.prev = None            # (ids, hp, cost) of the visible enemies at the last look
        self.own_ids = None
        self.t0 = None
        self.last = None            # (t, money, income)

    def score(self):
        return float(np.log1p(np.maximum(self.sum, 0.0) / 100.0) @ self.w)

    def update(self, obs, t):
        """Take one look at game time t (s). Returns the window score once a full window is held, else None."""
        R = self.R
        ent = obs.entities
        ids = np.asarray(obs.ids[:len(ent)], dtype=np.int64)
        tm = ent[:, E["template"]].astype(np.int64)
        tm = np.where((tm >= 0) & (tm < R.n), tm, R.n)
        rel = ent[:, E["relation"]]
        ghost = ent[:, E["ghost"]] > 0.5
        own = rel == 0
        cost = R.cost[tm]
        money = float(obs.scalars[SC["money"]])
        income = float(obs.scalars[SC["income"]])
        created = dealt = killed = spent = 0.0
        own_ids = ids[own]
        en = (rel == 2) & ~ghost
        e_ids, e_hp, e_cost = ids[en], ent[en, E["hp"]], cost[en]
        if self.last is not None:
            dt = max(t - self.last[0], 0.0)
            earned = (0.5 * (income + self.last[2])) * dt / 60.0        # the 60 s income is a rate: its integral is what came in
            spent = earned - (money - self.last[1])          # (not clipped per look: the noise of the estimate cancels over the window, the sum is clipped)
            created = float(cost[own][~np.isin(own_ids, self.own_ids)].sum())
            pid, php, pcost = self.prev
            _, a, b = np.intersect1d(pid, e_ids, return_indices=True)
            dealt = float((np.maximum(php[a] - e_hp[b], 0.0) * pcost[a]).sum())
            killed = float(pcost[~np.isin(pid, ids)].sum())
        self.last, self.prev, self.own_ids = (t, money, income), (e_ids, e_hp, e_cost), own_ids
        if self.t0 is None:
            self.t0 = t
        x = np.array([spent, created, dealt, killed])
        self.q.append((t, x))
        self.sum += x
        while self.q and self.q[0][0] <= t - self.W:
            self.sum -= self.q.popleft()[1]
        if t - self.t0 < self.W - 1e-9:
            return None
        return self.score()


class Hopeless:
    """Per game: call look(obs, t) at every look; it returns the reason to end the game as a loss, or None."""

    def __init__(self, exact_rules=True, window=True, rules=None, fit=None, W=None, p=None):
        self.R = rules or Rules()
        self.exact_rules = exact_rules
        self.win = Window(self.R, fit, W, p) if window else None
        self.score = None
        self.zero_since = None      # game time since which the income has been 0 (None: it is positive)

    def look(self, obs, t):
        if float(obs.scalars[SC["income"]]) > 0:
            self.zero_since = None
        elif self.zero_since is None:
            self.zero_since = t
        if self.exact_rules:
            r = exact(census(obs, self.R), self.R, 0.0 if self.zero_since is None else t - self.zero_since)
            if r:
                return r
        if self.win is not None:
            self.score = self.win.update(obs, t)
            if self.score is not None and self.score < self.win.theta:
                return "window"
        return None
