"""behav-1011: a compact behaviour record per league game, so "does the bot adapt to what the enemy does?" can be tested on league games
(tools/league/adapt_report.py) and not only on gate games.  One tracker per game, fed every decision like bot/triggers.py TrigTracker, but it
only does work every SAMPLE_S (30 s) of game time (our state) and every SEEN_S (5 s) of game time (first sightings: one numpy pass).
finish() -> one dict, written by bot/rl_actor.py as one line of league/behav_<host>.jsonl (target < 4 KB per 15-min game).

Record: {"opp": {...}, "won", "len", "dt": 30, "tp": [type names], "st": [indices in tp that are structures], "s": [[t, [count per tp index], money, income, army_value, n_in_enemy_half,
n_near_enemy_structure], ...], "seen": {template: first_seen_s}, "push": first push s or None, "ccs": CC sold s or None}.
Counts are our BUILT things only (built >= 1) of every template, indexed by "tp" (trailing indices missing in a sample = 0)."""
from __future__ import annotations

import numpy as np

SAMPLE_S = 30.0
SEEN_S = 5.0
NEAR_R = 0.12          # same radius as bot/triggers.py PUSH_R


class BehavTracker:
    def __init__(self, names, entity_fields, scalar_fields, opp=None):
        self.names = names
        ix = {n: i for i, n in enumerate(entity_fields)}
        self.c = {k: ix[k] for k in ("template", "relation", "x", "y", "built", "structure", "worker", "ghost", "cost")}
        self.i_money = scalar_fields.index("money")
        self.i_income = scalar_fields.index("income")
        self.opp = dict(opp or {})
        self.tp, self.tpi, self.st = [], {}, set()
        self.samples = []
        self.seen = {}
        self.next_s = SAMPLE_S
        self.next_seen = 0.0
        self.cc_t = None
        self.base = None            # our first CommandCenter position, fixed once seen

    def _name(self, k):
        k = int(k)
        return self.names[k] if 0 <= k < len(self.names) else "?"

    def _tp(self, nm):
        i = self.tpi.get(nm)
        if i is None:
            i = self.tpi[nm] = len(self.tp)
            self.tp.append(nm)
        return i

    def update(self, obs, orders):
        try:
            t = obs.header["frame"] / 60.0
            if self.cc_t is None:
                for o in orders or []:
                    if o.type == "sell" and o.units:
                        for u in o.units:
                            if u < len(obs.entities) and "CommandCenter" in self._name(obs.entities[u][self.c["template"]]):
                                self.cc_t = round(t, 1)
            if t < self.next_seen and t < self.next_s:
                return
            e = obs.entities
            n = int(obs.header.get("n_entities", len(e)))
            e = np.asarray(e[:n])
            if t >= self.next_seen:
                self.next_seen = t + SEEN_S
                vis = e[(e[:, self.c["relation"]] == 2) & (e[:, self.c["ghost"]] == 0)]
                for k in np.unique(vis[:, self.c["template"]]).astype(int):
                    nm = self._name(k)
                    if nm not in self.seen:
                        self.seen[nm] = round(t, 1)
            if t >= self.next_s:
                self.next_s = (int(t // SAMPLE_S) + 1) * SAMPLE_S
                self._sample(obs, e, round(t, 1))
        except Exception:      # a counter never breaks a game
            pass

    def _sample(self, obs, e, t):
        c = self.c
        own = e[e[:, c["relation"]] == 0]
        built = own[own[:, c["built"]] >= 1.0]
        cnt = {}
        for k, is_st in zip(built[:, c["template"]].astype(int), built[:, c["structure"]]):
            i = self._tp(self._name(k))
            if is_st:
                self.st.add(i)
            cnt[i] = cnt.get(i, 0) + 1
        if self.base is None:
            for r in own:
                if "CommandCenter" in self._name(r[c["template"]]):
                    self.base = (float(r[c["x"]]), float(r[c["y"]]))
                    break
        army = built[(built[:, c["structure"]] == 0) & (built[:, c["worker"]] == 0)]
        value = int(round(float(army[:, c["cost"]].sum()) * 1000))
        foe = e[(e[:, c["relation"]] == 2) & (e[:, c["structure"]] == 1)]
        foe = np.array([r for r in foe if "OilDerrick" not in self._name(r[c["template"]])]).reshape(-1, e.shape[1])
        in_half = near = 0
        if len(army) and self.base is not None:
            if len(foe):
                eb = (float(foe[:, c["x"]].mean()), float(foe[:, c["y"]].mean()))
            else:
                eb = (1.0 - self.base[0], 1.0 - self.base[1])      # no enemy structure known: mirror of our base
            ax, ay = army[:, c["x"]], army[:, c["y"]]
            in_half = int((((ax - eb[0]) ** 2 + (ay - eb[1]) ** 2) < ((ax - self.base[0]) ** 2 + (ay - self.base[1]) ** 2)).sum())
        if len(army) and len(foe):
            d2 = (army[:, c["x"]][:, None] - foe[:, c["x"]][None, :]) ** 2 + (army[:, c["y"]][:, None] - foe[:, c["y"]][None, :]) ** 2
            near = int((d2 <= NEAR_R ** 2).any(axis=1).sum())
        top = max(cnt) + 1 if cnt else 0
        vec = [cnt.get(i, 0) for i in range(top)]
        self.samples.append([t, vec, int(obs.scalars[self.i_money]), int(obs.scalars[self.i_income]), value, in_half, near])

    def finish(self, trig=None, won=None, length_s=None) -> dict:
        push = None if trig is None else trig.push_t
        return {"opp": self.opp, "won": won, "len": None if length_s is None else round(float(length_s), 1), "dt": SAMPLE_S,
                "tp": self.tp, "st": sorted(self.st), "s": self.samples, "seen": self.seen, "push": None if push is None else round(push, 1), "ccs": self.cc_t}
