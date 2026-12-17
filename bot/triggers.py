"""Curriculum triggers (10 Nov, dozer-gate-1011): what the MAIN bot does in its own games that a scripted family could exploit.
User: "exploiters exploit something ... they should all get introduced only when there is something to exploit, and that happens
consistently".  One tracker per game, fed every decision; finish() -> one row of 0/1/None flags (None = the game ended before it was
sampled).  tools/league/curriculum.py reads the rows (league/trig_<host>.jsonl) and admits a family only at >= 30% over >= 200 games.
Flags (0/1, None = not sampled): see SPEC; the sample times are below."""
from __future__ import annotations

# Sample times = when each family's attack lands, from the user's own timelines in the families' docstrings (the clocks are the
# user's game of 9 Nov; the armies go at unit counts, so these are estimates, lower levels land later): Flashbang first push 6:53 and
# attack lines 7:55 -> 420; Destructor drop 6:18, home 6:52 -> 420; Tomahawk rush (Strategy Center $2500 then 4-6 units) -> 480;
# Cautious Tomahawk mega army (timeline to 18:15, 16-20 units) -> 900; Oil Killer raid
# (5 MDs + 3 Rangers by Chinook after Barracks 1+2) -> 300; Opus drop 1:07 at its fastest, slowed levels later -> 120.
DEF_T = (420.0, 480.0, 900.0)
T_OIL, OIL_R = 300.0, 0.10
T_AA, AA_R = 120.0, 0.25
# swtrig-1011 (user, 10 Nov: "the super weapon bot ... plays like a total camper ... overly cautious player that sits in its base ... then pushes"):
# the superweapon family exploits a PASSIVE main bot = one that has not pushed into the enemy base by 8:00 (the cannon's first shot ~8:00 kills
# oils).  A push = >= PUSH_N of our non-worker units, each within PUSH_R of a seen enemy structure (oil derricks excluded: a raid is not a push).
T_PUSH, PUSH_R, PUSH_N = 480.0, 0.12, 3
# cautrig-1011 (user, 10 Nov, verbatim): "both the super weapon and the ... overly cautious one, both of them are overly cautious and overly
# passive. Yes, both of them do punish passivity. You should not let the enemy build up and do everything they want without you retaliating ...
# The cautious tomahawk as well is able to punish that as well, because it comes in its best as well."  So tomahawk_cautious is gated by the same
# passivity measure sampled later: no push by 15:00 (its mega army lands ~15:00-18:15); "2+ def@15:00" is now only logged, it gates nothing.
T_PUSH_LATE = 900.0
# fortress-1011 (user, 10 Nov: "right now, just attacking earlier seems to be working against almost all enemies ... I need an enemy that punishes
# this kind of rushes"): the fortress exploits an AGGRESSIVE main bot = one that pushed into the enemy base by 8:00: push_480 = 1 - nopush_480.
DEFENCES = ("FireBase", "PatriotBattery")
AA = ("MissileDefender", "Avenger", "PatriotBattery")
# flag name -> (label for the log, family it gates; None = measured and logged only)
SPEC = {"cc_sold": ("CC sold", "dozerhunter"), "def0_420": ("0 def@7:00", "flashbang"), "def1_420": ("1 def@7:00", "destructor"),
        "def1_480": ("1 def@8:00", "tomahawk_rush"), "nopush_480": ("no push by 8:00", "superweapon"),
        "push_480": ("pushed by 8:00", "fortress"),
        "def2p_900": ("2+ def@15:00", None), "nopush_900": ("no push by 15:00", "tomahawk_cautious"), "oil_300": ("open oils@5:00", "oilkiller"),
        "aa_120": ("no home AA@2:00", "opus_script")}


class TrigTracker:
    def __init__(self, names, entity_fields):
        self.names = names
        ix = {n: i for i, n in enumerate(entity_fields)}
        self.i_t, self.i_rel, self.i_x, self.i_y = ix["template"], ix["relation"], ix["x"], ix["y"]
        self.i_built, self.i_str, self.i_wk = ix["built"], ix["structure"], ix["worker"]
        self.cc_sold = 0
        self.defs = {}
        self.oil = None
        self.aa = None
        self.push_t = None          # first game time (s) our army was in the enemy base, None = not (yet) seen
        self.push_seen_to = 0.0     # latest game time seen

    def _push(self, obs, t):
        own = self._own(obs)
        e = obs.entities
        n = int(obs.header.get("n_entities", len(e)))
        enemy = [r for r in e[:n] if int(r[self.i_rel]) == 2 and r[self.i_str] and "OilDerrick" not in self._name(r)]
        if not enemy:
            return
        army = [r for nm, r in own if not r[self.i_str] and not r[self.i_wk] and r[self.i_built] >= 1.0]
        near = sum(1 for a in army if any((a[self.i_x] - b[self.i_x]) ** 2 + (a[self.i_y] - b[self.i_y]) ** 2 <= PUSH_R ** 2 for b in enemy))
        if near >= PUSH_N:
            self.push_t = t

    def _name(self, r):
        k = int(r[self.i_t])
        return self.names[k] if 0 <= k < len(self.names) else ""

    def _own(self, obs):
        e = obs.entities
        try:
            n = int(obs.header["n_entities"])
        except (KeyError, TypeError):
            n = len(e)
        return [(self._name(r), r) for r in e[:n] if int(r[self.i_rel]) == 0]

    def update(self, obs, orders):
        try:
            t = obs.header["frame"] / 60.0
            for o in orders or []:
                if o.type == "sell" and o.units:
                    for u in o.units:
                        if u < len(obs.entities) and "CommandCenter" in self._name(obs.entities[u]):
                            self.cc_sold = 1
            self.push_seen_to = max(self.push_seen_to, t)
            if self.push_t is None and t <= T_PUSH_LATE + 1e-9:
                self._push(obs, t)
            need_def = [ck for ck in DEF_T if ck not in self.defs and t >= ck]
            need_oil = self.oil is None and t >= T_OIL
            need_aa = self.aa is None and t >= T_AA
            if not (need_def or need_oil or need_aa):
                return
            own = self._own(obs)
            if need_def:
                nd = sum(1 for nm, r in own if any(d in nm for d in DEFENCES) and r[self.i_built] >= 1.0)
                for ck in need_def:
                    self.defs[ck] = nd
            if need_oil:
                der = [r for nm, r in own if "OilDerrick" in nm]
                guards = [r for nm, r in own if r[self.i_built] >= 1.0 and "OilDerrick" not in nm and not r[self.i_wk]
                          and (any(d in nm for d in DEFENCES) or not r[self.i_str])]
                self.oil = int(any(not any((g[self.i_x] - d[self.i_x]) ** 2 + (g[self.i_y] - d[self.i_y]) ** 2 <= OIL_R ** 2 for g in guards)
                                   for d in der))
            if need_aa:
                cc = [r for nm, r in own if "CommandCenter" in nm]
                if cc:
                    c = cc[0]
                    self.aa = int(not any(any(a in nm for a in AA) and r[self.i_built] >= 1.0
                                          and (r[self.i_x] - c[self.i_x]) ** 2 + (r[self.i_y] - c[self.i_y]) ** 2 <= AA_R ** 2
                                          for nm, r in own))
        except Exception:      # a counter never breaks a game
            pass

    def finish(self) -> dict:
        d = self.defs
        out = {"cc_sold": self.cc_sold, "oil_300": self.oil, "aa_120": self.aa}
        out["first_push_t"] = self.push_t            # measurement (s of game time), None = not seen within the window
        if self.push_t is not None:
            out["nopush_480"] = 0 if self.push_t <= T_PUSH else 1
            out["nopush_900"] = 0 if self.push_t <= T_PUSH_LATE else 1
        else:
            out["nopush_480"] = 1 if self.push_seen_to >= T_PUSH else None     # None = the game ended before 8:00 (not sampled)
            out["nopush_900"] = 1 if self.push_seen_to >= T_PUSH_LATE else None
        n4 = out["nopush_480"]
        out["push_480"] = None if n4 is None else 1 - n4       # fortress-1011: the complement (the fortress punishes an early push)
        for name in SPEC:
            if name.startswith("def"):
                kind, t = name.split("_")
                n = d.get(float(t))
                out[name] = None if n is None else int({"def0": n == 0, "def1": n == 1, "def2p": n >= 2}[kind])
        return out
