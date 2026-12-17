"""The Dozer hunter, v2 (9 Nov 2026): a scripted bot that hunts the bot's Dozers from the start, rebuilt after the player watched v1.

His spec (the operator's relay of ~03:00), in his words:
  "it will just start off with like creating the two missile defenders ... same things as the drop agent, but this time we are not
  dropping the dozer and we're not dropping the ranger ... we're making two missile defenders first, and then we are making three
  rangers to just capture our oils, and then we are loading two missile defenders into the Chinook, going into the enemy base"
  "you go in and you drop next to their dozers, next to like one dozer, and you laser lock it, kill it, and then grab it back, go to
  the next dozer, and do the same thing ... and pack up and go back to your base"
  "If they sell later, it's actually better to drop a Humvee in their base. So you load up two missile defenders into a Humvee ...
  load it up in the Chinook at any point, go into their base, drop next to the dozer, kill it, load it back up, go to the next dozer"
  "then ... The AI literally just camps, it just makes like two defenses, and it takes up and builds a balance of units and builds like
  money in the back ... if I kill their dozers, they are forced to again attack me since they are on a timer"
  "we are not actually selling our supply center ... if we lose a Chinook, we just create a new Chinook and then create a new Humvee
  with two missile defenders and try to drop again"
His review of v1 (seed 3001 v the main bot, 9 Nov):
  "It didn't drop the two missile defenders that I said it should drop at the start. And then when you get the war factory, it should
  be dropping Humvees next to the Dozers and trying to attack the Dozers. It's not doing any of that ... this level is not using up all
  its money. We start with the highest level. We start with the most usage, or at least the middle level. But this is not playing
  perfect at all ... What is this bot doing except being just a middle ground between just a camper without actually making a
  super weapon?"
  "the bot ours is going to keep its command centers, and it's going to keep scanning around, not just the same spot, it keeps scanning
  around the enemy base to find where the dozers are and just find if the enemy does indeed later sell their command center."
Why v1 never hunted: its hunt waited until it saw the bot's Command Center gone, and the main bot keeps its Command Center (seed 3001:
the replay shows its Command Center, object 38, firing its powers until 24:35; its one sell, at 16:38, was another building, object 50).
v1 also stopped making units at 12 Humvees and held up to $60,725 from 14:30 to the end.

v2:
  - The hunt runs from the start, every game. 0:45: the 2 opening MDs board the free Chinook (it comes with the Supply Center) and are
    dropped next to one of its Dozers; they laser-lock it, board again, go to the next one, then home. Once the War Factory is up,
    each trip carries Humvees with 2 MDs aboard (the Chinook's 8 slots hold 2 Humvees, 3 each, and 2 more MDs). It drops them next to
    a Dozer, and they attack it.
  - Our Command Center is never sold (nor the Supply Center: it builds the Chinooks). The Spy Satellite (every 60 s) and the SpyDrone
    (every 90 s) look around its base, never the same spot twice in a row. They look first where its Dozers were last seen and where its
    buildings are going up (a Dozer is there), then at its Command Center's spot, then in turn around the base. CIA Intelligence (30 s
    of what its units see, every 5 min) is used while a trip is out.
  - Its Command Center seen gone (sold or destroyed) is no longer the gate but raises the priority. The hunt takes more anti-air and
    waits half as long between trips, because Dozers it cannot rebuild are worth more.
  - Spending: every War Factory and Barracks makes units whenever there is money, up to hum_cap Humvees (40 top, 30 middle; v1
    stopped at 12). Money is saved only for the next building of the level's plan, and only while a Dozer is free to build it. Money left over for 20 s with every
    factory busy buys one more War Factory (then Fire Bases). result.json records the money every 5 s.
  - Aggression: the army (Humvees with MDs) camps behind the 2 Fire Bases until it is worth attack_at and attack_x times the most of
    the bot's army seen in the last 150 s. Then it attacks its Dozers first, then its production, then everything. It falls back to
    the front when it has lost 65% or meets 1.5 times its own value.
  - Levels (DH_LEVELS): 3 = the top, the default ("We start with the highest level ... the most usage"): 2 War Factories (3 when money
    floats), 2 Barracks, 3 Dozers, 1 Chinook, 1 drop zone, attacks at $5000. 2 = the middle, the fallback ("or at least the
    middle level"): 1 War Factory (2 when money floats), 1 Barracks, 2 Dozers, 1 Chinook, 2 drop zones, attacks at $9000.
v2.1 (the player's level-3 game of 9 Nov 12:05, C:\WarRoomBot\human_games\2026-11-09_1205_vs_dh_human_L3_you1): "after the first drop,
it has Humvees. It should make to put two missile defenders into the Humvee and then drop ... So after the first drop, it should be
dropping Humvees with two missile defenders. And ... it should only make a Chinook when the other one has died."
Why trips 2 and 3 of that game were bare-MD drops and no Humvee ever flew: each Humvee joined the army as it came out (the front, or his
raiders in our base from 3:05) and died before 2 MDs were aboard, so pick_team() fell back to 2 MDs. Money: a 2nd Chinook bought at 0:37
before the free one came, then every $300-700 went to units at once, so after the 3rd Chinook was lost (4:46) no $1200 ever stood for a
new one (money $25-625 to 6:45), nor $800 for the Power Plant lost at 3:55 (power 0/2 to the end: the engine stretches build times when
power is short, ThingTemplate::calcTimeToBuild).
  - After the first drop, Humvee trips only: 2 Humvees with 2 MDs aboard each (1 once it has waited HUM_WAIT_S for the 2nd), and 2 spare
    MDs in the Chinook's 2 free slots. The bare-MD trip is the opening's only (no drop made yet, no Humvee in the pool).
  - The hunt pool: while the hunt is on, the first POOL_N Humvees at home wait by the Chinook, out of the army, and the MDs board them
    first; they fight only the bot's units that come within POOL_DEF of them.
  - One Chinook at a time at every level: a new one only when none is alive or queued, and never in the CH_FREE_S after a Supply Center
    stands (its free Chinook comes then). The Chinook owed is the first claim on the money, then a power fix (Control Rods or a Power
    Plant, when power is short), then the plan's next building; units get the rest.
  - A lost Dozer is replaced before the Strategy Center too (none left); its Command Center's placeholder is guessed once (the log
    said "is gone" 1552 times in that game).
v2.2 (the player's answers, 9 Nov ~12:55): "whenever it drops, it immediately leaves the units there and comes back into the base ready
to pick up the other next units ... whenever it dies, then we ... just load up the next ones." The Chinook flies home the moment the
team is out and is ready for the next team at once; the dropped team hunts on the ground (raid()) and is never picked up.
Kept from v1: its safety rules (anti-air near the Chinook in flight, or the bot's army or defences at the dropped team: pick up and
fly home; time limits; a cooldown between trips), the Chinook rebuilt at our Supply Center, his camp (2 Fire Bases and Bombardment),
and the super weapon bot's base (bot/scripted_superweapon.py: the drop bot's opening, Dozers that run from raiders, power upkeep).

Our additions, each logged when it acts:
  1. (v2.1: one Chinook at a time, so one squad) never two squads on the same Dozer; a lost Chinook is replaced before anything else.
  2. The flight route: straight, or round one of the two map corners on the flanks, whichever passes the bot's known anti-air least.
  3. Anti-air weighted by what it is (a Patriot 4, an Avenger 3, an MD or a Humvee 1, a Ranger 0.25, read from the bot's units that
     can hit aircraft). A trip turns back at the level's risk (top 3, middle 2; one more once its Command Center is gone), or when
     the Chinook is down to half health.
  4. (v2.2) After the drop the team hunts on the ground: the nearest Dozer within RAID_R, then what is in reach, then the next lead.
  5. Anti-air at the Chinook while the team fights: the Chinook leaves, and the team fights on as part of the army.
  6. No Dozer known: the Chinook looks where its buildings are going up or where a Dozer was last seen, else at the edge of its base.
  7. The 2 spare Chinook slots of a Humvee trip take 2 MDs when 2 are free.
  8. The 3rd Dozer at the top level, so its plan builds in parallel; a lost Dozer is replaced at both levels.
  9. The drop lands beside the Dozer on passable ground, on the side its anti-air reaches least. No trip starts while every known
     Dozer is covered.

    python -m bot.scripted_dozerhunter --spawn 1 --seed 3001 [--level 3]    # one lockstep game: replay, result.json, script log
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import bridge as B, obs_spec as S  # noqa: E402
from bot import scripted_opus as O  # noqa: E402
from bot.scripted_opus import CC, DOZER, MD, NAMES, RANGER, RAX, SC, TID, WF, clip01, dist, short, unit  # noqa: E402
from bot.scripted_superweapon import (COST, COSTS, FIREBASE, HUMVEE, P_BOMBARD, P_CIA, P_SAT, SDZ, SDZ_SPOTS, SK_EXTRA_FB,  # noqa: E402
                                      SK_FRONT, STRAT, SuperweaponBot)

CHINOOK = O.CHINOOK
AIRFIELD = TID["AmericaAirfield"]
PROD = (WF, RAX, SC, CC, AIRFIELD, STRAT)          # the bot's production first when the army attacks
OUT = r"C:\WarRoomBot\scripted_dozerhunter"
CHINOOK_COST = 1200

# The levels. fb, bombard: his camp; sdz: drop zones; wf / wf_max: War Factories planned / at most (the extra one only when money
# floats); rax: Barracks; chinooks: 1 at every level (9 Nov: "only make an extra Chinook when your previous Chinook has
# died"); dozers: Dozers kept; hum_cap: Humvees at most (out, inside, queued);
# mds_per_hum: MDs in each Humvee (his "two missile defenders into a Humvee"); attack_at / attack_x: the army attacks when worth this
# much and this many times the most of the bot's army seen lately; risk: the anti-air a trip accepts; cooldown: s between trips
DH_LEVELS = {2: dict(name="middle", fb=2, bombard=True, sdz=2, wf=1, wf_max=2, rax=1, chinooks=1, dozers=2, hum_cap=30, mds_per_hum=2,
                     attack_at=9000.0, attack_x=1.6, risk=2.0, cooldown=40.0),
             3: dict(name="top", fb=2, bombard=True, sdz=1, wf=2, wf_max=3, rax=2, chinooks=1, dozers=3, hum_cap=40, mds_per_hum=2,
                     attack_at=5000.0, attack_x=1.2, risk=3.0, cooldown=20.0)}
DH_DEFAULT = 3

SEEN_S = 45.0            # a Dozer seen this recently is a target
LEAD_S = 150.0           # where one was seen this recently is where to look for it
RAID_R = 0.15            # (v2.2) a dropped team goes at a Dozer of its this near, on the ground
LOOK_S = 10.0            # no Dozer known: the Chinook looks this long, then goes home
DROP_OFF = 0.025         # the drop point: this far from the Dozer, on our side
FLOAT_MONEY, FLOAT_S = 1500.0, 20.0      # money above the saving for this long with every factory busy = floating
HUM_WAIT_S = 30.0        # (v2.1) 1 Humvee of the pool ready: the trip waits this long for the 2nd
POOL_N = 2               # (v2.1) Humvees kept by the Chinook for the next trip (its 8 slots: 2 Humvees of 3, 2 MDs)
POOL_DEF = 0.10          # (v2.1) the pool fights only the bot's units this near its spot
CH_FREE_S = 20.0         # (v2.1) a Supply Center's free Chinook comes within this long of it standing (8 s in the 12:05 game)
# what can shoot at the Chinook (Weapon.ini reaches, with a margin) and how much it counts; others whose weapons hit aircraft (the
# antimask's airborne-vehicle bit): AA_DEFAULT
AA_KIND = (("PatriotBattery", 420.0, 4.0), ("Avenger", 330.0, 3.0), ("MissileDefender", 230.0, 1.0), ("Humvee", 330.0, 1.0),
           ("Comanche", 300.0, 1.5), ("Raptor", 300.0, 1.5), ("StealthFighter", 300.0, 1.5), ("Ranger", 180.0, 0.25))
AA_DEFAULT = (250.0, 0.5)
GROUND_DEF = (("FireBase", 300.0), ("PatriotBattery", 300.0))


class DozerHunterBot(SuperweaponBot):
    OPENING_Q = (("md1", MD), ("md2", MD), ("r1", RANGER), ("upg", "upg"), ("r2", RANGER), ("r3", RANGER))

    def __init__(self, spawn: int = 1, takeover_model: str | None = None, takeover_at: float | None = None, seed: int = 0,
                 dh_level: int | None = None, require_sell: bool = True, slow: float | None = None):
        super().__init__(spawn, takeover_model, takeover_at, seed, slow=slow)       # slow: the slowness toolkit (OpusBot.slow_layer)
        self.require_sell = bool(require_sell)   # the player's ruling (9 Nov): "You can't hunt when someone has a [Command Center]" -> no trip before its CC is seen gone
        self.dh_level = DH_DEFAULT if dh_level is None else int(dh_level)
        self.lv = dict(DH_LEVELS[self.dh_level])
        self.done["scan"] = 0.0          # no Spy Satellite over our own base (the drop bot's): every scan goes to its base
        self.edz = {}                    # its Dozer id -> (x, y, last seen)
        self.sites = []                  # its buildings going up (a Dozer is there): (x, y, last seen)
        self.ecc = {}                    # its Command Centers: spot key -> (x, y, last seen); its start until one is seen
        self.ecc_gone_t = None           # when every Command Center of it was seen gone
        self.squads = {}                 # Chinook id -> the trip under way
        self.next_go = {}                # Chinook id -> no trip before this game time
        self.n_trips = 0
        self.pool = []                   # (v2.1) the Humvee ids kept by the Chinook for the next trip
        self.one_ready_t = None          # since when 1 pool Humvee has its MDs aboard
        self.sc_up = {}                  # our Supply Center id -> when it was first seen standing
        self.ch_owed = False             # no Chinook alive or queued, and one is due (this decision)
        self.ecc_guessed = False         # its start was put in self.ecc as the guess, once
        self.raiders = {}                # (v2.2) dropped unit id -> its first target: they hunt on the ground
        self.raid_tq = {}                # its Dozer id -> where a raider last went at it
        self.hunts = []                  # finished trips: (start, mode, kills, how it ended, squad)
        self.drops = {"md": 0, "humvee": 0}
        self.dz_kills = 0
        self.last_found = True           # the last finished trip saw a Dozer
        self.scan_hist = []              # (t, point, why) of every Spy Satellite / SpyDrone look
        self.ring_i = 0
        self.float_since = None
        self.sinks = 0                   # buildings bought because money floated
        self.money_log = []              # (t, money, saved for the plan) every 5 s
        self.reserve, self.reserve_for = 0.0, None
        self.attack_v, self.n_attacks = 0.0, 0
        self._aa = None

    # ---------------------------------------------------------------- the base: the super weapon bot's, without the cannon
    def armed(self) -> bool:
        return self.ev.get("wf_done") is not None          # power upkeep and the plan's power gate: once the War Factory stands

    def late(self) -> bool:
        return self.ev.get("strat_done") is not None       # the camp phase and the power record: once the Strategy Center stands

    def cannon(self, w):
        return

    def sells(self, w):
        """nothing is sold ("the bot ours is going to keep its command centers"; "we are not actually selling our supply
        center"); the War Factory standing ends the build phase"""
        if self.built_any(w, WF) and self.phase == "build":
            self.set_phase("tech")

    def tech(self, w):
        """Bombardment once the Strategy Center stands (his camp); the buildings themselves come from plan()"""
        if self.corner_up is None:
            self.corner_up = (self.deep_spot(), 0.0)      # (dozer_upkeep's corner) idle Dozers wait deep in the base
        strat = self.mine(w, STRAT, True)
        if self.lv["bombard"] and strat and self.scal(w, "plan_bombard") < 0.5 and w.power(P_BOMBARD) >= 0.999:
            self.want(1, B.Order("power", [strat[0]], power=P_BOMBARD), "Strategy Center: battle plan Bombardment", key="bombard", gap=12.0,
                      then=lambda: self.mark("bombard", w))
        if strat and self.scal(w, "plan_bombard") >= 0.5:
            self.mark("bombard_on", w, "Bombardment is on")

    # ---------------------------------------------------------------- what we know of its base
    def in_view(self, w, q) -> bool:
        fog = w.obs.planes[S.PLANE_NAMES.index("fog")]
        g = fog.shape[0]
        return int(fog[min(g - 1, max(0, int(q[1] * g))), min(g - 1, max(0, int(q[0] * g)))]) == 255

    def scout(self, w):
        """its Dozers (where last seen), its buildings going up, its Command Centers (standing / gone)"""
        t = w.t
        vis = set()
        for r in w.enemy:
            vis.add(w.ids[r])
            if w.tm[r] == DOZER:
                self.edz[w.ids[r]] = (float(w.x[r]), float(w.y[r]), t)
        for k in [k for k, v in self.edz.items() if t - v[2] > LEAD_S or (k not in vis and t - v[2] > 2.0 and self.in_view(w, v[:2]))]:
            del self.edz[k]                                  # long unseen, or its spot in view and it is not there
        self.sites = [(float(w.x[r]), float(w.y[r]), t) for r in w.enemy_known if w.struct[r] and not w.built[r] and w.tm[r] != O.DERRICK]
        # its Command Centers: every spot one was seen at (its start until then); a spot in view with none there = gone
        if not self.ecc and not self.ecc_guessed:      # once (v2.1: put back every decision, it was found gone every decision)
            self.ecc_guessed = True
            self.ecc[(round(self.es[0], 2), round(self.es[1], 2))] = (self.es[0], self.es[1], -1.0)
        seen = [r for r in w.enemy_known if w.tm[r] == CC and not w.ghost[r]]
        if seen:
            for k in [k for k, v in self.ecc.items() if v[2] < 0]:
                del self.ecc[k]                              # its start was a guess: the real one is in view
        for r in seen:
            q = w.p(r)
            for k in [k for k, v in self.ecc.items() if dist(v[:2], q) < 0.05]:
                del self.ecc[k]
            self.ecc[(round(q[0], 2), round(q[1], 2))] = (q[0], q[1], t)
        if seen and self.ecc_gone_t is not None:
            self.note(f"its Command Center stands again @({w.x[seen[0]]:.2f},{w.y[seen[0]]:.2f}): it can make Dozers; the hunt goes on at "
                      f"the normal priority")
            self.ecc_gone_t = None
        for k, v in list(self.ecc.items()):
            if self.in_view(w, v[:2]) and not any(dist(w.p(r), v[:2]) < 0.05 for r in seen):
                del self.ecc[k]
                self.note(f"its Command Center @({v[0]:.2f},{v[1]:.2f}) is gone (sold or destroyed): its spot is in view, nothing there")
        if not self.ecc and self.ecc_gone_t is None:
            self.ecc_gone_t = t
            self.mark("enemy_cc_gone", w, "every Command Center of it is gone: it cannot make Dozers; the hunt takes more risk, half the wait")

    def known_dozers(self, w):
        return [(k, (v[0], v[1])) for k, v in self.edz.items() if w.t - v[2] <= SEEN_S]

    def leads(self, w):
        """where a Dozer is likely: its buildings going up, then where one was seen within LEAD_S (newest first)"""
        out = [(s[0], s[1]) for s in self.sites]
        out += [(v[0], v[1]) for v in sorted(self.edz.values(), key=lambda v: -v[2])]
        return out

    def aa_units(self, w):
        """the bot's things that can shoot at the Chinook: (row, reach in map units, weight)"""
        if self._aa is not None and self._aa[0] == w.t:
            return self._aa[1]
        ents = w.obs.entities
        out = []
        for r in w.enemy_known:
            nm = NAMES[w.tm[r]]
            if w.ghost[r] and not w.struct[r]:
                continue                                     # a unit out of view: where it was is not where it is
            patriot = w.struct[r] and "Patriot" in nm
            can_air = bool(int(ents[r, O.E("antimask")]) & 0x01)
            riders = float(w.contained[r]) if "Humvee" in nm else 0.0      # MDs fire from a Humvee; its own gun cannot hit aircraft
            if not (patriot or can_air or riders > 0):
                continue
            rad, wt = next(((rad, wt) for key, rad, wt in AA_KIND if key in nm), AA_DEFAULT)
            if "Humvee" in nm:
                wt = (1.0 if can_air else 0.0) + 0.5 * riders
            out.append((r, w.wu(rad), wt))
        self._aa = (w.t, out)
        return out

    def aa_at(self, w, q, extra=0.0):
        score, kinds = 0.0, set()
        for r, rad, wt in self.aa_units(w):
            if w.d(r, q) < rad + extra:
                score += wt
                kinds.add(short(w.tm[r]))
        return score, sorted(kinds)

    def risk(self):
        return self.lv["risk"] + (1.0 if self.ecc_gone_t is not None else 0.0)

    def defended(self, w, q):
        return any(any(key in NAMES[w.tm[r]] for key, rad in GROUND_DEF) and w.d(r, q) < w.wu(300.0) for r in w.estruct)

    def army_near(self, w, q, rad=0.06):
        return sum(COSTS[w.tm[r]] for r in w.enemy if not w.struct[r] and (w.veh[r] or w.inf[r] or w.air[r]) and w.tm[r] != DOZER
                   and "Drone" not in NAMES[w.tm[r]] and w.d(r, q) < rad)

    def team_value(self, w, team):
        v = 0.0
        for k in team:
            r = w.row.get(k)
            if r is not None:
                v += COSTS[w.tm[r]] + (COST[MD] * float(w.contained[r]) if w.tm[r] == HUMVEE else 0.0)
        return v

    def route(self, w, a, b):
        """straight, or round one of the two flank corners: the least exposure to its known anti-air, then the shortest"""
        f1 = clip01((self.home[0], self.es[1]), 0.06)
        f2 = clip01((self.es[0], self.home[1]), 0.06)
        best = None
        for path in ([b], [f1, b], [f2, b]):
            at, length, expo = a, 0.0, 0.0
            for nx in path:
                seg = dist(at, nx)
                n = max(1, int(seg / 0.02))
                for i in range(1, n + 1):
                    q = (at[0] + (nx[0] - at[0]) * i / n, at[1] + (nx[1] - at[1]) * i / n)
                    expo += self.aa_at(w, q)[0] * seg / n
                length += seg
                at = nx
            cost = expo + 0.5 * length
            if best is None or cost < best[0] - 1e-9:
                best = (cost, path, expo)
        return list(best[1])

    def drop_point(self, w, q):
        """(addition 9) beside the Dozer, DROP_OFF away, on passable ground on the side its anti-air reaches least (ties: our side)"""
        pas = w.obs.planes[S.PLANE_NAMES.index("passable")]
        g = pas.shape[0]
        a0 = math.atan2(self.home[1] - q[1], self.home[0] - q[0])
        best = None
        for k in range(8):
            a = a0 + k * math.pi / 4
            p = clip01((q[0] + DROP_OFF * math.cos(a), q[1] + DROP_OFF * math.sin(a)))
            ok = pas[min(g - 1, max(0, int(p[1] * g))), min(g - 1, max(0, int(p[0] * g)))] > 0
            cost = self.aa_at(w, p)[0] + (0.0 if ok else 50.0) + 0.05 * min(k, 8 - k)
            if best is None or cost < best[0]:
                best = (cost, p)
        return best[1]

    def pick_dozer(self, w, sq, frm, tv):
        """(addition 1, 3) the nearest Dozer no other squad has, whose drop point no anti-air over the risk, no defence and no army
        bigger than the team's reaches: (id, where, drop) or (None, why each was refused)"""
        others = {s["tgt"] for s in self.squads.values() if s is not sq and s["tgt"] is not None}
        ok, why = [], {}
        lim = max(1200.0, 1.3 * tv)
        for k, q in self.known_dozers(w):
            if k in others:
                continue
            drop = self.drop_point(w, q)
            sc, kinds = self.aa_at(w, drop)
            if sc >= self.risk():
                why[k] = "anti-air (" + ", ".join(kinds) + ")"
            elif self.defended(w, drop):
                why[k] = "defences"
            elif self.army_near(w, q) > lim:
                why[k] = f"its army (${self.army_near(w, q):.0f})"
            else:
                ok.append((k, q, drop))
        if not ok:
            return None, None, why
        k, q, drop = min(ok, key=lambda c: dist(c[1], frm))
        return k, q, drop

    # ---------------------------------------------------------------- the hunt
    def mission(self, w):
        if self.home is None:
            return
        self.scout(w)
        chs = np.flatnonzero((w.rel == 0) & (w.tm == CHINOOK)).tolist()
        alive = {w.ids[r] for r in chs}
        for cid in [c for c in self.squads if c not in alive]:
            sq = self.squads[cid]
            self.note(f"HUNT {sq['i']}: the Chinook is lost ({sq['step']}): the next one is bought at the Supply Center (the first $1200)")
            self.finish(w, sq, "Chinook lost")
        for sq in list(self.squads.values()):
            ch = w.row[sq["ch"]]
            sq["team"] = [k for k in sq["team"] if k in w.row]
            if not sq["team"] and sq["step"] not in ("home",):
                self.go_home(w, sq, "the team is dead")
            getattr(self, "step_" + sq["step"])(w, sq, ch, sq["team"])
            if sq["ch"] in self.squads:                      # after the step: no other behaviour takes them this decision
                self.claimed.add(sq["ch"])
                self.claimed.update(sq["team"])
        self.raid(w)
        taken = {k for s in self.squads.values() for k in s["team"]} | set(self.raiders)
        self.ch_owed = self.chinook_owed(w, chs)
        self.pool_upkeep(w)
        order = sorted(w.ids[r] for r in chs)
        for r in chs:
            cid = w.ids[r]
            spot = 1 if order.index(cid) == 0 else 3         # (a 2nd Chinook only from a rebuilt Supply Center) the pool waits at spot 2
            if cid in self.squads or cid in self.claimed:
                continue
            if w.enemy_half(r) or w.hp[r] < 0.6 or w.t < self.next_go.get(cid, 0.0) or not self.may_go(w):
                self.park(w, r, spot)
                continue
            mode, team = self.pick_team(w, taken)
            if mode is None:
                self.park(w, r, spot)
                continue
            k, q, why = self.pick_dozer(w, None, w.p(r), self.team_value(w, team))
            if k is None and why:                            # every Dozer it has is covered: no trip to turn back at once
                self.park(w, r, spot)
                if self.due("covered_note", 30.0):
                    self.last["covered_note"] = w.t
                    self.note("HUNT: every Dozer it has is covered (" + ", ".join(sorted(set(why.values()))) + "): the next trip waits for one "
                              "in the open")
                continue
            self.launch(w, r, mode, team)
            taken |= set(team)
        self.chinook_upkeep(w)
        if self.due("hunt_status", 15.0):
            self.last["hunt_status"] = w.t
            out = ", ".join(f"{s['i']} {s['mode']} {s['step']}" for s in self.squads.values()) or "none"
            full = sum(1 for k in self.pool if int(w.contained[w.row[k]]) >= self.lv["mds_per_hum"])
            self.note(f"hunt: trips out: {out}; Chinooks {len(chs)}{' (one owed)' if self.ch_owed else ''}; pool {len(self.pool)} Humvees "
                      f"({full} with their MDs); its Dozers known {len(self.known_dozers(w))} (leads {len(self.leads(w))}); "
                      f"killed {self.dz_kills}; saving ${self.reserve:.0f}{' for ' + self.reserve_for if self.reserve_for else ''}")

    def may_go(self, w):
        """a trip goes when a Dozer is known or likely somewhere, or blind if no trip has ended yet; after a trip that found nothing,
        only once one is seen (the scans keep looking)"""
        if self.require_sell:
            return self.ecc_gone_t is not None               # v1's gate: the hunt starts only once its Command Center is seen gone
        if self.ecc_gone_t is not None or self.known_dozers(w):
            return True
        if not self.hunts:
            return True
        return self.last_found and bool(self.leads(w))

    def pick_team(self, w, taken):
        """(v2.1: "after the first drop, it should be dropping Humvees with two missile defenders") the opening's trip: its 2
        MDs, only while no drop has been made and no Humvee is in the pool. After that, Humvee trips only: the pool's Humvees with their
        MDs aboard (2; 1 once it has waited HUM_WAIT_S for the 2nd), and 2 spare MDs in the Chinook's 2 free slots (addition 7)"""
        need = self.lv["mds_per_hum"]
        free = lambda r: w.ids[r] not in self.claimed and w.ids[r] not in taken and not w.enemy_half(r) and w.hp[r] >= 0.5
        pool = [w.row[k] for k in self.pool if k in w.row]
        full = [r for r in pool if free(r) and int(w.contained[r]) >= need]
        boarding = {k for k, v in self.job.items() if isinstance(v[0], tuple) and v[0][0] == "board" and v[0][1] in self.pool and w.t - v[1] < 20.0}
        mds = sorted([r for r in w.mds if free(r) and w.ids[r] not in boarding], key=lambda r: w.d(r, self.home))
        waiting = sum(max(0, need - int(w.contained[r])) for r in pool if r not in full)
        if len(full) >= 2 or (full and self.one_ready_t is not None and w.t - self.one_ready_t >= self.jit("hum_wait_s", HUM_WAIT_S)):
            extra = mds[:2] if len(mds) - waiting >= 2 else []
            return "humvee", [w.ids[r] for r in full[:2] + extra]
        if not (self.drops["md"] or self.drops["humvee"]) and not pool and len(mds) >= 2:
            return "md", [w.ids[r] for r in mds[:2]]
        return None, None

    def hunt_on(self):
        return not self.require_sell or self.ecc_gone_t is not None

    def pool_upkeep(self, w):
        """(v2.1) the hunt pool: while the hunt is on, the first POOL_N Humvees at home wait by the Chinook (home spot 2), out of the army
        (army() skips them), and board() fills them first; they fight only the bot's units that come within POOL_DEF of their spot"""
        if not self.hunt_on():
            self.pool, self.one_ready_t = [], None
            return
        taken = {k for s in self.squads.values() for k in s["team"]}
        ok = lambda r: r is not None and not w.inside[r] and w.ids[r] not in taken and not w.enemy_half(r) and w.hp[r] >= 0.5
        self.pool = [k for k in self.pool if ok(w.row.get(k))]
        q = self.home_spot(2)
        if len(self.pool) < POOL_N:
            cand = sorted([r for r in self.mine(w, HUMVEE) if ok(r) and w.ids[r] not in self.pool], key=lambda r: (-int(w.contained[r]), w.d(r, q)))
            for r in cand[:POOL_N - len(self.pool)]:
                self.pool.append(w.ids[r])
                self.note(f"hunt pool: a Humvee ({int(w.contained[r])} MDs aboard) waits by the Chinook for the next trip ({len(self.pool)} of {POOL_N})")
        full = [k for k in self.pool if int(w.contained[w.row[k]]) >= self.lv["mds_per_hum"]]
        self.one_ready_t = (self.one_ready_t if self.one_ready_t is not None else w.t) if full else None
        threat = [e for e in self.threats(w) if w.d(e, q) < POOL_DEF]
        for k in self.pool:
            r = w.row[k]
            if threat:
                tgt = min(threat, key=lambda e: w.d(r, w.p(e)))
                if w.ok("attack_object", r, tgt):
                    self.unit_job(2, k, ("pooldef", w.ids[tgt]), B.Order("attack_object", [r], target_kind="entity", target_row=tgt), w.idle[r], gap=2.0,
                                  note="hunt pool: its Humvees fight the bot's units at the Chinook")
                continue
            if w.d(r, q) > 0.05:
                self.unit_job(6, k, ("pool", (round(q[0], 2), round(q[1], 2))), B.Order("move", [r], target_kind="point", x=q[0], y=q[1]),
                              w.idle[r], gap=6.0)

    def home_spot(self, i):
        q0 = self.M.p(O.LOAD_AT)                             # his Chinook's pickup spot by the Supply Center
        u = unit((self.home[0] - self.es[0], self.home[1] - self.es[1]))
        k = (i - 1) % 3
        return clip01((q0[0] + 0.03 * k * u[0], q0[1] + 0.03 * k * u[1]))

    def park(self, w, ch, i):
        """a Chinook with no trip waits at home, each at its own spot (it is a supply Chinook and would wander off to gather)"""
        q = self.home_spot(i)
        if w.d(ch, q) > 0.05:
            self.unit_job(7, w.ids[ch], ("park", (round(q[0], 2), round(q[1], 2))), B.Order("move", [ch], target_kind="point", x=q[0], y=q[1]),
                          w.idle[ch], gap=6.0)

    def launch(self, w, ch, mode, team):
        self.n_trips += 1
        i = self.n_trips
        cid = w.ids[ch]
        self.squads[cid] = sq = {"i": i, "ch": cid, "mode": mode, "team": list(team), "step": "load", "since": w.t, "t0": w.t, "tgt": None,
                                 "tq": None, "drop": None, "route": [], "kills": 0, "look": None, "look_q": None, "abort": False,
                                 "found": False, "why": None}
        self.event("hunt1")
        n_h = sum(1 for k in team if w.tm[w.row[k]] == HUMVEE)
        what = "the 2 MDs" if mode == "md" else f"{n_h} Humvee{'s' if n_h > 1 else ''} with {self.lv['mds_per_hum']} MDs aboard" + \
               (f" and {len(team) - n_h} MDs" if len(team) > n_h else "")
        known = len(self.known_dozers(w))
        self.note(f"HUNT {i}: {what} board Chinook {i} (its Dozers known: {known}"
                  + ("; its Command Center is gone: priority" if self.ecc_gone_t is not None else "") + ")")
        self.claimed.add(cid)
        self.claimed.update(team)
        self.step_load(w, sq, ch, sq["team"])

    def step_load(self, w, sq, ch, team):
        outside = [w.row[k] for k in team if not w.inside[w.row[k]]]
        if not outside:
            sq["step"], sq["since"] = "fly", w.t
            self.note(f"HUNT {sq['i']}: loaded ({len(team)} aboard): the Chinook leaves")
            return
        self.want(1, B.Order("enter", outside, target_kind="entity", target_row=ch), None, key=("hunt_enter", sq["i"]), gap=3.0,
                  jobs={w.ids[r]: ("board", w.ids[ch]) for r in outside})
        if w.t - sq["since"] > 40.0:
            inside = [k for k in team if w.inside[w.row[k]]]
            if inside:
                sq["team"] = inside
                sq["step"], sq["since"] = "fly", w.t
                self.note(f"HUNT {sq['i']}: {len(outside)} did not board in 40 s: the Chinook leaves with {len(inside)}")
            else:
                self.finish(w, sq, "the team did not board the Chinook")

    def fly_to(self, w, sq, ch, q, tag):
        """along the route to q (addition 2); True when there"""
        if not sq["route"] or dist(sq["route"][-1], q) > 0.03:
            sq["route"] = self.route(w, w.p(ch), q)
            if len(sq["route"]) > 1:
                f = sq["route"][0]
                self.note(f"HUNT {sq['i']}: round the flank @({f[0]:.2f},{f[1]:.2f}) (less anti-air on the way)")
        while len(sq["route"]) > 1 and w.d(ch, sq["route"][0]) < 0.04:
            sq["route"].pop(0)
        tgt = sq["route"][0]
        last = len(sq["route"]) == 1
        if last and (w.d(ch, tgt) <= 0.018 or (w.idle[ch] and w.d(ch, tgt) <= 0.04)):
            return True
        self.unit_job(0, w.ids[ch], (tag, sq["i"], round(tgt[0], 3), round(tgt[1], 3)),
                      B.Order("move", [ch], target_kind="point", x=tgt[0], y=tgt[1]), w.idle[ch], gap=2.0)
        return False

    def step_fly(self, w, sq, ch, team):
        """to the next Dozer; none known: look (addition 6); anti-air or a hit Chinook on the way: home (addition 3)"""
        p = w.p(ch)
        sc, kinds = self.aa_at(w, p)
        if sc >= self.risk() or w.hp[ch] < 0.5:
            self.go_home(w, sq, f"anti-air near the Chinook ({', '.join(kinds)}; {sc:.1f} of {self.risk():.0f})" if sc >= self.risk()
                         else f"the Chinook is hit ({w.hp[ch]:.0%} left)")
            return
        k, q, drop = self.pick_dozer(w, sq, p, self.team_value(w, team))
        if k is None:
            why = drop
            if why:
                self.go_home(w, sq, "every Dozer it has is covered: " + ", ".join(sorted(set(why.values()))))
                return
            leads = [c for c in self.leads(w) if not self.in_view(w, c)]
            look = leads[0] if leads else (self.es[0] + 0.12 * (self.home[0] - self.es[0]), self.es[1] + 0.12 * (self.home[1] - self.es[1]))
            if sq["look_q"] is None or dist(sq["look_q"], look) > 0.03:
                sq["look_q"], sq["look"] = look, None
                self.note(f"HUNT {sq['i']}: no Dozer known: the Chinook looks @({look[0]:.3f},{look[1]:.3f})"
                          + (" (its building going up / where one was seen)" if leads else " (the edge of its base)"))
            if self.fly_to(w, sq, ch, look, "hlook"):
                sq["look"] = sq["look"] or w.t
                if w.t - sq["look"] > LOOK_S:
                    self.go_home(w, sq, "no Dozer seen")
            return
        sq["found"] = True
        if sq["tgt"] != k:
            sq["tgt"], sq["drop"], sq["look_q"] = k, drop, None
            sq["route"] = []
            self.note(f"HUNT {sq['i']}: to the Dozer @({q[0]:.3f},{q[1]:.3f}), the drop @({drop[0]:.3f},{drop[1]:.3f})")
        elif dist(sq["drop"], drop) > 0.03:
            sq["drop"] = drop
        if self.fly_to(w, sq, ch, sq["drop"], "hfly"):
            sq["step"], sq["since"] = "drop", w.t

    def step_drop(self, w, sq, ch, team):
        """(v2.2, the player, 9 Nov: "whenever it drops, it immediately leaves the units there and comes back into the base ready to pick up
        the other next units") the team out: it hunts on the ground (raid()), the Chinook flies home at once; it never hovers over the
        team (the 3 Chinooks of the 12:05 game were shot there within 6 s of their drops)"""
        if all(not w.inside[w.row[k]] for k in team):
            self.drops[sq["mode"]] += 1
            self.event("hunt_drop1")
            self.mark(f"{sq['mode']}_drop1", w, f"HUNT {sq['i']}: the first {'MD' if sq['mode'] == 'md' else 'Humvee'} drop is down")
            for k in team:
                self.raiders[k] = sq["tgt"]
            self.note(f"HUNT {sq['i']}: dropped ({len(team)}): they hunt its Dozers on the ground; the Chinook goes home at once")
            sq["team"], sq["dropped"] = [], True
            self.go_home(w, sq, "dropped")
            return
        self.want(0, B.Order("evacuate", [ch]), f"HUNT {sq['i']}: drop @({w.x[ch]:.3f},{w.y[ch]:.3f})" if w.t - sq["since"] < 0.2 else None,
                  key=("hunt_evac", sq["i"]), gap=1.5)
        if w.t - sq["since"] > (15.0 if sq["mode"] == "md" else 25.0):
            self.go_home(w, sq, "the drop did not happen")

    def raid(self, w):
        """(v2.2) the dropped teams, on the ground in its base: his "laser lock it, kill it" on the nearest Dozer known within RAID_R
        (MDs lock it, Humvees attack it, the MDs aboard fire); with none, the bot's nearest unit, then building, in reach; then the next
        Dozer it is likely at (leads); they never walk home. A Dozer gone from the view next to a raider = dead."""
        self.raiders = {k: v for k, v in self.raiders.items() if k in w.row and not w.inside[w.row[k]]}
        rows = [w.row[k] for k in self.raiders]
        for did, q in list(self.raid_tq.items()):
            r = w.row.get(did)
            if r is None or w.ghost[r]:
                if any(w.d(x, q) < 0.06 for x in rows):
                    self.dz_kills += 1
                    self.mark(f"dozer_kill{self.dz_kills}", w, f"HUNT: its Dozer is dead ({self.dz_kills} so far)")
                    self.edz.pop(did, None)
                del self.raid_tq[did]
        if not rows:
            return
        dzs = [r for r in w.enemy if w.tm[r] == DOZER]
        foes = [r for r in w.enemy if not w.struct[r] and (w.veh[r] or w.inf[r]) and w.tm[r] != DOZER and "Drone" not in NAMES[w.tm[r]]]
        blds = [r for r in w.enemy if w.struct[r] and w.tm[r] != O.DERRICK]
        leads = self.leads(w)
        for k in list(self.raiders):
            r = w.row[k]
            me = w.p(r)
            dz = [d for d in dzs if w.d(d, me) < RAID_R]
            if dz:
                d = min(dz, key=lambda x: w.d(x, me))
                self.raid_tq[w.ids[d]] = w.p(d)
                if w.tm[r] == MD:
                    if self.lock(0, w, r, d, ("raid", w.ids[d]), 1.0, "HUNT: laser lock on its Dozer"):
                        continue
                elif w.ok("attack_object", r, d):
                    self.unit_job(0, k, ("raid", w.ids[d]), B.Order("attack_object", [r], target_kind="entity", target_row=d), w.idle[r], gap=1.5,
                                  note="HUNT: a dropped Humvee attacks its Dozer")
                    continue
            near = [e for e in foes if w.d(e, me) < 0.10] or [b for b in blds if w.d(b, me) < 0.12]
            if near:
                e = min(near, key=lambda x: w.d(x, me))
                if w.tm[r] == MD and w.veh[e]:
                    # (the player's Flashbang game of 9 Nov 16:20: MDs baited away by a Humvee and killed) a vehicle: the lock from where the
                    # MD stands, never a chase after it; its Dozers stay the hunt
                    if self.lock(1, w, r, e, ("raidv", w.ids[e]), 1.0, chase=False):
                        continue
                elif w.ok("attack_object", r, e):
                    self.unit_job(1, k, ("raide", w.ids[e]), B.Order("attack_object", [r], target_kind="entity", target_row=e), w.idle[r], gap=2.0)
                    continue
            nxt = min(leads, key=lambda q: dist(q, me)) if leads else None
            if nxt is not None and dist(nxt, me) > 0.03:
                self.unit_job(3, k, ("raidgo", (round(nxt[0], 2), round(nxt[1], 2))), B.Order("attack_move", [r], target_kind="point", x=nxt[0], y=nxt[1]),
                              w.idle[r], gap=4.0)
                continue
            self.claimed.add(k)

    def go_home(self, w, sq, why):
        if sq["step"] != "home":
            self.note(f"HUNT {sq['i']}: home ({why})")
        sq["step"], sq["since"], sq["why"], sq["route"] = "home", w.t, why, []

    def step_home(self, w, sq, ch, team):
        q = self.home_spot(1)                                # (v2.1) one Chinook: its own spot; spot 2 is the pool's
        if not self.fly_to(w, sq, ch, q, "hhome") and w.d(ch, q) > 0.05:
            return
        if any(w.inside[w.row[k]] for k in team) and w.t - sq["since"] < 90.0:
            self.want(0, B.Order("evacuate", [ch]), None, key=("hunt_evac_home", sq["i"]), gap=2.0)
            return
        self.finish(w, sq, sq.get("why") or "home")

    def finish(self, w, sq, how):
        self.hunts.append((round(sq["t0"], 1), sq["mode"], sq["kills"], how, sq["i"]))
        self.note(f"HUNT {sq['i']} over after {w.t - sq['t0']:.0f} s ({how})")
        self.last_found = sq["found"]
        # (v2.2) a trip that dropped its team: the Chinook is ready for the next one at once; a trip that turned back waits its cooldown
        cool = 0.0 if sq.get("dropped") else self.lv["cooldown"] * (0.5 if self.ecc_gone_t is not None else 1.0)
        self.next_go[sq["ch"]] = w.t + cool
        self.squads.pop(sq["ch"], None)

    def chinook_owed(self, w, chs):
        """(v2.1: "it should only make a Chinook when the other one has died") one Chinook at a time, every level: a new one is
        due when none is alive or queued and no Supply Center stood up in the last CH_FREE_S s (its free Chinook comes then; v2 bought a
        2nd at 0:37 in the 12:05 game, the moment the Supply Center stood)"""
        scs = self.mine(w, SC, True)
        for r in scs:
            self.sc_up.setdefault(w.ids[r], w.t)
        if chs or not scs or any(k == 1 and i == CHINOOK for sc in scs for k, i in w.queue_at(sc)):
            return False
        return all(w.t - self.sc_up[w.ids[r]] >= CH_FREE_S for r in scs)

    def chinook_upkeep(self, w):
        """his "if we lose a Chinook, we just create a new Chinook": the Chinook owed is the first claim on the money (power() and camp()
        see the money less its $1200 until it is queued)"""
        if self.ch_owed and w.money >= CHINOOK_COST:
            self.want(1, B.Order("queue_unit", [self.mine(w, SC, True)[0]], tmpl=CHINOOK), "queue a Chinook (Supply Center): the last one died",
                      key="chinook", gap=5.0, then=lambda: self.mark("chinook_q", w))
        elif self.ch_owed and self.due("chinook_owed_note", 30.0):
            self.last["chinook_owed_note"] = w.t
            self.note(f"a Chinook is owed: the money (${w.money:.0f}) is saved for it first")

    def power(self, w):
        """the super weapon bot's power upkeep, on the money less the Chinook owed (v2.1)"""
        owed = CHINOOK_COST if self.ch_owed else 0.0
        w.money -= owed
        try:
            super().power(w)
        finally:
            w.money += owed

    # ---------------------------------------------------------------- spending: units whenever there is money, the plan, floating
    def plan(self, w, n_h, floating):
        """the next building: (key, template, spot, facing, prio) or None. In order: a lost Supply Center or Command Center rebuilt;
        the Strategy Center (once a Humvee is out, or 2:30); his Fire Base; at the top level the 2nd Barracks and War Factory; his 2nd
        Fire Base; the level's drop zones; when money floats a War Factory more (up to wf_max), then Fire Bases."""
        lv, done = self.lv, self.done
        wfs = self.mine(w, WF, True)
        if "sc" in done and not self.mine(w, SC):
            key = next(f"sc_re{k}" for k in range(1, 99) if f"sc_re{k}" not in done)
            q, a = self.sk("sc")
            return key, SC, q, a, 1
        if not w.cc and self.ev.get("pp_done") is not None:
            key = next(f"cc_re{k}" for k in range(1, 99) if f"cc_re{k}" not in done)
            return key, CC, self.home, self.cc_angle or 0.0, 2
        if "wf" in done and not self.mine(w, WF) and self.built_any(w, SC):
            key = next(f"wf_re{k}" for k in range(1, 99) if f"wf_re{k}" not in done)
            q, a = self.sk("wf")
            return key, WF, q, a, 1
        if not wfs:
            return None
        if "strat" not in done:
            if n_h < 1 and w.t < 150.0:
                return None
            q, a = self.sk("strat")
            if ("strat", round(q[0], 3), round(q[1], 3)) in self.spots_failed and self.nearest_legal(w, STRAT, q, a, 0.04) is None:
                q, _ = self.sk("strat_alt")
            return "strat", STRAT, q, a, 2
        if "fb1" not in done:
            q, a = self.sk("fb1")
            return "fb1", FIREBASE, q, a, 3
        for key, tmpl, first, want in (("rax2", RAX, self.mine(w, RAX, True), lv["rax"] >= 2), ("wf2", WF, wfs, lv["wf"] >= 2)):
            if want and key not in done and first and (key != "wf2" or self.built_any(w, SC)):
                q, a = self.beside(w, key, tmpl, first[0])
                if q is not None:
                    return key, tmpl, q, a, 4
        if lv["fb"] >= 2 and "fb2" not in done:
            q, a = self.sk("fb2")
            return "fb2", FIREBASE, q, a, 4
        if self.built_any(w, STRAT):
            for k in range(1, lv["sdz"] + 1):
                key = "sdz" if k == 1 else f"sdz{k}"
                if key not in done:
                    q = self.K.p(SDZ_SPOTS[k - 1])
                    return key, SDZ, q, math.degrees(math.atan2(self.home[1] - q[1], self.home[0] - q[0])), 5
        if floating:
            item = None
            n_wf = len(wfs) + len(self.mine(w, WF, False))
            if n_wf < lv["wf_max"] and self.built_any(w, SC):
                key = next(f"wfx{k}" for k in range(1, 99) if f"wfx{k}" not in done)
                q, a = self.beside(w, key, WF, wfs[-1])
                if q is not None:
                    item = (key, WF, q, a, 5)
            n_x = sum(1 for k in done if isinstance(k, str) and k.startswith("fbx"))
            if item is None and n_x < len(SK_EXTRA_FB):
                (x, y), a = SK_EXTRA_FB[n_x]
                item = (f"fbx{n_x + 1}", FIREBASE, self.K.p((x, y)), self.K.a(a), 6)
            if item is not None and self.due("float_note", 30.0):
                self.last["float_note"] = w.t
                self.note(f"money floats (${w.money:.0f} over the saving, every factory busy for {FLOAT_S:.0f} s): next {short(item[1])} {item[0]}")
            return item
        return None

    def beside(self, w, key, tmpl, first_row):
        """the nearest spot beside a building of ours the placement test passes, with that building's facing (kept per key)"""
        if key not in self.spot2:
            a0 = self.sk("wf" if tmpl == WF else "rax")[1]
            self.spot2[key] = (self.nearest_legal(w, tmpl, w.p(first_row), a0, 0.10), a0)
        return self.spot2[key]

    def camp(self, w):
        """The money ("this level is not using up all its money"): every War Factory makes Humvees, every Barracks the MDs for
        them, whenever the money is there; saved only for the plan's next building while a Dozer is free to build it; floating money
        buys production (plan)."""
        t = w.t
        money = w.money - (CHINOOK_COST if self.ch_owed else 0.0)       # (v2.1) the Chinook owed comes first
        lv = self.lv
        threat = self.threats(w)
        wfs, raxes = self.mine(w, WF, True), self.mine(w, RAX, True)
        hum_all = np.flatnonzero((w.rel == 0) & (w.tm == HUMVEE)).tolist()
        q_h = sum(1 for wf in wfs for k, i in w.queue_at(wf) if k == 1 and i == HUMVEE)
        n_h = len(hum_all) + q_h
        free_dz = self.free_dozer(w) is not None
        # (v2.1) power short: its fix (power(): Control Rods on a plant without them, else a new plant) comes before the plan and units (the
        # 12:05 game: the Power Plant died at 3:55 and power stood 0/2 to the end, every $300-700 went to units, $800 never stood)
        made, used = self.projected_power(w)
        rods_free = [r for r in self.mine(w, O.PP, True) if w.ids[r] not in self.rods_on and not w.queue_at(r)]
        pw_res = float(COST["rods"] if rods_free else COST[O.PP]) if self.armed() and used > made and not self.mine(w, O.PP, False) \
            and (rods_free or free_dz) else 0.0
        money -= pw_res
        nxt = self.plan(w, n_h, False)
        saving = float(COST.get(nxt[1], 0)) if nxt and free_dz and not threat else 0.0
        busy = bool(wfs or raxes) and all(w.queue_at(f) for f in wfs + raxes)
        if money - saving >= FLOAT_MONEY and (busy or n_h >= lv["hum_cap"]):
            self.float_since = self.float_since if self.float_since is not None else t
        else:
            self.float_since = None
        if nxt is None and self.float_since is not None and t - self.float_since >= FLOAT_S:
            nxt = self.plan(w, n_h, True)                     # the plan is done and money floats: production (then Fire Bases)
        self.reserve = float(COST.get(nxt[1], 0)) if nxt and free_dz and not threat else 0.0
        self.reserve_for = nxt[0] if nxt and self.reserve else None
        if nxt:
            key, tmpl, q, a, prio = nxt
            self.build(w, key, tmpl, q, a, gate=money >= COST.get(tmpl, 0), prio=prio)
        self.reserve += pw_res + (CHINOOK_COST if self.ch_owed else 0.0)
        self.reserve_for = ", ".join(x for x in ("a Chinook" if self.ch_owed else "", "power" if pw_res else "", self.reserve_for or "") if x) or None
        self.sinks = sum(1 for k in self.done if isinstance(k, str) and k.startswith(("wfx", "fbx")))
        spare = w.money - self.reserve
        # the 3rd Dozer at the top level (addition 8), from our Command Center once the Strategy Center is placed; before it, a new one
        # when none is left (v2.1)
        ccs = [r for r in w.cc if w.built[r]]
        if ccs and ("strat" in self.done or not w.dozers_all) and len(w.dozers_all) < lv["dozers"] \
                and not any(k == 1 and i == DOZER for k, i in w.queue_at(ccs[0])) and spare >= COST[DOZER]:
            self.want(5, B.Order("queue_unit", [ccs[0]], tmpl=DOZER), f"queue Dozer {len(w.dozers_all) + 1} (the plan builds in parallel)",
                      key="dozer_more", gap=5.0)
            spare -= COST[DOZER]
        for wf in wfs:
            if not w.queue_at(wf) and n_h < lv["hum_cap"] and spare >= COST[HUMVEE]:
                self.want(3 if threat else 5, B.Order("queue_unit", [wf], tmpl=HUMVEE), f"queue a Humvee ({n_h} out)", key=("hum", w.ids[wf]),
                          gap=1.0, then=lambda: self.mark("units1", w))
                spare -= COST[HUMVEE]
                n_h += 1
        md_all = len(w.mds_all)
        q_mds = [sum(1 for k, i in w.queue_at(rx) if k == 1 and i == MD) for rx in raxes]
        q_all = sum(q_mds)
        want_md = lv["mds_per_hum"] * n_h + 2                 # 2 MDs for each Humvee (out or coming), 2 for the Chinook's spare slots
        for rx, q_m in zip(raxes, q_mds):
            if "r3" in self.done and md_all + q_all < want_md and q_m < 2 and spare >= COST[MD]:
                self.want(4 if threat else 5, B.Order("queue_unit", [rx], tmpl=MD), f"queue an MD for a Humvee ({md_all}/{want_md})",
                          key=("md_more", w.ids[rx]), gap=1.0)
                q_all += 1
                spare -= COST[MD]
        self.board(w)
        if self.due("money_log", 5.0):
            self.last["money_log"] = t
            self.money_log.append((round(t, 1), round(money), round(self.reserve)))

    def board(self, w):
        """MDs board the Humvees at home, mds_per_hum each; each MD gets the order once and again only if it stands idle"""
        room_of = self.lv["mds_per_hum"]
        free_md = [r for r in w.mds if w.ids[r] not in self.claimed and not w.enemy_half(r)]
        for h in sorted(self.mine(w, HUMVEE), key=lambda h: w.ids[h] not in self.pool):        # (v2.1) the hunt pool's first
            hid = w.ids[h]
            if hid in self.claimed:
                continue
            room = room_of - int(w.contained[h])
            coming = [r for r in free_md if self.job.get(w.ids[r], (None,))[0] == ("board", hid)]
            if room <= 0 or w.enemy_half(h) or not free_md:
                continue
            grp = coming[:room] + sorted([r for r in free_md if r not in coming], key=lambda r: w.d(r, w.p(h)))[:max(0, room - len(coming))]
            free_md = [r for r in free_md if r not in grp]
            for r in grp:
                self.unit_job(4, w.ids[r], ("board", hid), B.Order("enter", [r], target_kind="entity", target_row=h), w.idle[r], gap=6.0)
            self.claimed.add(hid)

    # ---------------------------------------------------------------- scanning its base ("not just the same spot")
    def scan_point(self, w, gap=50.0, avoid=()):
        """where to look next: where a Dozer was last seen or its building is going up (not in view now), then its Command Center's
        spot(s) unseen for 90 s, then in turn around its base and its oils; never a spot looked at in the last `gap` s"""
        t = w.t
        recent = [q for tt, q, _ in self.scan_hist if t - tt < gap] + list(avoid)
        fresh = lambda q: not any(dist(q, p) < 0.06 for p in recent) and not self.in_view(w, q)
        for q in self.leads(w):
            if fresh(q):
                return clip01(q), "where its Dozer was / its building goes up"
        for v in self.ecc.values():
            if t - v[2] > 90.0 and fresh(v[:2]):
                return clip01(v[:2]), "its Command Center's spot (still there? sold?)"
        es, oc = self.es, self.oil_centre or self.es
        base = math.atan2(self.home[1] - es[1], self.home[0] - es[0])
        ring = [clip01((es[0] + 0.11 * math.cos(base + k * math.pi / 3), es[1] + 0.11 * math.sin(base + k * math.pi / 3))) for k in range(6)]
        ring.insert(3, clip01(oc))
        for _ in range(len(ring)):
            q = ring[self.ring_i % len(ring)]
            self.ring_i += 1
            if fresh(q):
                return q, "around its base"
        q = ring[self.ring_i % len(ring)]
        self.ring_i += 1
        return q, "around its base"

    def scans(self, w):
        """the Spy Satellite (every 60 s) and the SpyDrone (every 90 s) over its base, each at the next spot; CIA Intelligence (30 s
        of what its units see, every 5 min) while a trip is out or the army attacks"""
        t = w.t
        ccs = [r for r in w.cc if w.built[r]]
        avoid = []
        if ccs and w.power(P_SAT) >= 0.999 and self.due("sat", 5.0):
            q, why = self.scan_point(w)
            avoid.append(q)
            self.want(3, B.Order("power_at_location", [ccs[0]], target_kind="point", x=q[0], y=q[1], power=P_SAT),
                      f"Spy Satellite over its base @({q[0]:.2f},{q[1]:.2f}): {why}", key="sat", gap=5.0,
                      then=lambda q=q, why=why: (self.scan_hist.append((self.t, q, why)), self.mark("scan_bot1", w)))
        if ccs and "drone_out" in self.done and t - self.done["drone_out"] > 20.0 and w.power(O.P_DRONE) >= 0.999 and self.due("drone_more", 5.0):
            q, why = self.scan_point(w, avoid=avoid)
            self.want(4, B.Order("power_at_location", [ccs[0]], target_kind="point", x=q[0], y=q[1], power=O.P_DRONE),
                      f"a SpyDrone over its base @({q[0]:.2f},{q[1]:.2f}): {why}", key="drone_more", gap=5.0,
                      then=lambda q=q, why=why: (self.scan_hist.append((self.t, q, why)), self.done.__setitem__("drone_out", self.t)))
        strat = self.mine(w, STRAT, True)
        out = bool(self.raiders) or any(s["step"] in ("fly", "drop") for s in self.squads.values())
        if strat and w.power(P_CIA) >= 0.999 and (out or self.phase == "attack"):
            self.want(3, B.Order("power", [strat[0]], power=P_CIA), "CIA Intelligence: 30 s of what its units see (its Dozers, army, Command Center)",
                      key="cia", gap=10.0, then=lambda: self.mark("cia1", w))

    # ---------------------------------------------------------------- the army: camp, answer anything at the base, attack when worth it
    def unit_value(self, w, r):
        return COSTS[w.tm[r]] + (COST[MD] * float(w.contained[r]) if w.tm[r] == HUMVEE else 0.0)

    def army(self, w):
        t = w.t
        v = self.enemy_army_value(w)
        self.army_hi = [(tt, vv) for tt, vv in self.army_hi if t - tt < 150.0] + [(t, v)]
        seen = max(vv for _, vv in self.army_hi)
        sq_ids = {k for s in self.squads.values() for k in s["team"]} | set(self.pool) | set(self.raiders)   # the pool stays home; raiders raid
        rows = [r for r in self.army_rows(w) if w.ids[r] not in sq_ids]
        ours = sum(self.unit_value(w, r) for r in rows)
        threat = self.threats(w)
        if threat:
            self.mark("defend1", w, f"the bot comes: {len(threat)} of its units at our base")
        lv = self.lv
        if self.phase != "attack":
            if not threat and rows and ours >= lv["attack_at"] and ours >= lv["attack_x"] * seen:
                self.n_attacks += 1
                self.attack_v = ours
                self.set_phase("attack")
                self.mark("attack", w)
                self.note(f"ATTACK {self.n_attacks}: our army ${ours:.0f} ({sum(1 for r in rows if w.tm[r] == HUMVEE)} Humvees) v the most "
                          f"of the bot's seen lately ${seen:.0f}: its Dozers first, then its production")
        else:
            cx = (float(np.mean([w.x[r] for r in rows])), float(np.mean([w.y[r] for r in rows]))) if rows else self.home
            near = self.army_near(w, cx, 0.15) + 1500.0 * sum(1 for s in self.enemy_defences(w) if w.d(s, cx) < 0.15)
            if not rows or ours < 0.35 * self.attack_v or near > 1.5 * ours:
                self.set_phase("camp")
                self.note(f"RETREAT: our army ${ours:.0f} of ${self.attack_v:.0f}, the bot's near it ${near:.0f}: back to the front")
        front = self.K.p(SK_FRONT)
        dzs = [(k, v_) for k, v_ in self.edz.items() if t - v_[2] <= 30.0]
        for r in rows:
            uid = w.ids[r]
            if uid in self.claimed:
                continue
            me = w.p(r)
            if threat:
                tgt = min(threat, key=lambda k: w.d(k, me))
                tq = w.p(tgt)
                if w.ok("attack_object", r, tgt) and w.d(r, tq) < 0.12:
                    self.unit_job(2, uid, ("def", w.ids[tgt]), B.Order("attack_object", [r], target_kind="entity", target_row=tgt), w.idle[r], gap=2.0)
                else:
                    self.unit_job(2, uid, ("defm", (round(tq[0], 2), round(tq[1], 2))), B.Order("attack_move", [r], target_kind="point", x=tq[0], y=tq[1]),
                                  w.idle[r], gap=2.0)
                continue
            if self.phase == "attack":
                near_dz = [(k, v_) for k, v_ in dzs if dist(me, v_[:2]) < 0.60]
                if near_dz:
                    k, v_ = min(near_dz, key=lambda kv: dist(me, kv[1][:2]))
                    dr = w.row.get(k)
                    if dr is not None and not w.ghost[dr] and w.d(r, w.p(dr)) < 0.10 and w.ok("attack_object", r, dr):
                        self.unit_job(4, uid, ("hitdz", k), B.Order("attack_object", [r], target_kind="entity", target_row=dr), w.idle[r], gap=2.0)
                    else:
                        self.unit_job(4, uid, ("todz", k), B.Order("attack_move", [r], target_kind="point", x=v_[0], y=v_[1]), w.idle[r], gap=4.0)
                    continue
                cand = [s for s in w.estruct if self.stale.get(w.ids[s], -1.0) < t]
                prod = [s for s in cand if w.tm[s] in PROD]
                b = w.near(prod, me) if prod else w.near(cand, me)
                if b is not None:
                    bq = w.p(b)
                    if w.ghost[b] and w.idle[r] and w.d(r, bq) < 0.05:
                        self.stale[w.ids[b]] = t + 60.0
                        continue
                    if not w.ghost[b] and w.d(r, bq) < 0.10 and w.ok("attack_object", r, b):
                        self.unit_job(5, uid, ("hitb", w.ids[b]), B.Order("attack_object", [r], target_kind="entity", target_row=b), w.idle[r], gap=2.0)
                    else:
                        self.unit_job(5, uid, ("tob", w.ids[b]), B.Order("attack_move", [r], target_kind="point", x=bq[0], y=bq[1]), w.idle[r], gap=4.0)
                    continue
                q = self.sweep_point(w, r)
                if q is not None:
                    self.unit_job(6, uid, ("sweep", q), B.Order("attack_move", [r], target_kind="point", x=q[0], y=q[1]), w.idle[r], gap=4.0)
                continue
            if w.d(r, front) > 0.05:          # camping: behind the Fire Bases, inside the Bombardment's reach
                self.unit_job(8, uid, ("front", front), B.Order("attack_move", [r], target_kind="point", x=front[0], y=front[1]), w.idle[r], gap=6.0)
        for wf in self.mine(w, WF, True):
            if ("wf_rally", w.ids[wf]) not in self.done:
                self.want(6, B.Order("rally_point", [wf], target_kind="point", x=front[0], y=front[1]), None, key=("wfr", w.ids[wf]), gap=3.0,
                          then=lambda k=w.ids[wf]: self.done.setdefault(("wf_rally", k), self.t))


# ---------------------------------------------------------------- one game
def money_stats(log, after=180.0):
    """the money check: from `after` s on, how long the money stood over the plan's saving by $1500+ and $4000+, and the most"""
    pts = [(t, m, r) for t, m, r in log if t >= after]
    if len(pts) < 2:
        return {}
    dt = [b[0] - a[0] for a, b in zip(pts, pts[1:])] + [5.0]
    over = lambda lim: round(sum(d for (t, m, r), d in zip(pts, dt) if m - r >= lim))
    return {"from_s": after, "s_total": round(sum(dt)), "s_spare_over_1500": over(1500.0), "s_spare_over_4000": over(4000.0),
            "max_money": max(m for _, m, _ in pts), "max_spare": max(m - r for _, m, r in pts)}


def human_game(a, bot=None, tag=None, title="You vs the Dozer hunter", res_extra=None):
    """You (slot 0, a human, live: the game never waits for the script) v a scripted bot (slot 1; the Dozer hunter unless `bot` is given,
    e.g. bot/scripted_oilkiller.py), offline War Room Trainer only.
    Same drill and launch as tools/play_vs_bot.py (-wrbot); the script is the only bot, no model, no torch. Your replay is recorded by the
    game in Trainer/UserData/Replays and copied, with the script's log, into the work folder."""
    import glob
    import shutil
    import subprocess
    from bot import bridge as B, ladder
    spawn = 1 - a.you_spawn                       # the script's start
    tag = (tag or f"dh_human_L{a.level}_you{a.you_spawn}") + ("_TEST" if a.headless else "")
    work = os.path.join(r"C:\WarRoomBot\human_games", time.strftime("%Y-%m-%d_%H%M") + "_vs_" + tag)
    os.makedirs(work, exist_ok=True)
    drill = {"title": title, "map": O.MAP, "faction": "FactionAmerica", "start": a.you_spawn, "color": 0, "cash": 10000,
             "show_next": False, "observer": False, "end_on_win": True, "max_s": a.seconds or 3600.0, "seed": a.seed, "you_slot": 0,
             "holograms": False, "steps": [], "session": os.path.join(work, "game.session.json"),
             "bots": [{"slot": 1, "faction": "FactionAmerica", "start": spawn, "color": 1}]}
    dp = os.path.join(work, "game.drill.json")
    with open(dp, "w", encoding="utf-8") as f:
        json.dump(drill, f, indent=1)
    gym = f"dhhuman_{os.getpid()}"
    win = [] if (a.fullscreen and not a.headless) else ["-win"]
    cmd = [os.path.join(ladder.TRAINER, a.exe), "-wrdrill", dp, "-nologo"] + win + ["-xres", str(800 if a.headless else a.xres),
           "-yres", str(600 if a.headless else a.yres)] + (["-wrhidden", "-noaudio"] if a.headless else []) + ["-wrbot", gym]
    if bot is None:
        bot = DozerHunterBot(spawn=spawn, takeover_model=None, seed=a.seed + 1, dh_level=a.level, require_sell=a.require_sell)
        bot.note(f"the Dozer hunter v2, level {bot.dh_level} ({bot.lv['name']}), require_sell={bot.require_sell}, v the human: {bot.lv}")
    rep0 = os.path.join(ladder.TRAINER, "UserData", "Replays", "00000000.rep")
    before = os.path.getmtime(rep0) if os.path.exists(rep0) else 0
    t_start = time.time()
    proc = subprocess.Popen(cmd, cwd=ladder.TRAINER, env={"WARROOM_LEGAL": "1", **os.environ}, creationflags=0)
    print(f"Game started (pid {proc.pid}); the Dozer hunter plays slot 1. Good luck.", flush=True)
    n = 0
    try:
        env = B.Env(gym, wait_s=180)
        while True:
            obs = env.observe(timeout_s=3600, alive=lambda: proc.poll() is None)
            if obs is None:
                break
            env.act(bot(obs))
            n += 1
        if proc.poll() is None:
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                pass
    finally:
        if proc.poll() is None:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
        with open(os.path.join(work, "script_log.txt"), "w", encoding="utf-8") as f:
            for tt, ph, txt in bot.log:
                f.write(f"{int(tt // 60)}:{tt % 60:04.1f} [{ph}] {txt}\n")
    fresh = [x for x in glob.glob(os.path.join(ladder.TRAINER, "UserData", "Replays", "*.rep")) if os.path.getmtime(x) >= t_start - 5]
    rep = rep0 if os.path.exists(rep0) and os.path.getmtime(rep0) > before else max(fresh, key=os.path.getmtime, default="")
    for src in ((rep, rep + ".wr.json") if rep else ()):
        if os.path.exists(src):
            shutil.copy2(src, work)
    r = ladder.result(drill["session"], keep_you=True) or {}
    res = {"you_spawn": a.you_spawn, "winner_side": r.get("winner"),
           "sides": [{k: s.get(k) for k in ("name", "you", "defeated")} for s in r.get("sides", [])], "length_s": r.get("length_s"),
           "decisions": n, "events": bot.ev, "replay": rep}
    res.update(res_extra(bot) if res_extra else {"level": bot.dh_level, "require_sell": bot.require_sell, "enemy_cc_gone": bot.ecc_gone_t,
                                                  "hunts": bot.hunts})
    with open(os.path.join(work, "result.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=str)
    print(json.dumps({k: v for k, v in res.items() if k != "events"}, indent=1, default=str))
    print("work", work)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m bot.scripted_dozerhunter")
    ap.add_argument("--spawn", type=int, default=1)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--level", type=int, default=DH_DEFAULT, choices=sorted(DH_LEVELS), help="3 = the top (default), 2 = the middle")
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--no-require-sell", dest="require_sell", action="store_false", help="hunt from the start (v2 as first made); default: only after its Command Center is seen gone")
    ap.add_argument("--human", action="store_true", help="you play slot 0 (live, -wrbot); the script is the other seat")
    ap.add_argument("--you-spawn", type=int, choices=[0, 1], default=1, help="with --human: your start (1 = bottom-right)")
    ap.add_argument("--fullscreen", action="store_true")
    ap.add_argument("--xres", type=int, default=2560)
    ap.add_argument("--yres", type=int, default=1440)
    ap.add_argument("--headless", action="store_true", help="with --human: test, hidden window, you idle")
    ap.add_argument("--seconds", type=float, default=0, help="with --human --headless: end after this much game time")
    ap.add_argument("--policy", default=O.POLICY)
    ap.add_argument("--exe", default=O.EXE)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--max-commit", type=float, default=78.0)
    a = ap.parse_args(argv)
    O._no_window()
    pct = O.commit_pct()
    if pct >= a.max_commit:
        print(f"Windows commit {pct:.1f}% >= {a.max_commit}%: not starting a game")
        return 2
    busy = O.other_games()
    if busy:
        print("another game is running on this PC (one game at a time): not starting\n  " + "\n  ".join(busy))
        return 3
    os.environ["WARROOM_TRAINER_EXE"] = a.exe
    if a.human:
        return human_game(a)
    bot = DozerHunterBot(spawn=a.spawn, takeover_model=None, seed=a.seed + 1, dh_level=a.level, require_sell=a.require_sell)
    bot.note(f"the Dozer hunter v2, level {bot.dh_level} ({bot.lv['name']}): {bot.lv}")
    tag = f"dh2_s{a.spawn}_{a.seed}" + (f"_L{a.level}" if a.level != DH_DEFAULT else "")
    return lockstep_game(a, bot, tag)


def lockstep_game(a, bot, tag, res_extra=None):
    """one lockstep game: the scripted bot (slot 1, a.spawn) v the main bot (slot 2); replay, result.json, script log in a.out"""
    import torch
    torch.set_num_threads(int(os.environ.get("WARROOM_TORCH_THREADS", "2" if os.name == "nt" else "1")))
    from bot.eval_games import one
    from bot.online import game_env
    from bot.imitate import Policy
    from bot.policy_flags import roll_flags
    from bot import ladder
    work = os.path.join(a.out, time.strftime("%Y-%m-%d_%H%M") + "_" + tag)
    os.makedirs(work, exist_ok=True)
    drill = {"title": "Your Script v the main bot", "map": O.MAP, "faction": "FactionAmerica", "observer": True, "end_on_win": True,
             "cash": 10000, "max_s": a.minutes * 60, "seed": a.seed, "you_slot": 0, "holograms": False, "steps": [],
             "session": os.path.join(work, f"{tag}.session.json"),
             "bots": [{"slot": 1, "faction": "FactionAmerica", "start": a.spawn, "color": 1},
                      {"slot": 2, "faction": "FactionAmerica", "start": 1 - a.spawn, "color": 2}]}
    pol = Policy(a.policy, device="cpu", seed=a.seed, temperature=0.8, map_name=O.MAP_NAME, plan=None,
                 **roll_flags(True), units_decode="any", move_bias=1.39)
    t0 = time.time()
    r = one(drill, work, tag, bot, bot_name=O.BOT_NAME, extra_env=game_env(a.policy), policy2=pol.act)
    sess = ladder.result(drill["session"], keep_you=True) or {}
    sides = sess.get("sides", [])
    win = sess.get("winner")
    reps = sorted([os.path.join(work, f) for f in os.listdir(work) if f.endswith(".rep")], key=os.path.getmtime)
    res = {"won": r.get("won"), "length_s": r.get("length_s"), "wall_s": round(time.time() - t0),
           "winner": None if win is None else sides[win].get("name"), "sides": [{k: s.get(k) for k in ("name", "defeated")} for s in sides],
           "seed": a.seed, "spawn": a.spawn, "exe": a.exe, "minutes": a.minutes,
           "events": bot.ev, "money_at": bot.money_ev, "min_power_margin": bot.min_power, "jitter": getattr(bot, "jit_vals", None),
           "built": r.get("built"), "units_lost": r.get("units_lost"), "units_destroyed": r.get("units_destroyed"),
           "buildings_lost": r.get("buildings_lost"), "buildings_destroyed": r.get("buildings_destroyed"), "replays": reps}
    res.update(res_extra(bot) if res_extra else {
        "level": bot.dh_level, "level_cfg": bot.lv, "enemy_cc_gone": bot.ecc_gone_t, "dozer_kills": bot.dz_kills, "drops": bot.drops,
        "hunts": bot.hunts, "attacks": bot.n_attacks, "sinks": bot.sinks, "money": money_stats(bot.money_log), "money_log": bot.money_log})
    with open(os.path.join(work, "result.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    with open(os.path.join(work, "script_log.txt"), "w", encoding="utf-8") as f:
        for tt, ph, txt in bot.log:
            f.write(f"{int(tt // 60)}:{tt % 60:04.1f} [{ph}] {txt}\n")
    print(json.dumps({k: v for k, v in res.items() if k not in ("sides", "money_log")}, indent=1))
    print("work", work)
    return 0


if __name__ == "__main__":
    sys.exit(main())
