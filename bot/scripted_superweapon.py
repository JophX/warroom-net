"""The player's second exploit, the super weapon rush (Strategy Center rush): a scripted bot written from his voice-narrated sketch of 8 Nov 2026.

The spec is his voice (C:\\WarRoomBot\\scripted\\sketches\\super weapon rush\\transcript.json, 14 min); the drawing (session.json, A.png,
scenario A = spawn 0) gives the spots and facings. His points, in his words (recording time):
  0:44 "the same build as the previous one ... we're going to queue up one [Dozer]"            -> the drop bot's opening, no drop
  1:52 "It's always power first ... the second dozer that comes in, it builds the Barracks. And then ... the one that's building
       power, it comes here [Supply Center]"; 2:30-3:24 "this one that build a Barrack should move to here ... build my war factory
       here. And it should always face the enemy-ish"
  4:16-4:34 "queue up one missile defender and queue up three rangers ... these rangers should go to the oils"
  5:27-6:20 "This one that's free should be moving to either this location or this location ... I'm leaning towards this north
       location" (the west one is obstructed by the Supply Center)
  6:35-6:59 "we should have sold our command center and we should have sold our supply center ... After you build the war factory,
       you sell the supply center. Then you should have enough money to build the [Strategy Center] and it has to be facing that way"
  7:21 "After it's done, we will set bombardment"; 7:21-7:58 "the other dozer, while the [Strategy Center] is building, ... build
       the firebase ... As soon as the oil is captured or maybe it has money"
  8:16-8:59 "one of the dozers just moves into one of the corners and ... as soon as money is available, it's going to make a super
       weapon"; 8:59-9:53 "when the super weapon comes online, we will go offline ... upgrade our power plant ... if that's still not
       enough ... we'll make another power plant"
  10:29-11:27 "build like even one more defense ... slightly in front of the strategy center ... one supply drop zone ... it tries
       to queue up some units so it doesn't get run over ... now we just camp ... Occasionally build one more defense ...
       a supply drop zone ... some units"
  11:36-11:53 "when this is ready to be fired, we will attack the oils ... we drag the beam until the other end, ... killing all its
       oils"; 11:53-12:37 "we have to keep scanning ... build back our command center and scan its base continuously, and then use
       also the strategy center, like intelligence scan ... if we see any secondary economies ... when the super weapon is ready again,
       we kill them"; 13:14 "we'll have enough army at some point to just attack into the enemy base and kill them"
Engine facts (INIZH.big): Strategy Center $2500 60 s -2 power (needs the War Factory); Particle Cannon uplink $5000 60 s -10 power (needs
the Strategy Center), its power reloads in 240 s and pauses on low power; Power Plant +5, Control Rods +5 more ($500, 30 s, per plant);
Fire Base $1000 25 s; Supply Drop Zone $2500 45 s -4 power, a crate every 120 s; the beam fires 10 s, lands 2.5 s after the order, and
is driven at 20 units/s (40 with orders under 0.5 s apart) by "override destination" orders; Bombardment = the Strategy Center's
cannon, 400 range, 200 damage every 7 s. Oil derrick: $1000 when captured, then $200 every 12 s.
Where the voice leaves it open the choice is ours and is logged (and listed in the replays' INDEX.txt as "our additions").

    python -m bot.scripted_superweapon --spawn 1 --seed 4242          # one lockstep game v rlnp0_s25200: replay, result.json, script log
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
from bot.scripted_opus import (CC, DERRICK, DOZER, MD, NAMES, PP, RANGER, RAX, SC, TID, WF, Mirror, OpusBot, World, clip01,  # noqa: E402
                               dist, short, unit)

STRAT, UPLINK, FIREBASE, SDZ, PATRIOT = (TID["America" + n] for n in ("StrategyCenter", "ParticleCannonUplink", "FireBase",
                                                                        "SupplyDropZone", "PatriotBattery"))
CRUSADER, TOMAHAWK, HUMVEE = TID["AmericaTankCrusader"], TID["AmericaVehicleTomahawk"], TID["AmericaVehicleHumvee"]
ORBITAL = [i for i, n in enumerate(NAMES) if n == "ParticleUplinkCannon_OrbitalLaser"]
P_BOMBARD, P_CANNON, P_CIA, P_SAT = 31, 73, 55, O.P_SAT      # powers.json: battle plans (base choice = Bombardment), the cannon, CIA, satellite
RODS, TOW = 13, 29                                           # upgrades.json: Upgrade_AmericaAdvancedControlRods (per plant), Upgrade_AmericaTOWMissile
COSTS = [int(t[1]) for t in B.templates()]
COST = {DOZER: 1000, PP: 800, RAX: 600, SC: 2000, WF: 2000, CC: 2000, STRAT: 2500, UPLINK: 5000, FIREBASE: 1000, SDZ: 2500,
        MD: 300, RANGER: 225, CRUSADER: 900, HUMVEE: 700, "upg": 1000, "rods": 500}
ENERGY = {PP: 5, SC: -1, WF: -1, STRAT: -2, UPLINK: -10, PATRIOT: -3, SDZ: -4}
OUT = r"C:\WarRoomBot\scripted_superweapon"
BEAM_LAND, BEAM_FIRE, FAST = 2.5, 10.0, 40.0      # s, s, world units per second (ManualFastDrivingSpeed)
R_FLEE, R_CALM = 250.0, 400.0                     # world units: a Dozer runs from the bot's fighting units this near; goes back once none is this near
HARMLESS = ("Pilot", "Chinook", "Dozer", "ScoutDrone", "SpyDrone", "Medic", "RepairDrone", "POWTruck", "Hulk", "DeadHull", "CargoPlane")

# ---------------------------------------------------------------- his sketch, scenario A = spawn 0 (C:\WarRoomBot\scripted\FRAME.md frame)
SK = {"pp": (0.1970, 0.8155, 7.0), "rax": (0.0868, 0.7997, 0.9), "sc": (0.2412, 0.7329, 130.6), "wf": (0.1152, 0.8790, -38.9),
      "strat": (0.3748, 0.7588, -93.5),         # #11, "this north location" (5:47)
      "strat_alt": (0.2705, 0.6327, -93.5),     # the other one (arrow at 5:43), obstructed by the Supply Center
      "fb1": (0.3322, 0.6611, -39.0), "fb2": (0.3831, 0.7045, -63.4)}
SK_CORNERS = [(0.0735, 0.6561), (0.3840, 0.9307)]                     # 8:21 / 8:24 arrows: "into corners here or here"
SK_OIL_LINE = [(0.9624, 0.1085), (0.9533, 0.0451), (0.8898, 0.0409)]  # 11:45-11:48: the beam's line over the bot's oils
SK_MD = (0.1018, 0.7880)                                              # #7 the MD
SK_FRONT = (0.3380, 0.7050)                                           # ours: behind the two Fire Bases, inside the Bombardment's reach
SK_EXTRA_FB = [((0.3577, 0.6528), -50.0), ((0.2900, 0.6450), -45.0), ((0.4100, 0.6800), -60.0), ((0.3150, 0.6250), -45.0)]
SK_SDZ = (0.2900, 0.8700)
# the drop zones in order (his sketch frame): his one, the second beside it, then 3 and 4 only on the greedy ladder levels (a taken
# spot falls back to the nearest legal one with the same facing)
SDZ_SPOTS = [SK_SDZ, (SK_SDZ[0] - 0.07, SK_SDZ[1] + 0.01), (SK_SDZ[0], SK_SDZ[1] + 0.06), (SK_SDZ[0] - 0.14, SK_SDZ[1] + 0.03)]
# The super weapon ladder (9 Nov): "it should literally have less defense, because it would just depends on sitting in its
# base and having the enemy attack it ... reduce the amount of defense that it's making ... make more drop zones instead of making more
# army. Like basically just make less army, make less defense, a little bit less defense ... making two fire bases and bombardment is
# also a defense ... to make it more difficult, if the AI starts beating us easily, is to literally step up the defense, and ... step up
# the units that we create ... I don't even need to make secondary economy ... we are creating secondary economy ... it makes it a
# little bit easier to beat". One strength per level: its Fire Bases (fb: his 1 or 2; xfb: extra ones, one per xfb_gap s), the
# Bombardment battle plan, the Humvee cap and its drop zones (greed). L5 = the script as measured (37/40 v s39205): the middle.
# Above it (9 Nov: "as the ai gets better, we should also get harder"): more defence sooner and more Humvee+MD units: a
# second Barracks (rax2) from L6, a second War Factory (wf2) at L7, and at L7 no drop zones at all: everything into army (the cannon
# still kills its oils first).
SW_LEVELS = {1: dict(fb=1, xfb=0, xfb_gap=90.0, bombard=False, hum=2, sdz=4),
             2: dict(fb=1, xfb=0, xfb_gap=90.0, bombard=True, hum=4, sdz=3),
             3: dict(fb=2, xfb=0, xfb_gap=90.0, bombard=True, hum=6, sdz=3),
             4: dict(fb=2, xfb=2, xfb_gap=90.0, bombard=True, hum=10, sdz=2),
             5: dict(fb=2, xfb=4, xfb_gap=90.0, bombard=True, hum=16, sdz=2),
             6: dict(fb=2, xfb=4, xfb_gap=60.0, bombard=True, hum=24, sdz=1, rax2=True),
             7: dict(fb=2, xfb=4, xfb_gap=45.0, bombard=True, hum=32, sdz=0, rax2=True, wf2=True)}
SW_DEFAULT = 5


class SuperweaponBot(OpusBot):
    # the opening's Barracks queue (3:50-4:34 "queue up one missile defender and queue up three rangers"); a subclass may change it
    OPENING_Q = (("md1", MD), ("r1", RANGER), ("upg", "upg"), ("r2", RANGER), ("r3", RANGER))

    def __init__(self, spawn: int = 1, takeover_model: str | None = None, takeover_at: float | None = None, seed: int = 0,
                 sw_level: int | None = None, slow: float | None = None, knobs: dict | None = None):
        super().__init__(spawn, takeover_model, takeover_at, seed, slow=slow)       # slow: the slowness toolkit (OpusBot.slow_layer)
        self.sw_level = SW_DEFAULT if sw_level is None else int(sw_level)     # the super weapon ladder (SW_LEVELS)
        self.lv = {**SW_LEVELS[self.sw_level], **(knobs or {})}               # knobs: single strategy changes on top (the nudge rungs)
        self.K = Mirror(1 - spawn)        # his sketch is spawn 0: identity there, the map's swap at spawn 1
        self.phase = "build"
        self.role = {}                    # "a": the Dozer we start with, "b": the one we queue
        self.money_ev = {}                # event -> money then
        self.uplink_id = self.strat_id = None
        self.uplink_lost_since = None
        self.corner_up = None
        self.rods_on = set()              # plants whose Control Rods we queued
        self.upcoming, self.upcoming_t = 0, -1e9      # power a building waiting for its power fix will take, and when it last asked
        self.beam = None
        self.shots = []                   # (t, first aims, kind, the beam's trail [(t, x, y)] every 0.5 s)
        self.shot_kills = {}              # shot n -> [(t, name, value)] seen dying under the beam
        self.oil_shot = False             # his oils shot fired (shot 1, unless its army was in our base then)
        self.der_dead = {}                # the bot's derrick id -> when it was gone
        self.der_seen = {}
        self.scan_i = 0
        self.army_hi = []                 # (t, the bot's army value in view)
        self.threat_t = None
        self.min_power = None             # lowest power margin after the cannon stood
        self.overrun_since = None
        self.cc_angle = None
        self.extra_fb = 0
        self.spot2 = {}                   # (the ladder) "rax2" / "wf2" -> (spot beside the first one, facing)
        self.fleeing = {}                 # Dozer id -> last time the bot's units were near it (dozer_safety)
        self.danger = []                  # the bot's fighting units in view, this decision

    # ---------------------------------------------------------------- hooks (bot/scripted_dozerhunter.py has no cannon)
    def armed(self) -> bool:
        """the camp's builds, units and the power watch run (here: once the uplink is placed)"""
        return "uplink" in self.done

    def late(self) -> bool:
        """the main building stands (here: the uplink): power margin record, TOW, scans"""
        return self.ev.get("uplink_done") is not None

    def mission(self, w):
        """a subclass's own job each decision, right after the cannon (none here)"""

    # ---------------------------------------------------------------- helpers
    def sk(self, key):
        x, y, a = SK[key]
        return self.K.p((x, y)), self.K.a(a)

    def mark(self, k, w, text=None):
        if k not in self.ev:
            self.money_ev[k] = round(w.money)
        self.event(k, text)

    def mine(self, w, t, built=None):
        m = (w.rel == 0) & (w.tm == t) & ~w.inside
        if built is True:
            m &= w.built
        elif built is False:
            m &= ~w.built
        return np.flatnonzero(m).tolist()

    def scal(self, w, name):
        return float(w.obs.scalars[S.SCALAR.index(name)])

    def dz(self, w, role):
        uid = self.role.get(role)
        return w.row.get(uid) if uid is not None else None

    def free_dozer(self, w, prefer=None, near=None):
        """a Dozer for a job: the role's own if it is free, else the other one if free (a dead Dozer's jobs pass to the other)"""
        rows = [r for r in w.dozers if not w.busy[r] and w.ids[r] not in self.claimed and not self.tied(w, w.ids[r])]
        if prefer is not None:
            p = self.dz(w, prefer)
            if p is not None and p in rows:
                return p
            if p is not None and (w.busy[p] or self.tied(w, w.ids[p])):
                return None           # the role's Dozer is alive and busy: wait for it (his plan gives each Dozer its own job)
        if not rows:
            return None
        return min(rows, key=lambda r: w.d(r, near)) if near is not None else rows[0]

    def tied(self, w, uid) -> bool:
        """a Dozer stays with the building it was sent to until that building stands"""
        for k, v in self.done.items():
            if isinstance(k, str) and k.startswith("builder_") and v == uid:
                key = k[len("builder_"):]
                sid = self.done.get("sid_" + key)
                if sid is None:
                    if self.t - self.done.get(key, -1e9) < 6.0:
                        return True          # just sent: the building is not in view yet
                    continue
                r = w.row.get(sid)
                if r is not None and not w.built[r]:
                    return True
        return False

    def projected_power(self, w):
        """(made, used) once everything placed stands and every queued Control Rods is done"""
        made, used = self.scal(w, "power_made"), self.scal(w, "power_used")
        for r in np.flatnonzero((w.rel == 0) & w.struct & ~w.built):
            e = ENERGY.get(int(w.tm[r]), 0)
            if e > 0:
                made += e
            else:
                used -= e
        for pid in self.rods_on:
            r = w.row.get(pid)
            if r is not None and any(k == 2 and i == RODS for k, i in w.queue_at(r)):
                made += 5
        return made, used

    # ---------------------------------------------------------------- one decision
    def decide(self, obs):
        self.t = t = obs.header["frame"] / 60.0
        ill = int(obs.header.get("illegal", 0))
        if ill > self.prev_illegal and self.sent_last:
            self.note("REFUSED by the engine: " + "; ".join(s for s, _ in self.sent_last))
            for _, on_refuse in self.sent_last:
                if on_refuse:
                    on_refuse()
        self.prev_illegal = ill
        self.sent_last = []
        if len(obs.entities) == 0:
            return []
        if self.home is None:
            ent = obs.entities
            ccs = np.flatnonzero((ent[:, O.E("relation")] == 0) & (ent[:, O.E("template")] == CC))
            if not len(ccs):
                return []
            c = ccs[0]
            self.home = (float(ent[c, O.E("x")]), float(ent[c, O.E("y")]))
            self.es = (self.home[1], self.home[0])
            self.cc_angle = math.degrees(math.atan2(float(ent[c, O.E("sin")]), float(ent[c, O.E("cos")])))
            self.note(f"start ({self.home[0]:.2f},{self.home[1]:.2f}), spawn {self.spawn}; the bot starts at ({self.es[0]:.2f},{self.es[1]:.2f}); "
                      f"his sketch (spawn 0) {'as drawn' if self.spawn == 0 else 'mirrored: (x, y) -> (y, x), angle a -> 90 - a'}")
        w = World(obs, self.home, self.es)
        if self.oil_centre is None:
            oils = [w.p(d) for d in w.derricks if w.enemy_half(d)]
            self.oil_centre = tuple(float(v) for v in np.mean(oils, 0)) if oils else self.es
        self.cands, self.claimed, self.sweep_taken = [], set(), set()
        self.slow_layer(w)
        if not self.role and w.dozers:
            self.role["a"] = w.ids[w.dozers[0]]
        if "a" in self.role and "b" not in self.role:
            new = [w.ids[r] for r in w.dozers if w.ids[r] != self.role["a"]]
            if new:
                self.role["b"] = new[0]
        if self.tk_model and self.check_takeover(w):
            return []
        own = np.flatnonzero((w.rel == 0) & ~w.inside & ~w.struct)
        if len(own):
            pts = np.asarray(self.SWEEP)
            near = (np.hypot(pts[:, None, 0] - w.x[own][None, :], pts[:, None, 1] - w.y[own][None, :]) < 0.09).any(axis=1)
            for q, hit in zip(self.SWEEP, near):
                if hit:
                    self.seen_pts[q] = t
        self.update_ahead(w)
        self.track(w)
        self.watch(w)
        self.cannon(w)
        self.mission(w)
        self.drone(w)
        self.dozer_safety(w)
        self.opening(w)
        self.sells(w)
        self.tech(w)
        self.power(w)
        self.camp(w)
        self.scans(w)
        self.home_rangers(w)
        self.army(w)
        self.dozer_upkeep(w)
        self.ahead_go(w)
        if self.due("money", 15.0):
            self.last["money"] = t
            mk, us = self.scal(w, "power_made"), self.scal(w, "power_used")
            self.note(f"money {w.money:.0f}; power {mk:.0f}/{us:.0f}; oils {sum(1 for d in w.derricks if w.rel[d] == 0)}; "
                      f"cannon {w.power(P_CANNON):.2f}; army {len(self.army_rows(w))}; the bot's army in view ${self.enemy_army_value(w):.0f}")
        self.cands.sort(key=lambda c: (c[0], c[1]))
        out = []
        # the engine reports refusals per decision, not per order: a cannon shot goes out alone, so a refused order beside it cannot undo
        # it (the canary game of 9 Nov, spawn 0 seed 3001: the shot of 10:20 was fired, a refused Command Center in the same decision
        # undid its record and its beam was never driven)
        n_send = 1 if self.cands and isinstance(self.cands[0][4], tuple) and self.cands[0][4][0] == "fire" else 2
        for prio, _, order, note, key, jobs, then in self.cands[:n_send]:
            out.append(order)
            if key is not None:
                self.last[key] = t
            for uid, job in (jobs or {}).items():
                self.job[uid] = (job, t)
            refuse = then() if then else None
            if note:
                self.note(note)
            desc = order.type + (f":{short(order.tmpl)}" if order.tmpl >= 0 and order.type in ("construct", "queue_unit", "cancel_unit") else "")
            self.sent_last.append((desc, refuse if callable(refuse) else None))
        return out

    # ---------------------------------------------------------------- the take-over (the plan has failed)
    def check_takeover(self, w) -> bool:
        """Ours: the WarRoom bot takes our seat when the plan is lost: the cannon destroyed, the Strategy Center destroyed before the
        cannon stands, or the base overrun (6+ of the bot's fighting units inside it, no Fire Base left, for 5 s)."""
        if self.tk_at is not None and w.t >= self.tk_at:
            return self.handover(w, f"forced at {w.t:.0f} s by the test flag --test-takeover-at (the demo of the hand-over)")
        why = None
        if self.uplink_id is not None and self.uplink_id not in w.row:
            self.uplink_lost_since = self.uplink_lost_since or w.t
            if w.t - self.uplink_lost_since >= 2.0:
                why = "the Particle Cannon was destroyed"
        else:
            self.uplink_lost_since = None
        if why is None and self.strat_id is not None and self.strat_id not in w.row and self.uplink_id is None and not self.mine(w, STRAT):
            why = "the Strategy Center was destroyed before the cannon stood"
        if why is None:
            inside = [r for r in w.enemy if not w.struct[r] and (w.veh[r] or w.inf[r]) and "Drone" not in NAMES[w.tm[r]]
                      and w.tm[r] != DOZER and w.d(r, self.home) < 0.30]
            if len(inside) >= 6 and not self.mine(w, FIREBASE, True):
                self.overrun_since = self.overrun_since or w.t
                if w.t - self.overrun_since >= 5.0:
                    why = f"the base is overrun ({len(inside)} of the bot's units inside, no Fire Base left)"
            else:
                self.overrun_since = None
        return self.handover(w, why) if why else False

    # ---------------------------------------------------------------- bookkeeping of the bot's oils and our buildings
    def watch(self, w):
        for d in w.derricks:
            if w.enemy_half(d):
                self.der_seen[w.ids[d]] = w.p(d)
        alive = {w.ids[d] for d in w.derricks}
        # gone = no longer in the observation while the beam's reveal shows the place (30 s after a shot); a derrick out of view can
        # drop out of the observation without being destroyed (the first test game: all 3 "gone" before any shot)
        recent = [s for s in self.shots if w.t - s[0] < 35.0]
        for k, q in self.der_seen.items():
            if not recent or not any(dist(q, p) < 0.06 for s in recent for p in s[1]):
                continue
            if k not in alive and k not in self.der_dead:
                self.der_dead[k] = round(w.t, 1)
                self.note(f"the bot's derrick @({q[0]:.2f},{q[1]:.2f}) is gone")
                if len(self.der_dead) >= 3:
                    self.mark("oils_dead", w, "all 3 of the bot's oils are gone")
        for key, t_ in (("strat", STRAT), ("uplink", UPLINK), ("fb1", FIREBASE)):
            for r in self.mine(w, t_):
                if key == "strat" and self.strat_id is None:
                    self.strat_id = w.ids[r]
                if key == "uplink" and self.uplink_id is None:
                    self.uplink_id = w.ids[r]
        # a placed building's id: the nearest of its kind within 0.04 of its spot that no other key has (the Cautious Tomahawk's fake
        # checks, 9 Nov: drop zones 0.03 apart, a new one was matched to the standing one beside it before its own was in view: its box
        # looked free and was placed again, and its Dozer counted as free while it walked to it)
        sids = {v for kk, v in self.done.items() if isinstance(kk, str) and kk.startswith("sid_")}
        for k in [k for k in self.done if isinstance(k, str) and k.startswith("builder_")]:
            key = k[len("builder_"):]
            if "sid_" + key in self.done or key not in self.done:
                continue
            tm = self.done.get("tmpl_" + key)
            q = self.done.get("at_" + key)
            if tm is None or q is None:
                continue
            got = [r for r in self.mine(w, tm) if w.d(r, q) < 0.04 and w.ids[r] not in sids]
            if got:
                self.done["sid_" + key] = w.ids[min(got, key=lambda r: w.d(r, q))]
                sids.add(self.done["sid_" + key])
        for key in ("strat", "uplink", "fb1", "fb2", "sdz", "pp2", "cc2", "wf", "sc", "rax", "pp"):
            sid = self.done.get("sid_" + key)
            if sid is not None and sid in w.row and w.built[w.row[sid]]:
                self.mark(key + "_done", w, f"{key} stands")
        if self.late():
            mk, us = self.scal(w, "power_made"), self.scal(w, "power_used")
            m = mk - us
            if self.min_power is None or m < self.min_power[0]:
                self.min_power = (m, round(w.t, 1))
            if self.phase in ("build", "tech", "charge"):
                self.set_phase("camp")

    # ---------------------------------------------------------------- building, one Dozer each
    def build(self, w, key, tmpl, q, ang, role=None, gate=True, prio=2, walk=True, note=None):
        """One building by one Dozer: it walks to the spot beforehand (walk), places the building at his spot (once the game refused
        that spot, the nearest legal one keeping his facing), and stays with it until it stands."""
        if key in self.done:
            return False
        if gate and self.armed() and ENERGY.get(tmpl, 0) < 0:
            # power first of all (bat 3, 9 Nov: drop zone 1 and a Fire Base were bought together at 5:25.7, $2625 -> $25, so the rods it
            # needed came at 5:51; power went short 15/17 when the drop zone stood at 6:12.8 and the cannon's clock stopped): once the
            # cannon is placed, a building that would take the projected power below zero waits until power() has queued its fix
            made, used = self.projected_power(w)
            if used - ENERGY[tmpl] > made:
                gate = False
                self.upcoming = max(self.upcoming if self.t - self.upcoming_t < 3.0 else 0, -ENERGY[tmpl])
                self.upcoming_t = self.t
                if self.due("power_first_" + key, 30.0):
                    self.last["power_first_" + key] = self.t
                    self.note(f"{key} waits for power: it would leave {made:.0f} made v {used - ENERGY[tmpl]:.0f} used; Control Rods or a plant first")
        if not gate and tmpl == FIREBASE:
            return False         # a Fire Base stands at the entrance: its Dozer waits deep in the base, not there (the player, 9 Nov)
        dz = self.free_dozer(w, role, near=q)
        if dz is None:
            return False
        q = self.place(w, tmpl, q, ang, key)
        if q is None:
            return False
        uid = w.ids[dz]
        if not gate:
            if walk and w.d(dz, q) > 0.05:
                self.unit_job(6, uid, ("walk", key), B.Order("move", [dz], target_kind="point", x=q[0], y=q[1]), w.idle[dz], gap=5.0,
                              note=f"Dozer {self.role_name(uid)} walks to the {key} spot @({q[0]:.3f},{q[1]:.3f})")
                self.mark("walk_" + key, w)
            else:
                self.claimed.add(uid)
            return False
        self.claimed.add(uid)

        def sent():
            self.done[key] = self.t
            self.done["builder_" + key] = uid
            self.done["tmpl_" + key] = tmpl
            self.done["at_" + key] = q
            self.mark("build_" + key, w)

            def refused():
                for k in (key, "builder_" + key, "tmpl_" + key, "at_" + key):
                    self.done.pop(k, None)
                self.spots_failed.add((key, round(q[0], 3), round(q[1], 3)))
                self.note(f"{short(tmpl)}: the game refused ({q[0]:.3f},{q[1]:.3f}); next the nearest legal spot with the same facing")
            return refused
        self.want(prio, B.Order("construct", [dz], target_kind="point", x=q[0], y=q[1], tmpl=tmpl, angle=math.radians(ang)),
                  note or f"Dozer {self.role_name(uid)}: {short(tmpl)} @({q[0]:.3f},{q[1]:.3f}) {ang:.0f} deg (money {w.money:.0f})",
                  key=("build", key), gap=1.5, then=sent)
        return True

    def role_name(self, uid):
        return {v: k.upper() for k, v in self.role.items()}.get(uid, "?")

    def built_any(self, w, t_):
        return bool(self.mine(w, t_, True))

    # ---------------------------------------------------------------- the opening: his drop-bot build, no drop
    def opening(self, w):
        t, M = w.t, self.M
        cc = w.cc[0] if w.cc else None
        if cc is not None and "dozer2" not in self.done:          # 0:44 "we're going to queue up one"
            self.want(1, B.Order("queue_unit", [cc], tmpl=DOZER), "queue the 2nd Dozer", key="dozer2", gap=1.0,
                      then=lambda: (self.done.setdefault("dozer2", t), self.mark("dozer2", w)))
        q, a = self.sk("pp")                                       # 1:52 "It's always power first. Power there"
        self.build(w, "pp", PP, q, a, role="a", prio=1)
        q, a = self.sk("rax")                                      # "the second dozer that comes in, it builds the Barracks"
        if "b" in self.role:
            self.build(w, "rax", RAX, q, a, role="b", gate="pp" in self.done, prio=1)
        q, a = self.sk("sc")                                       # "the one that's building power, it comes here" (the Supply Center)
        if "pp" in self.done:
            self.build(w, "sc", SC, q, a, role="a", gate=self.built_any(w, PP), prio=1)
        q, a = self.sk("wf")                                       # 2:30 "this one that build a Barrack should move to here"; 3:24 the WF
        if "rax" in self.done:
            self.build(w, "wf", WF, q, a, role="b", gate=self.built_any(w, SC) and w.money >= COST[WF], prio=1)
        # his drop build's SpyDrone into the bot's base (0:05-0:07) and the Spy Satellite over ours once the MD is out (0:40)
        if "sci" not in self.done and t >= O.T_SCI and w.obs.sciences is not None and w.obs.sciences[O.SCI_DRONE]:
            self.want(1, B.Order("buy_science", [], power=O.SCI_DRONE), "buy the SpyDrone science", key="sci", gap=2.0,
                      then=lambda: self.done.setdefault("sci", t))
        if cc is not None and "drone_out" not in self.done and t >= O.T_DRONE and w.power(O.P_DRONE) >= 0.999:
            p = M.p(O.DRONE_AT)
            self.want(1, B.Order("power_at_location", [cc], target_kind="point", x=p[0], y=p[1], power=O.P_DRONE),
                      f"our SpyDrone into the bot's base @({p[0]:.2f},{p[1]:.2f})", key="drone_out", gap=2.0,
                      then=lambda: self.done.setdefault("drone_out", t))
        if cc is not None and "scan" not in self.done and w.power(P_SAT) >= 0.999 and w.mds and t >= 39.5 * self.pace():
            p = M.p(O.SCAN_AT)
            self.want(1, B.Order("power_at_location", [cc], target_kind="point", x=p[0], y=p[1], power=P_SAT),
                      f"Spy Satellite over our base @({p[0]:.2f},{p[1]:.2f}): it shows the bot's drone to the MD", key="scan", gap=2.0,
                      then=lambda: (self.done.setdefault("scan", t), self.event("scan")))
        # 3:50-4:34 "queue up one missile defender and queue up three rangers ... these rangers should go to the oils"; the capture
        # upgrade (Rangers cannot take a derrick without it) right after the first Ranger, as in the drop bot
        rax = [r for r in self.mine(w, RAX, True)]
        if rax:
            hr = rax[0]
            for k, what in self.OPENING_Q:
                if k in self.done:
                    continue
                if what == "upg":
                    if w.upgrade(O.CAPTURE_UPG) > 0:
                        self.done[k] = t
                        continue
                    order, cost, note = B.Order("queue_upgrade", [hr], tmpl=O.CAPTURE_UPG), COST["upg"], "queue the capture upgrade"
                else:
                    order, cost, note = B.Order("queue_unit", [hr], tmpl=what), COST[what], f"queue {short(what)} ({k})"
                if w.money >= cost:
                    def sent(kk=k):
                        self.done[kk] = self.t
                        self.mark("q_" + kk, w)

                        def refused():
                            self.done.pop(kk, None)
                        return refused
                    self.want(3, order, note, key=("q", k), gap=0.5, then=sent)
                break
            if "rally_md" not in self.done:
                p = self.K.p(SK_MD)
                self.want(4, B.Order("rally_point", [hr], target_kind="point", x=p[0], y=p[1]), None, key="rally_md", gap=2.0,
                          then=lambda: self.done.setdefault("rally_md", t))

    def drone(self, w):
        """the bot's SpyDrone over our base: the MD laser-locks it (his drop build) while the base goes up"""
        if self.phase not in ("build", "tech"):
            return
        drones = [r for r in w.edrone if w.d(r, self.home) < 0.35]
        for r in drones:
            if w.ids[r] not in self.drone_seen_ids:
                self.drone_seen_ids.add(w.ids[r])
                self.event("drone_seen", f"the bot's {short(w.tm[r])} seen over our base @({w.x[r]:.2f},{w.y[r]:.2f}): the MD locks it")
        if not drones:
            return
        dr = min(drones, key=lambda r: w.hp[r])
        for r in w.mds:
            if not w.enemy_half(r):
                self.lock(1, w, r, dr, ("drone", w.ids[dr]), 1.0, f"laser lock on the {short(w.tm[dr])}")

    def sells(self, w):
        """6:59 "After you build the war factory, you sell the supply center"; 6:35 "we should have sold our command center and ...
        our supply center": both, once the War Factory stands (the Spy Satellite has looked by then)"""
        if not self.built_any(w, WF):
            return
        if self.phase == "build":
            self.set_phase("tech")
        if "scan" not in self.done and w.t < 50.0 * self.pace():
            return
        for key, rows in (("sell_sc", w.scs), ("sell_cc", w.cc)):
            if key in self.done:
                continue
            if rows and "cc2" not in self.done:
                r = rows[0]
                self.want(1, B.Order("sell", [r]), f"sell the {short(w.tm[r])} (money {w.money:.0f})", key=key, gap=2.0,
                          then=lambda k=key: (self.done.setdefault(k, self.t), self.mark(k, w)))
                return

    # ---------------------------------------------------------------- the tech: Strategy Center, Bombardment, Fire Base, the cannon
    def tech(self, w):
        t = w.t
        sc_done = self.built_any(w, SC) or "sell_sc" in self.done
        wf_up = self.built_any(w, WF)
        # 5:27 "This one that's free should be moving to ... this north location"; 6:59 it builds the Strategy Center once the money is there
        if "sc" in self.done and sc_done and "strat" not in self.done:
            q, a = self.sk("strat")
            if ("strat", round(q[0], 3), round(q[1], 3)) in self.spots_failed and not [s for s in self.spots_failed if s[0] == "strat2"]:
                q2, _ = self.sk("strat_alt")
                if self.nearest_legal(w, STRAT, q, a, 0.04) is None:
                    q = q2                  # the north spot has no legal place near it: his other location
            self.build(w, "strat", STRAT, q, a, role="a", gate=wf_up and w.money >= COST[STRAT], prio=1)
        strat = self.mine(w, STRAT, True)
        # 7:21 "After it's done, we will set bombardment"
        if self.lv["bombard"] and strat and self.scal(w, "plan_bombard") < 0.5 and w.power(P_BOMBARD) >= 0.999:
            self.want(1, B.Order("power", [strat[0]], power=P_BOMBARD), "Strategy Center: battle plan Bombardment", key="bombard", gap=12.0,
                      then=lambda: self.mark("bombard", w))
        if strat and self.scal(w, "plan_bombard") >= 0.5:
            self.mark("bombard_on", w, "Bombardment is on")
        # 7:21-8:01 "the other dozer, while the [Strategy Center] is building, ... build the firebase ... As soon as the oil is captured or
        # maybe it has money"
        if wf_up and "fb1" not in self.done:
            q, a = self.sk("fb1")
            self.build(w, "fb1", FIREBASE, q, a, role="b", gate="strat" in self.done and w.money >= COST[FIREBASE], prio=2)
        # 8:16-8:59 "one of the dozers just moves into one of the corners and ... as soon as money is available, it's going to make a
        # super weapon"
        if strat and ("fb1" in self.done or t - self.ev.get("strat_done", t) > 20.0) and "uplink" not in self.done:
            # power ahead of the cannon when one Dozer is left: nobody could build its plant while that Dozer builds it (the 40-game
            # measurement, 9 Nov, spawn 1 seed 3011: Dozer B died at its Fire Base at 1:51; Dozer A built the uplink alone and could place
            # the plant only once it stood at 4:51; the cannon's clock started when the plant stood at 5:20): the plant first, while
            # the Dozer would wait for the uplink's money anyway; Control Rods (no Dozer needed) still come once the uplink is placed
            if len(w.dozers) < 2 and "pp2" not in self.done:
                made, used = self.projected_power(w)
                rods = 5 * sum(1 for r in self.mine(w, PP, True) if w.ids[r] not in self.rods_on)
                if used - ENERGY[UPLINK] > made + rods:
                    q, a = self.sk("sc")
                    self.build(w, "pp2", PP, q, a, gate=w.money >= COST[PP], prio=1,
                               note=f"the last Dozer: a Power Plant before the uplink (power {made:.0f} made v {used - ENERGY[UPLINK]:.0f} "
                                    f"used with it, {rods} more from Control Rods)")
            if self.corner_up is None:
                self.corner_up = self.pick_uplink_corner(w)
            if self.corner_up is not None:
                q, a = self.corner_up
                if self.build(w, "uplink", UPLINK, q, a, gate=w.money >= COST[UPLINK], prio=1):
                    pass
                elif w.money >= COST[UPLINK]:
                    self.mark("money_for_uplink", w)
        if "uplink" in self.done and self.phase == "tech":
            self.set_phase("charge")

    def pick_uplink_corner(self, w):
        """his two corners (the 8:21 and 8:24 arrows): the one with a legal spot, nearer a free Dozer; facing our base's middle"""
        best = None
        dzs = [r for r in w.dozers if not w.busy[r]] or w.dozers
        for c in SK_CORNERS:
            q0 = self.K.p(c)
            a = math.degrees(math.atan2(self.home[1] - q0[1], self.home[0] - q0[0]))
            q = self.nearest_legal(w, UPLINK, q0, a, 0.08)
            if q is None:
                continue
            d = min((w.d(r, q) for r in dzs), default=0.0)
            if best is None or d < best[0]:
                best = (d, q, a, q0)
        if best is None:
            return None
        self.note(f"the cannon's corner: ({best[1][0]:.3f},{best[1][1]:.3f}) (his corner ({best[3][0]:.3f},{best[3][1]:.3f})), facing {best[2]:.0f} deg")
        return best[1], best[2]

    # ---------------------------------------------------------------- power: 8:59-9:53
    def power(self, w):
        """"we're going to first make the super weapon and then during when the super weapon is being built, we are going to upgrade our
        power plant. If that's still not enough ... we'll make another power plant": computed, not guessed (the cannon -10, a plant +5,
        its rods +5); the cannon's clock stops on low power"""
        if not self.armed():
            return
        made, used = self.projected_power(w)
        need = used - made + (self.upcoming if self.t - self.upcoming_t < 3.0 else 0)     # a building waiting for its power counts
        plants = self.mine(w, PP, True)
        if need > 0:
            free_pp = [r for r in plants if w.ids[r] not in self.rods_on and not w.queue_at(r)]
            if free_pp and w.money >= COST["rods"]:
                r = free_pp[0]
                self.want(1, B.Order("queue_upgrade", [r], tmpl=RODS), f"Control Rods on a Power Plant (power {made:.0f} made v {used:.0f} used, projected)",
                          key=("rods", w.ids[r]), gap=3.0, then=lambda u=w.ids[r]: (self.rods_on.add(u), self.mark("rods" + str(len(self.rods_on)), w)))
                need -= 5
        if need > 0 and not self.mine(w, PP, False) and self.t - self.done.get("pp_more", -1e9) > 12.0:
            # a key never used before (the 40-game measurement, 9 Nov, spawn 0 seed 3012: a plant was destroyed at 6:47, so the next
            # one's key pp{plants + 1} = "pp2" was taken: build() skipped it, power stayed 10 v 15 and the cannon's clock stood at 0.60
            # for the 7 minutes to the end, $2000-5000 in the bank)
            key = next(f"pp{k}" for k in range(2, 99) if f"pp{k}" not in self.done)
            if key == "pp2":
                q, a = self.sk("sc")          # ours: the sold Supply Center's spot is free
            else:
                q0, _ = self.sk("pp")
                q, a = (q0[0] + 0.03 * (self.home[0] - q0[0]) / max(dist(q0, self.home), 1e-6), q0[1]), self.sk("pp")[1]
            if self.build(w, key, PP, q, a, gate=w.money >= COST[PP], prio=1):
                self.done["pp_more"] = self.t

    # ---------------------------------------------------------------- camping: 10:29-11:27
    def camp(self, w):
        t, money = w.t, w.money
        up_placed = self.armed()
        threat = self.threats(w)
        # the player (8 Nov, answers): "the only units he should make should be Humvees, and they are loaded with three missile defenders.
        # That is it ... that should be able to react to everything"; before the cannon only when the bot comes, after it steadily
        wfs, raxes = self.mine(w, WF, True), self.mine(w, RAX, True)
        hums = self.mine(w, HUMVEE)
        q_h = sum(1 for wf in wfs for k, i in w.queue_at(wf) if k == 1 and i == HUMVEE)
        reserve = 0 if up_placed else COST[UPLINK] if self.built_any(w, STRAT) else COST[STRAT] if "strat" not in self.done else 0
        n_h = len(hums) + q_h
        # Humvees and drop zones in turn, power ahead of both (the player on bat 1, 8 Nov: "it seems to have overspent on Humvees instead
        # of actually creating like Humvees with creating drop zones, and of course keeping itself online"; bat 1 had 15 Humvees and its
        # first drop zone at 13:07). Drop zone k is saved for once 2(k-1) Humvees are out, or 2k when the bot's army in view is bigger
        # than ours + $1500 (the spawn-0 test games: $7000-10000 of it stood in view from 3:31 and walked in at 5:20); the Command
        # Center ("after the second drop zone") once 4 are out; power() (rods, plants) goes first of all, with its own money check.
        calm = self.enemy_army_value(w) <= len(hums) * COST[HUMVEE] + len(w.mds_all) * COST[MD] + 1500
        sdz_turn = lambda k: n_h >= 2 * (k - 1) + (0 if calm else 2)
        # (the ladder) its drop zones: SW_LEVELS sdz of them; the Command Center after the second (the first when there is one)
        n_sdz = self.lv["sdz"]
        sdz_keys = ["sdz", "sdz2", "sdz3", "sdz4"][:n_sdz]
        nxt = next((k for k in range(1, n_sdz + 1) if sdz_keys[k - 1] not in self.done), None)
        cc_after = sdz_keys[min(n_sdz, 2) - 1] if n_sdz else None
        fb_ok = ("fb2" if self.lv["fb"] >= 2 else "fb1") in self.done
        if up_placed:
            if nxt is not None and sdz_turn(nxt):
                reserve = COST[SDZ] + (COST[FIREBASE] if nxt == 1 and self.lv["fb"] >= 2 and "fb2" not in self.done else 0)
            elif (cc_after is None or cc_after in self.done) and "cc2" not in self.done and not w.cc and n_h >= 4:
                reserve = COST[CC]
            if self.t - self.upcoming_t < 3.0:
                reserve += COST["rods"]          # a building waits for its power fix: that money comes before units
        if up_placed and self.lv.get("wf2") and "wf2" not in self.done and ("rax2" in self.done or not self.lv.get("rax2")):
            reserve = max(reserve, COST[WF] + (0 if self.built_any(w, SC) else COST[SC]))        # (L7 test games of 9 Nov: Humvees and MDs spent every dollar, $2000 never stood and the 2nd War Factory was never built)
        if threat:
            reserve = 0
        if up_placed or threat:
            for wf in wfs:
                if not w.queue_at(wf) and money - reserve >= COST[HUMVEE] + 3 * COST[MD] and len(hums) + q_h < self.lv["hum"]:
                    self.want(3 if threat else 6, B.Order("queue_unit", [wf], tmpl=HUMVEE), f"queue a Humvee ({len(hums)} out)",
                              key=("hum", w.ids[wf]), gap=2.0, then=lambda: self.mark("units1", w))
            # 3 MDs for every Humvee (out or being made)
            md_all = len(w.mds_all)
            q_mds = [sum(1 for k, i in w.queue_at(rx) if k == 1 and i == MD) for rx in raxes]
            q_all = sum(q_mds)
            want_md = 3 * (len(hums) + q_h)
            for rx, q_m in zip(raxes, q_mds):         # every Barracks (the top ladder levels have two)
                if "r3" in self.done and md_all + q_all < want_md and q_m < 2 and money - reserve >= COST[MD]:
                    self.want(4 if threat else 6, B.Order("queue_unit", [rx], tmpl=MD), f"queue an MD for a Humvee ({md_all}/{want_md})",
                              key=("md_more", w.ids[rx]), gap=1.5)
                    q_all += 1
            # "at later games, it should get the TOW upgrade" ($800): once the cannon stands and money is spare
            if wfs and self.late() and w.upgrade(TOW) == 0 and money >= 800 + 1500 and len(hums) >= 2:
                self.want(7, B.Order("queue_upgrade", [wfs[0]], tmpl=TOW), "queue the TOW upgrade (War Factory)", key="tow", gap=10.0,
                          then=lambda: self.mark("tow", w))
        self.board(w)
        if not up_placed:
            return
        # (the ladder, L6-L7) "to make it more difficult ... step up the units that we create": a second Barracks (its MDs twice as fast)
        # and at L7 a second War Factory, each on the nearest free spot beside the first one (the placement test), once the cannon is placed
        # a War Factory needs a Supply Center (the engine refuses it otherwise: the L7 games of 9 Nov, 12 refusals in a row on spots the placement
        # test passed); the script sold ours at 1:00, so the 2nd War Factory waits for a new one, beside the first War Factory
        wf2_wait = bool(self.lv.get("wf2") and "wf2" not in self.done and not self.built_any(w, SC))
        if wf2_wait and wfs and ("rax2" in self.done or not self.lv.get("rax2")):
            if "sc2" not in self.spot2:
                a0 = self.sk("sc")[1]
                self.spot2["sc2"] = (self.nearest_legal(w, SC, w.p(wfs[0]), a0, 0.12), a0)
            q, a0 = self.spot2["sc2"]
            if q is not None:
                self.build(w, "sc2", SC, q, a0, gate=money - reserve >= COST[SC], prio=5)
        for key, tmpl, first, cost in (("rax2", RAX, raxes, COST[RAX]), ("wf2", WF, wfs, COST[WF])):
            if key == "wf2" and not self.built_any(w, SC):
                continue
            if self.lv.get(key) and key not in self.done and first and (key == "rax2" or "rax2" in self.done or not self.lv.get("rax2")):
                if key not in self.spot2:
                    a0 = self.sk(key[:-1])[1]
                    self.spot2[key] = (self.nearest_legal(w, tmpl, w.p(first[0]), a0, 0.10), a0)
                q, a0 = self.spot2[key]
                if q is not None:
                    self.build(w, key, tmpl, q, a0, gate=money - reserve >= cost, prio=5)
        # 10:29 "even one more defense ... slightly in front of the strategy center"
        if self.lv["fb"] >= 2 and "fb1" in self.done and "fb2" not in self.done:
            q, a = self.sk("fb2")
            self.build(w, "fb2", FIREBASE, q, a, gate=money >= COST[FIREBASE], prio=4)
        # 10:48 "it can also make one supply drop zone" (needs the Strategy Center, -4 power: power() adds rods / a plant for it);
        # 11:03 "Occasionally build ... a supply drop zone": the next ones, one after the other (the ladder sets how many)
        if nxt is not None and (nxt > 1 or fb_ok) and (sdz_turn(nxt) or money >= COST[SDZ] + 1600) and (nxt == 1 or money >= COST[SDZ]):
            q = self.K.p(SDZ_SPOTS[nxt - 1])
            a = math.degrees(math.atan2(self.home[1] - q[1], self.home[0] - q[0]))
            self.build(w, sdz_keys[nxt - 1], SDZ, q, a, gate=money >= COST[SDZ] if nxt == 1 else True, prio=5 if nxt == 1 else 6)
        # 12:12 "we have to build back our command center"; the player's answer: "build it after the second drop zone"
        if "cc2" not in self.done and not w.cc and (cc_after in self.done if cc_after else n_h >= 4):
            self.build(w, "cc2", CC, self.home, self.cc_angle or 0.0, gate=money >= COST[CC], prio=5)
        # 11:03 "Occasionally build one more defense": one more Fire Base every xfb_gap s while money is spare (the ladder: up to xfb)
        if fb_ok and self.extra_fb < min(self.lv["xfb"], len(SK_EXTRA_FB)) and money >= COST[FIREBASE] + 1500 and \
                t - self.last.get("xfb", -1e9) > self.lv["xfb_gap"]:
            (x, y), a = SK_EXTRA_FB[self.extra_fb]
            key = f"fbx{self.extra_fb + 1}"
            if self.build(w, key, FIREBASE, self.K.p((x, y)), self.K.a(a), gate=True, prio=7):
                self.last["xfb"] = t
                self.extra_fb += 1

    def board(self, w):
        """MDs board the Humvees, 3 each (Humvees at home only); each MD gets the order once and again only if it stands idle"""
        free_md = [r for r in w.mds if w.ids[r] not in self.claimed and not w.enemy_half(r)]
        for h in self.mine(w, HUMVEE):
            room = 3 - int(w.contained[h])
            hid = w.ids[h]
            coming = [r for r in free_md if self.job.get(w.ids[r], (None,))[0] == ("board", hid)]
            if room <= 0 or w.enemy_half(h) or not free_md:
                continue
            grp = coming[:room] + sorted([r for r in free_md if r not in coming], key=lambda r: w.d(r, w.p(h)))[:max(0, room - len(coming))]
            free_md = [r for r in free_md if r not in grp]
            for r in grp:
                self.unit_job(4, w.ids[r], ("board", hid), B.Order("enter", [r], target_kind="entity", target_row=h), w.idle[r], gap=6.0)
            self.claimed.add(hid)

    # ---------------------------------------------------------------- the cannon: 11:36-12:37
    def enemy_defences(self, w):
        return [s for s in w.estruct if any(k in NAMES[w.tm[s]] for k in ("FireBase", "PatriotBattery")) and self.stale.get(w.ids[s], -1.0) < w.t]

    def enemy_army_centre(self, w):
        """the middle of the bot's biggest group of fighting units in view (the one with the most others within 0.06)"""
        units = [r for r in w.enemy if not w.struct[r] and (w.veh[r] or w.inf[r]) and "Drone" not in NAMES[w.tm[r]] and w.tm[r] != DOZER]
        if not units:
            return None, 0
        best = max(units, key=lambda r: sum(1 for k in units if w.d(k, w.p(r)) < 0.06))
        grp = [k for k in units if w.d(k, w.p(best)) < 0.06]
        return (float(np.mean([w.x[k] for k in grp])), float(np.mean([w.y[k] for k in grp]))), len(grp)

    def chain(self, w, first_q, pool, limit=0.17):
        """from first_q, drag on to the nearest buildings of pool while the path stays within the beam's reach"""
        seq, at, length, pool = [first_q], first_q, 0.0, list(pool)
        while pool and length < limit:
            nx = min(pool, key=lambda s: w.d(s, at))
            step = w.d(nx, at)
            if step > 0.12 or length + step > limit:
                break
            seq.append(w.p(nx))
            length += step
            at = w.p(nx)
            pool.remove(nx)
        return seq

    def shot_plan(self, w):
        """The player's shots (8 Nov, answers): 1st "the oils" and any second economy (drop zones) - dragged along his line "until the other
        end"; 2nd "We hit the army. You drive into the army and then try to kill everything and the production": its biggest group of
        units and a production building in one sweep; 3rd "on defenses" (if it has none we attack after the 2nd); later: army + production."""
        n = len(self.shots) + 1
        t = w.t
        # its army in our base when the cannon is ready: that army first, whatever the shot (his oils then wait for the next one). The
        # spawn-0 test games: $10000-14000 of it stood at our base from 5:00 and walked in while shot 1 went to its oils (taken over 8:22)
        thr = self.threats(w)
        tv = float(sum(COSTS[w.tm[r]] + 300.0 * float(w.contained[r]) for r in thr))
        if tv >= 3000.0:
            best = max(thr, key=lambda r: sum(1 for k in thr if w.d(k, w.p(r)) < 0.06))
            grp = [k for k in thr if w.d(k, w.p(best)) < 0.08]
            return [(float(np.mean([w.x[k] for k in grp])), float(np.mean([w.y[k] for k in grp])))], \
                f"its army in our base ({len(thr)} units, ${tv:.0f})"
        # a second economy: drop zones (and a GLA stash), or any derrick it holds (its Supply Center is its base's: no supplies here)
        econ = [s for s in w.estruct if self.stale.get(w.ids[s], -1.0) < t
                and any(k in NAMES[w.tm[s]] for k in ("SupplyDropZone", "SupplyStash"))] + \
            [d for d in w.derricks if w.rel[d] == 2 and (self.oil_shot or not w.enemy_half(d))]
        if not self.oil_shot:
            # his line over its 3 derricks (11:45-11:48), each point snapped to the derrick seen or remembered there: a derrick out of
            # view can drop out of the observation (the first test game), so his line itself is the fallback (it is drawn on them)
            known = [w.p(d) for d in w.derricks if w.enemy_half(d) and w.rel[d] != 0] + \
                [q for k, q in self.der_seen.items() if k not in self.der_dead]
            seq = []
            for q in (self.K.p(p) for p in SK_OIL_LINE):
                near = [p for p in known if dist(p, q) < 0.04]
                seq.append(min(near, key=lambda p: dist(p, q)) if near else q)
            if econ:
                seq += [w.p(s) for s in econ if dist(w.p(s), seq[-1]) < 0.12][:1]
            return seq, "the bot's oils" + (" and a drop zone" if len(seq) > len(SK_OIL_LINE) else "")
        if econ:                     # 12:37 "if we see any secondary economies ... when the super weapon is ready again, we kill them"
            return self.chain(w, w.p(econ[0]), econ[1:]), "its second economy"
        prod = [s for s in w.estruct if any(k in NAMES[w.tm[s]] for k in ("WarFactory", "Barracks", "Airfield", "AirField"))
                and self.stale.get(w.ids[s], -1.0) < t]
        defs = self.enemy_defences(w)
        if n >= 3 and defs:
            first = max(defs, key=lambda s: sum(1 for k in defs if w.d(k, w.p(s)) < 0.12))
            return self.chain(w, w.p(first), [s for s in defs if s != first]), "its defences"
        centre, k = self.enemy_army_centre(w)
        if centre is not None and prod:
            pb = min(prod, key=lambda s: w.d(s, centre))
            if dist(centre, w.p(pb)) <= 0.17:
                return [centre, w.p(pb)] + self.chain(w, w.p(pb), [s for s in prod if s != pb], 0.17 - dist(centre, w.p(pb)))[1:], \
                    f"its army ({k} units) and its {short(w.tm[pb])}"
            return [centre], f"its army ({k} units)"
        if prod:
            first = max(prod, key=lambda s: COSTS[w.tm[s]])
            return self.chain(w, w.p(first), [s for s in prod if s != first] + [s for s in w.estruct if s not in prod and s != first]), "its production"
        if centre is not None:
            return [centre], f"its army ({k} units)"
        if w.estruct:
            first = max(w.estruct, key=lambda s: COSTS[w.tm[s]])
            return self.chain(w, w.p(first), [s for s in w.estruct if s != first]), "its buildings"
        return None, None

    def beam_value(self, w, r, kind):
        """What one object of the bot is worth to the beam on a shot of this kind: its cost (a Humvee with 3 MDs inside: 700 + 3 x 300),
        raised for what the player named for the shot (his oils and any drop zone; the army and the production; the defences)."""
        tm = int(w.tm[r])
        nm = NAMES[tm]
        v = float(COSTS[tm]) + 300.0 * float(w.contained[r])
        oils = kind.startswith("the bot's oils")
        if tm == DERRICK or "SupplyDropZone" in nm or "SupplyStash" in nm:
            return max(v, 2500.0) * (3.0 if oils else 1.5)
        if "FireBase" in nm or "PatriotBattery" in nm:
            return max(v, 1000.0) * (3.0 if "defences" in kind else 1.0)
        if any(k in nm for k in ("WarFactory", "Barracks", "Airfield", "AirField")):
            return v * (1.0 if oils else 1.5)
        return v * (1.5 if "army" in kind and not w.struct[r] else 1.0)

    @staticmethod
    def alive_enemy(w, uid) -> bool:
        """still the bot's and alive: a destroyed derrick stays in the observation with its id, neutral (relation 3) at hp 0 (bat 1's
        replay; the first beam_pick version stayed on the first dead derrick for the rest of the beam)"""
        r = w.row.get(uid)
        return r is not None and w.rel[r] == 2 and float(w.hp[r]) > 0.001

    def beam_pick(self, w, b):
        """The beam's next target (the player on bat 1, 8 Nov: "It should try to kill all units, not just attack once and be done. It should
        be chasing literally Humvees and just getting as much as possible out of that first particle"; "It should fire at the firebase.
        Since the firebase is dead, go on to the next thing. There was a production center close by ... then ... the next thing as far
        as much as possible"): of all the bot's things the beam can still reach in the time left (units in view, not flying; buildings
        seen or remembered; the points of his oil line nothing was seen on), the one with the most value per second: the value of
        everything within the beam's damage radius of it / (drive time + 0.7 s)."""
        R, spd = w.wu(44.0), w.wu(FAST)
        rem = BEAM_LAND + BEAM_FIRE - (w.t - b["t0"])
        pts = [(w.p(r), self.beam_value(w, r, b["kind"]), ("row", w.ids[r])) for r in w.enemy_known
               if w.ids[r] not in b["done"] and float(w.hp[r]) > 0.001 and (w.struct[r] or (not w.ghost[r] and not w.air[r]))
               and "Drone" not in NAMES[w.tm[r]] and "Flaming" not in NAMES[w.tm[r]]]
        pts += [(q, 7500.0, ("pt", i)) for i, (q, cov) in enumerate(b["virt"]) if cov < 2.6]      # a derrick on his oils shot
        if not pts:
            return None
        xy = np.array([p[0] for p in pts])
        val = np.array([p[1] for p in pts])
        best, best_s = None, 0.0
        for q, _, key in pts:
            travel = dist(b["pos"], q) / spd
            if travel > rem - 0.4:
                continue
            s = float(val[np.hypot(xy[:, 0] - q[0], xy[:, 1] - q[1]) < R].sum()) / (travel + 0.7)
            if s > best_s:
                best, best_s = key, s
        return best

    def cannon(self, w):
        """Fire when ready (3 s after the clock shows ready: at once the engine refused it in the first test game, the antenna was still
        rising) and drive the beam for all of its 10 s. Buildings take the beam at 200% (StructureArmor): 800 per second inside its
        damage radius (beam 26 wide x 3.4 / 2 = ~44 units), so a 2000 hp derrick needs ~2.5 s of it; units die in under a second.
        The beam lands on the shot's first aim (shot_plan), then goes for one target at a time (beam_pick): it chases it at the fast
        drive (an order every decision, under 0.5 s apart: 40 units/s) until it is dead, then at once the next, until the beam ends."""
        ups = self.mine(w, UPLINK, True)
        if not ups:
            return
        up = ups[0]
        t = w.t
        if self.beam is None:
            # on low power the cannon cannot fire (its button is off) and its clock reads ready: the 40-game measurement of 9 Nov, spawn
            # 1 seed 3011: the uplink stood at 4:51 on 5 power made v 13 used, 8 orders refused until the second plant stood at 5:20;
            # so: power, and the engine's own answer for the button (True when the engine gives none)
            if (w.power(P_CANNON) < 0.999 or self.scal(w, "power_made") < self.scal(w, "power_used")
                    or not w.obs.can(up, B.ORDER["power_at_location"])):
                self.ready_since = None
                return
            self.ready_since = getattr(self, "ready_since", None) or t
            if t - self.ready_since < 3.0:
                return
            seq, kind = self.shot_plan(w)
            if not seq:
                if self.due("noshot", 30.0):
                    self.last["noshot"] = t
                    self.note("the cannon is ready, but nothing of the bot is known: scanning first")
                return
            aim = seq[0]
            n = len(self.shots) + 1

            seen = [w.p(r) for r in w.enemy_known]
            virt = [[q, 0.0] for q in seq if not any(dist(q, p) < 0.03 for p in seen)]

            def sent():
                self.oil_shot = self.oil_shot or kind.startswith("the bot's oils")
                self.beam = {"t0": self.t, "pos": aim, "aim": aim, "last": self.t + BEAM_LAND, "n": n, "kind": kind, "virt": virt, "cur": None,
                             "done": set(), "cov": {}, "hp0": {}, "under": {}, "gone": {}, "trail": [], "picks": 0, "pick_t": 0.0, "pick_d": 0.0}
                self.shots.append((round(self.t, 1), [tuple(round(v, 3) for v in p) for p in seq], kind, self.beam["trail"]))
                self.mark(f"shot{n}", w)

                def refused():
                    self.beam = None
                    self.shots.pop()
                    self.ev.pop(f"shot{n}", None)          # not fired: no shot event
                    self.money_ev.pop(f"shot{n}", None)
                return refused
            self.want(0, B.Order("power_at_location", [up], target_kind="point", x=aim[0], y=aim[1], power=P_CANNON),
                      f"FIRE the Particle Cannon (shot {n}) at {kind}: aim ({aim[0]:.3f},{aim[1]:.3f})" +
                      (", then " + " -> ".join(f"({p[0]:.3f},{p[1]:.3f})" for p in seq[1:]) if len(seq) > 1 else ""),
                      key=("fire", n), gap=3.0, then=sent)
            return
        b = self.beam
        el = t - b["t0"]
        if el > BEAM_LAND + BEAM_FIRE + 1.5:
            # a kill counts once, and only if it is still gone now (things flicker in and out of the observation near the beam)
            k = [x for uid, x in b["gone"].items() if not self.alive_enemy(w, uid)]
            by = {}
            for _, nm, _v in k:
                by[nm] = by.get(nm, 0) + 1
            self.note(f"shot {b['n']}: the beam is over after {b['picks']} targets; seen dying under it: "
                      + (", ".join(f"{c} {nm}" for nm, c in sorted(by.items(), key=lambda kv: -kv[1])) + f" (${sum(v for _, _, v in k):.0f})"
                         if k else "nothing in view"))
            self.shot_kills[b["n"]] = [[tk, nm, v] for tk, nm, v in k]
            self.beam = None
            return
        if el < BEAM_LAND:
            return
        dt = max(0.0, t - b["last"])
        b["last"] = t
        R = w.wu(44.0)
        las = [r for r in np.flatnonzero(w.rel == 0) if int(w.tm[r]) in ORBITAL]
        if las:                                      # our own beam object, when in the observation
            b["pos"] = w.p(las[0])
        else:                                        # else driven at the fast speed toward its destination
            step, d = w.wu(FAST) * dt, dist(b["pos"], b["aim"])
            b["pos"] = b["aim"] if d <= step else (b["pos"][0] + (b["aim"][0] - b["pos"][0]) * step / d,
                                                   b["pos"][1] + (b["aim"][1] - b["pos"][1]) * step / d)
        if not b["trail"] or t - b["trail"][-1][0] >= 0.5:
            b["trail"].append((round(t, 1), round(b["pos"][0], 3), round(b["pos"][1], 3)))
        # kills (the log's count; the replay check counts the truth): a thing of the bot under the beam at the last decision, gone now
        under = {w.ids[r]: (short(w.tm[r]), float(COSTS[w.tm[r]]) + 300.0 * float(w.contained[r])) for r in w.enemy
                 if dist(w.p(r), b["pos"]) < 1.3 * R and "Flaming" not in NAMES[w.tm[r]]}
        for k, (nm, v) in b["under"].items():
            if not self.alive_enemy(w, k) and k not in b["gone"]:
                b["gone"][k] = (round(t, 1), nm, v)
                b["done"].add(k)
        b["under"] = under
        # a point of his oil line is settled once a building is in view on it: a live derrick there is a target of its own, a dead
        # one stays in view neutral at hp 0 (the first version of this beam spent 2.7 s on the spot of a derrick it had just killed)
        vis = [w.p(r) for r in np.flatnonzero(w.struct & ~w.ghost)]
        for v in b["virt"]:
            if v[1] < 2.6 and any(dist(v[0], p) < 0.03 for p in vis):
                v[1] = 2.6
        cur = b["cur"]
        if cur is not None and cur[0] == "row":
            r = w.row.get(cur[1])
            if not self.alive_enemy(w, cur[1]) or cur[1] in b["done"]:
                cur = None                           # dead (or gone from view): the next one at once
            elif dist(b["pos"], w.p(r)) >= R and t - b["pick_t"] >= 2.0 and \
                    dist(b["pos"], w.p(r)) > b["pick_d"] - 0.5 * w.wu(FAST) * (t - b["pick_t"]):
                b["done"].add(cur[1])                # chased 2 s closing in at under half the beam's speed (a Humvee outruns it): the next
                cur = None
            else:
                q = w.p(r)
                if dist(b["pos"], q) < R:
                    cv = b["cov"][cur[1]] = b["cov"].get(cur[1], 0.0) + dt
                    hp0 = b["hp0"].setdefault(cur[1], float(w.hp[r]))
                    # a remembered building out of view: done after 2.6 s under the beam (a 2000 hp derrick); anything that has lost no
                    # health after 3 s under it is not taking the beam
                    if (w.ghost[r] and cv >= 2.6) or (cv >= 3.0 and float(w.hp[r]) >= hp0 - 1e-3):
                        b["done"].add(cur[1])
                        cur = None
                elif dist(b["pos"], q) / w.wu(FAST) > BEAM_LAND + BEAM_FIRE - el - 0.4:
                    cur = None                       # it ran out of the beam's reach
        elif cur is not None:                        # a point of his oil line nothing was seen on: 2.6 s of beam
            v = b["virt"][cur[1]]
            if dist(b["pos"], v[0]) < R:
                v[1] += dt
            if v[1] >= 2.6:
                cur = None
        if cur is None:
            cur = self.beam_pick(w, b)
            if cur is not None:
                b["picks"] += 1
                b["pick_t"] = t
                b["pick_d"] = dist(b["pos"], w.p(w.row[cur[1]]) if cur[0] == "row" else b["virt"][cur[1]][0])
                if cur[0] == "row":
                    r = w.row[cur[1]]
                    self.note(f"shot {b['n']}, {el - BEAM_LAND:.1f} s into the beam: on to the {short(w.tm[r])} @({w.x[r]:.3f},{w.y[r]:.3f})")
                else:
                    self.note(f"shot {b['n']}, {el - BEAM_LAND:.1f} s into the beam: on to his oil line point "
                              f"({b['virt'][cur[1]][0][0]:.3f},{b['virt'][cur[1]][0][1]:.3f})")
        b["cur"] = cur
        if cur is not None:
            b["aim"] = w.p(w.row[cur[1]]) if cur[0] == "row" else b["virt"][cur[1]][0]
        aim = b["aim"]
        if b.get("over"):
            return

        def steered():
            def refused():
                if self.t - b["t0"] >= BEAM_LAND + BEAM_FIRE - 1.0:
                    b["over"] = True        # the beam has ended: no more drive orders (the lost game sp1 3011: 15 refused at the end)
            return refused
        self.want(0, B.Order("power_override_destination", [up], target_kind="point", x=aim[0], y=aim[1]), key="steer", gap=0.0, then=steered)
        self.mark(f"drag{b['n']}", w)

    # ---------------------------------------------------------------- scans: 11:53-12:37
    def scans(self, w):
        """"build back our command center and scan its base continuously, and then use also the strategy center, like intelligence
        scan as well": the Spy Satellite whenever ready (its oils before the first shot, then its base, then where a second economy
        could be), CIA Intelligence whenever ready once the cannon stands"""
        t = w.t
        if not self.late():
            return
        ccs = [r for r in w.cc if w.built[r]]
        if ccs and w.power(P_SAT) >= 0.999:
            es, oc = self.es, self.oil_centre
            pts = [oc, es, (es[0] + 0.12 * (oc[0] - es[0]) * -1 + 0.0, es[1]), ((es[0] + oc[0]) / 2, (es[1] + oc[1]) / 2), (0.5, 0.5)]
            if w.power(P_CANNON) >= 0.85:
                seq, _ = self.shot_plan(w)
                q = seq[0] if seq else oc
            else:
                q = clip01(pts[self.scan_i % len(pts)])
            self.want(3, B.Order("power_at_location", [ccs[0]], target_kind="point", x=q[0], y=q[1], power=P_SAT),
                      f"Spy Satellite on the bot @({q[0]:.2f},{q[1]:.2f})", key="sat", gap=5.0,
                      then=lambda: (setattr(self, "scan_i", self.scan_i + 1), self.mark("scan_bot1", w)))
        strat = self.mine(w, STRAT, True)
        # CIA (5 min reload) kept for the shots that need to see its army and defences (2nd on), and for the attack
        if strat and w.power(P_CIA) >= 0.999 and ((self.shots and w.power(P_CANNON) >= 0.95) or self.phase == "attack"):
            self.want(3, B.Order("power", [strat[0]], power=P_CIA), "CIA Intelligence (the Strategy Center)", key="cia", gap=10.0,
                      then=lambda: self.mark("cia1", w))

    # ---------------------------------------------------------------- Rangers: our 3 oils, then they guard them (camping)
    def home_rangers(self, w):
        save = w.estruct
        w.estruct = [s for s in save if not w.enemy_half(s)]          # no walks to capture the bot's buildings: we camp
        try:
            self.rangers(w)
        finally:
            w.estruct = save

    # ---------------------------------------------------------------- the army: hold the front, answer anything inside, attack when it is time
    def army_rows(self, w):
        return [r for r in np.flatnonzero((w.rel == 0) & ~w.inside & ~w.struct)
                if int(w.tm[r]) in (CRUSADER, TOMAHAWK, HUMVEE) or (int(w.tm[r]) == MD and w.ids[r] not in self.done.get("md_keep", ()))]

    def enemy_army_value(self, w):
        return float(sum(COSTS[w.tm[r]] for r in w.enemy if not w.struct[r] and (w.veh[r] or w.inf[r] or w.air[r])
                         and "Drone" not in NAMES[w.tm[r]] and w.tm[r] != DOZER))

    def threats(self, w):
        mine = np.flatnonzero((w.rel == 0) & w.struct)
        out = []
        for r in w.enemy:
            if w.struct[r] or "Drone" in NAMES[w.tm[r]] or not (w.veh[r] or w.inf[r] or w.air[r]):
                continue
            if w.d(r, self.home) < 0.33 or any(w.d(r, w.p(s)) < 0.12 for s in mine):
                out.append(r)
        return out

    def army(self, w):
        t = w.t
        v = self.enemy_army_value(w)
        self.army_hi = [(tt, vv) for tt, vv in self.army_hi if t - tt < 150.0] + [(t, v)]
        seen = max(vv for _, vv in self.army_hi)
        rows = self.army_rows(w)
        ours = sum(COSTS[w.tm[r]] for r in rows)
        veh = [r for r in rows if w.veh[r]]
        threat = self.threats(w)
        if threat:
            self.mark("defend1", w, f"the bot comes: {len(threat)} of its units at our base")
        # the player (8 Nov, answers): "if there are no defenses, we attack immediately [after the second shot]. If there is defenses, we wait
        # for the third shot and hit the defense ... after the third shot, that is 100% we have to go in"
        if self.phase != "attack" and self.beam is None:
            n = len(self.shots)
            defs = self.enemy_defences(w)
            if (n >= 2 and not defs) or n >= 3:
                self.set_phase("attack")
                self.mark("attack", w, f"ATTACK after shot {n} ({'no defences known' if not defs else 'the defences were shot'}): {len(veh)} Humvees, "
                                       f"army ${ours:.0f} v the most seen of the bot's ${seen:.0f}")
        front = self.K.p(SK_FRONT)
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
                cand = [s for s in w.estruct if self.stale.get(w.ids[s], -1.0) < t]
                b = w.near(cand, me)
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

    # ---------------------------------------------------------------- Dozers between jobs: finish, repair, wait in the corners
    def place(self, w, tmpl, q, ang, key):
        """His spot; once the game refused it, the nearest spot the placement test passes with the same facing, searched ever wider (0.06,
        0.12, 0.20); None when there is none (the canary game of 9 Nov, spawn 0 seed 3001: no legal spot within 0.06 of the old Command
        Center's, so the refused spot was asked for again every 1.6 s, 524 times in 8 minutes, and the Command Center never stood)"""
        if (key, round(q[0], 3), round(q[1], 3)) not in self.spots_failed:
            return q
        ex = [(s[1], s[2]) for s in self.spots_failed if s[0] == key]
        for rad in (0.06, 0.12, 0.20):
            # (L7 test games, 9 Nov: the 2nd War Factory's spot sat where the placement test passes but the engine refuses; the 0.004 steps
            # beside it were all refused too, 5-7 times) every refusal widens the ring around the failed spots that is skipped
            r = self.nearest_legal(w, tmpl, q, ang, rad, exclude=ex, excl_r=0.003 + 0.012 * (len(ex) - 1))
            if r is not None:
                return r
        if self.due("noplace_" + key, 60.0):
            self.last["noplace_" + key] = self.t
            self.note(f"{short(tmpl)}: no legal spot within 0.20 of ({q[0]:.3f},{q[1]:.3f}) left")
        return None

    def deep_spot(self):
        """deep in our base: 0.03 behind where our Command Center stood, away from the bot's start"""
        (hx, hy), (ex, ey) = self.home, self.es
        d = max(math.hypot(hx - ex, hy - ey), 1e-6)
        return clip01((hx + 0.03 * (hx - ex) / d, hy + 0.03 * (hy - ey) / d))

    def tied_site(self, w, uid):
        """the row of the unfinished building this Dozer was sent to build, else None"""
        for k, v in self.done.items():
            if isinstance(k, str) and k.startswith("builder_") and v == uid:
                r = w.row.get(self.done.get("sid_" + k[len("builder_"):]))
                if r is not None and not w.built[r]:
                    return r
        return None

    def calm_at(self, w, q, rad):
        return not any(w.d(e, q) < rad for e in self.danger)

    def dozer_safety(self, w):
        """The player (9 Nov, on the 40-game measurement, where both Dozers died by 4:00 in one game with the Command Center sold): "a,
        dozer try to run away ... but generally, dozers should not be exposed just sitting at the entrance for example" (and Dozer hunting
        after a Command Center sell is a genuine strategy for the bot to learn: no more protection than that). A Dozer runs from the bot's
        fighting units within R_FLEE to the safest of: deep in our base, the cannon's corner, his two corners; once none is within R_CALM of
        it and of the building it left for 3 s, it goes back to that building."""
        self.danger = [r for r in w.enemy if not w.struct[r] and (w.veh[r] or w.inf[r] or w.air[r])
                       and not any(h in NAMES[w.tm[r]] for h in HARMLESS)]
        R1, R2 = w.wu(R_FLEE), w.wu(R_CALM)
        for r in w.dozers:
            uid = w.ids[r]
            p = w.p(r)
            near = [e for e in self.danger if w.d(e, p) < R1]
            if near:
                first = uid not in self.fleeing
                self.fleeing[uid] = w.t
                cands = [self.deep_spot()] + ([self.corner_up[0]] if self.corner_up else []) + [self.K.p(c) for c in SK_CORNERS]
                score = lambda c: min(w.d(e, c) for e in near) - 0.5 * dist(p, c)
                q = max(cands, key=score)
                if min(w.d(e, q) for e in near) <= min(w.d(e, p) for e in near):
                    cx, cy = np.mean([w.p(e) for e in near], 0)          # every spot is nearer them: straight away from them
                    d = max(math.hypot(p[0] - cx, p[1] - cy), 1e-6)
                    q = clip01((p[0] + 0.08 * (p[0] - cx) / d, p[1] + 0.08 * (p[1] - cy) / d))
                kinds = sorted({short(w.tm[e]) for e in near})
                self.unit_job(1, uid, ("flee", round(q[0], 2), round(q[1], 2)), B.Order("move", [r], target_kind="point", x=q[0], y=q[1]),
                              w.idle[r], gap=2.0, note=f"Dozer {self.role_name(uid)} runs from {len(near)} of the bot's units ({', '.join(kinds)}) "
                                                       f"to ({q[0]:.3f},{q[1]:.3f})")
                if first:
                    self.mark("dozer_flee1", w)
                continue
            if uid not in self.fleeing:
                continue
            site = self.tied_site(w, uid)
            if not self.calm_at(w, p, R2) or (site is not None and not self.calm_at(w, w.p(site), R2)):
                self.fleeing[uid] = w.t
            if w.t - self.fleeing[uid] < 3.0:
                self.claimed.add(uid)            # it stays away meanwhile: no job sends it back into them
                continue
            del self.fleeing[uid]
            if site is not None and w.ok("resume_construction", r, site):
                self.unit_job(2, uid, ("resume", w.ids[site]), B.Order("resume_construction", [r], target_kind="entity", target_row=site), True,
                              gap=3.0, note=f"Dozer {self.role_name(uid)} goes back to the unfinished {short(w.tm[site])} (the bot's units are gone)")

    def dozer_upkeep(self, w):
        t = w.t
        mine_s = np.flatnonzero((w.rel == 0) & w.struct)
        for r in w.dozers:
            uid = w.ids[r]
            if uid in self.claimed or w.busy[r]:
                continue
            if self.tied(w, uid):
                # (9 Nov) its building is unfinished and it stands idle (a run from the bot's units ended elsewhere): back to it once calm
                s = self.tied_site(w, uid)
                if s is not None and w.idle[r] and self.calm_at(w, w.p(s), w.wu(R_CALM)) and w.ok("resume_construction", r, s):
                    self.unit_job(3, uid, ("resume", w.ids[s]), B.Order("resume_construction", [r], target_kind="entity", target_row=s), True, gap=3.0,
                                  note=f"Dozer {self.role_name(uid)} goes back to its unfinished {short(w.tm[s])}")
                continue
            # a building of ours left unfinished (and no fight at it): back to it
            todo = [s for s in mine_s if not w.built[s] and not w.has_builder[s] and w.d(s, w.p(r)) < 0.5 and w.ok("resume_construction", r, s)
                    and self.calm_at(w, w.p(s), w.wu(R_CALM))]
            if todo:
                s = min(todo, key=lambda k: w.d(k, w.p(r)))
                self.unit_job(3, uid, ("resume", w.ids[s]), B.Order("resume_construction", [r], target_kind="entity", target_row=s), w.idle[r], gap=3.0,
                              note=f"Dozer {self.role_name(uid)} goes back to the unfinished {short(w.tm[s])}")
                continue
            # (ours) a damaged building with no enemy near: repair it
            hurt = [s for s in mine_s if w.built[s] and w.hp[s] < 0.7 and not [e for e in w.enemy if w.d(e, w.p(s)) < 0.10]
                    and w.ok("repair", r, s)]
            if hurt:
                s = min(hurt, key=lambda k: w.hp[k])
                self.unit_job(5, uid, ("repair", w.ids[s]), B.Order("repair", [r], target_kind="entity", target_row=s), w.idle[r], gap=4.0,
                              note=f"Dozer {self.role_name(uid)} repairs the {short(w.tm[s])} ({w.hp[s]:.0%})")
                continue
            # 8:16 "Each one of them is going to move back into corners here or here"
            if self.phase in ("charge", "camp", "attack"):
                c = self.corner_up[0] if self.corner_up else self.K.p(SK_CORNERS[0])
                hm = (c[0] + 0.04 * (self.home[0] - c[0]) / max(dist(c, self.home), 1e-6), c[1] + 0.04 * (self.home[1] - c[1]) / max(dist(c, self.home), 1e-6))
                if w.d(r, hm) > 0.05:
                    self.unit_job(9, uid, ("corner", (round(hm[0], 2), round(hm[1], 2))), B.Order("move", [r], target_kind="point", x=hm[0], y=hm[1]),
                                  w.idle[r], gap=8.0)
            elif self.phase == "tech":
                # (9 Nov) the player: "dozers should not be exposed just sitting at the entrance": an idle Dozer waits deep in the base (the
                # measurement's spawn 0 seed 3019: Dozer B stood at its Fire Base at the entrance from 2:18 and died there)
                q = self.deep_spot()
                if w.d(r, q) > 0.05:
                    self.unit_job(9, uid, ("park", (round(q[0], 2), round(q[1], 2))), B.Order("move", [r], target_kind="point", x=q[0], y=q[1]),
                                  w.idle[r], gap=8.0, note=f"Dozer {self.role_name(uid)} waits deep in the base @({q[0]:.3f},{q[1]:.3f})")


# ---------------------------------------------------------------- one game
def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m bot.scripted_superweapon")
    ap.add_argument("--spawn", type=int, default=1, help="1 = the player's seat in his games (top right); 0 = the seat he drew the sketch for")
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--level", type=int, default=None, choices=sorted(SW_LEVELS), help="the super weapon ladder (SW_LEVELS); default: L5, the script as it was")
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--slow", type=float, default=None, help="seconds of delay on every move (the slowness toolkit)")
    ap.add_argument("--knobs", default="", help='single strategy changes on top of --level, JSON: {"bombard": true}')
    ap.add_argument("--policy", default=O.POLICY)
    ap.add_argument("--exe", default=O.EXE)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--max-commit", type=float, default=78.0)
    ap.add_argument("--takeover-model", default="", help="the WarRoom bot that takes our seat if the plan is lost (default: the latest gated "
                    "main-line checkpoint in LINEAGE.json, else rlnp0_s25200); 'none' = no take-over")
    ap.add_argument("--test-takeover-at", type=float, default=None)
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
    import torch
    torch.set_num_threads(int(os.environ.get("WARROOM_TORCH_THREADS", "2" if os.name == "nt" else "1")))
    os.environ["WARROOM_TRAINER_EXE"] = a.exe
    from bot.eval_games import one
    from bot.online import game_env
    from bot.imitate import Policy
    from bot.policy_flags import roll_flags
    from bot import ladder
    tag = f"sw_s{a.spawn}_{a.seed}" + (f"_L{a.level}" if a.level not in (None, SW_DEFAULT) else "") + (f"_slow{a.slow:g}" if a.slow else "") + ("_knobs" if a.knobs else "")
    work = os.path.join(a.out, time.strftime("%Y-%m-%d_%H%M") + "_" + tag)
    os.makedirs(work, exist_ok=True)
    drill = {"title": "Your Script v Bot s25200", "map": O.MAP, "faction": "FactionAmerica", "observer": True, "end_on_win": True,
             "cash": 10000, "max_s": a.minutes * 60, "seed": a.seed, "you_slot": 0, "holograms": False, "steps": [],
             "session": os.path.join(work, f"{tag}.session.json"),
             "bots": [{"slot": 1, "faction": "FactionAmerica", "start": a.spawn, "color": 1},
                      {"slot": 2, "faction": "FactionAmerica", "start": 1 - a.spawn, "color": 2}]}
    tk = O.takeover_model(a.takeover_model, a.policy)
    bot = SuperweaponBot(spawn=a.spawn, takeover_model=tk, takeover_at=a.test_takeover_at, seed=a.seed + 1, sw_level=a.level, slow=a.slow,
                        knobs=json.loads(a.knobs) if a.knobs else None)
    bot.note(f"level {bot.sw_level}, slow {bot.slow:g} s: {bot.lv}")
    bot.note(f"take-over model: {tk or 'none'}")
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
           "seed": a.seed, "spawn": a.spawn, "level": bot.sw_level, "level_cfg": bot.lv, "exe": a.exe, "minutes": a.minutes, "takeover_model": tk, "test_takeover_at": a.test_takeover_at,
           "events": bot.ev, "money_at": bot.money_ev, "shots": bot.shots, "shot_kills": bot.shot_kills, "derricks_gone": bot.der_dead, "min_power_margin": bot.min_power,
           "built": r.get("built"), "units_lost": r.get("units_lost"), "units_destroyed": r.get("units_destroyed"),
           "buildings_lost": r.get("buildings_lost"), "buildings_destroyed": r.get("buildings_destroyed"), "replays": reps}
    with open(os.path.join(work, "result.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    with open(os.path.join(work, "script_log.txt"), "w", encoding="utf-8") as f:
        for tt, ph, txt in bot.log:
            f.write(f"{int(tt // 60)}:{tt % 60:04.1f} [{ph}] {txt}\n")
    print(json.dumps({k: v for k, v in res.items() if k != "sides"}, indent=1))
    print("work", work)
    return 0


if __name__ == "__main__":
    sys.exit(main())
