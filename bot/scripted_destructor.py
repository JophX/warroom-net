"""The Destructor (9 Nov 2026; league name destructor): a scripted bot that kills the bot's oils with Colonel Burton's timed demo charges,
flown in by Chinook round the map's edge while a Humvee full of MDs and Rangers attacks the front of its base as the distraction; then
it camps like the super weapon bot (defences, drop zones, army). USA v USA. The player's sketch: C:\\WarRoomBot\\scripted\\sketches\\
Distructor\\ (brief.md: the build order with coordinates, spawn 1 frame; A.png); his voice: C:\\WarRoomBot\\scripted\\sketches\\session
2026-11-09-11-52\\ (transcript.json, the spec).

His words (the recording of 9 Nov, 12:42):
  "it's the same build order that we are starting that is standard ... Barracks ... Supply Center ... And then War Factory"
  "What we should make from the barracks ... two missile defenders, and then three ranges, and then the capture upgrade. That means that
  we have two missile defenders before we capture our oil"
  "we're selling the Command Center, we're selling Supply Center, we're making two missile defenders, and we're making a war factory,
  and then getting [a Humvee] ... and then we're going to load up the two missile defenders into the [Humvee] ... after the war factory
  is done, we drop down the [Strategy Center] ... we're going to grab these units as well, the ranges ... So our [Humvee] has all
  ... the three ranges and two missile defenders, it comes close to the enemy base"
  "we queue up immediately after the [Strategy] Center is done ... a [Colonel Burton] ... put it into a Chinook ... move it here, and
  here, and stand around here [round the map's edge] ... And then we ... grab our [Humvee] that's loaded ... and stand in front of the
  enemy base, and evacuate all our units and start attacking whatever's here. So we laser lock any [vehicles], we start attacking if
  there is a defense, we attack that, but ... at the exact same time, when this one starts attacking, this other Chinook moves into
  the base to the oil and starts planting bombs ... we are planting a timed demo charge, because then ... if our [Burton] dies, the
  demo charge will still go off ... once we drop, we immediately leave the [Burton], move back our Chinook ... and comes back here
  next to the barracks"
  "if the [Burton] dies immediately, we load it up again, we queue up another [Burton] again to kill the other oils, and again we make
  this kind of destruction, we build units again, same composition ... maybe even more this time ... double ... and then we attack, we
  do the same thing again"
  "once we've [killed] all the oils, the Chinook is back into our base, it's just chilling there ... it's the same idea as the super
  weapon one, but ... cheaper ... the [Burton] costs like 1500 ... once we come back into our base, we just [build] some fire bases,
  and then the highest level of course is just going to be building a crazy number of defenses ... and create a few drop zones, again,
  it's the same strategy as the one that's camping the super weapon ... at the highest level, we are making a lot of defenses, and we
  are making a lot of army, and at the lower level ... we are making decisions slower ... and we are making more money"

His words after his game of 9 Nov 16:32 (level 3):
  "it's not killing the oil, it's not planting the bombs on the oil. I think it's pulling away the [Burton] too fast. We only managed to
  plant ... on the last oil ... pulling away the [Burton] before it plan[ts] ... and also it's not attacking with all of its units. Again,
  we are using the same protocol as the previous. The other AIs that just keep pushing in, and we have this composition of rangers in front
  and missile defenders protecting them. The same composition ... after you evacuate. They all move together in unison and attack
  everything together, and everything that comes into view, we switch targets and attack everything that is kind of attacking us"

How it plays (the base is the super weapon bot's: its frame and spawn mirroring, build(), the opening, selling the Supply Center and the
Command Center once the War Factory stands, the Strategy Center, Bombardment, its Fire Base, power upkeep, the Dozers' safety, the
Rangers on our oils, and after the oils its camp: Humvees with MDs, drop zones, more Fire Bases):
  1. The opening as drawn (brief.md, spawn 1; mirrored at spawn 0). Barracks: 2 MDs, 3 Rangers, the capture upgrade.
  2. The raid team: a Humvee from the War Factory takes the 2 MDs and the 3 Rangers; the Rangers capture our oils first (the base's
     one Ranger per derrick), then board. Raids after the first: double (2 Humvees, 4 MDs, 6 Rangers) at the top level.
  3. Colonel Burton (Barracks, once the Strategy Center stands; $1500) boards the free Chinook (kept from the sold Supply Center), which
     flies his route round the map's edge and waits there. The loaded Humvees leave when the Chinook does (the edge route is longer, so
     both are in place about together), drive to the front of its base and empty; from there the team pushes in with the push protocol
     (bot/scripted_push.py, as the Flashbang rusher's army): Rangers and Humvees in front, MDs behind them, all together, at its nearest
     building and on, every unit on what threatens them first, MDs never chasing out of their place. The moment they are out, the
     Chinook flies to its oils, drops Burton and flies home by his return route to the Barracks. Burton plants a timed charge on each
     oil in turn (one kills an oil: the game's data below), left alone from the moment he reaches an oil until the game shows the plant
     done (he walks off on his own after planting).
  4. Burton dead with oils left: a new Burton and a new team, and again. Every oil of its seen gone: the camp (the super weapon bot's).
Levels (DS_LEVELS): 3 = the top (default): teams double after the first raid; the camp: many Fire Bases, 32 Humvees, 2 Barracks, 2
War Factories, 2 drop zones. 2 = the middle: the same team every raid; one decision a second instead of 7.5 ("decisions slower"); the
camp: fewer defences and Humvees, 3 drop zones ("more money").

Our additions, each logged when it acts:
  1. A Burton whose charge has not killed its oil 25 s later plants again; he walks on to the next oil after planting.
  2. No Chinook left (the Supply Center is sold): a new Supply Center (its free Chinook) while oils are left.
  3. The team goes without the rest (3+ aboard) TEAM_WAIT_S after Burton is on his way.
  4. No team coming ALONE_S after Burton reached his point: he goes in alone.
  5. A raid Humvee hit hard (half its health) or held up 60 s empties where it is.

    python -m bot.scripted_destructor --spawn 1 --seed 3001 [--level 3]      # one lockstep game v the main bot
    python -m bot.scripted_destructor --human --level 3 --you-spawn 1         # you v the Destructor
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import bridge as B  # noqa: E402
from bot import scripted_opus as O  # noqa: E402
from bot import scripted_dozerhunter as DH  # noqa: E402
from bot.scripted_oilkiller import OilKillerBot  # noqa: E402
from bot.scripted_opus import MD, RANGER, RAX, SC, TID, WF, clip01, dist, short, unit  # noqa: E402
from bot.scripted_superweapon import COST, FIREBASE, HUMVEE, P_BOMBARD, STRAT, SW_LEVELS, SuperweaponBot  # noqa: E402
from bot.scripted_push import PushMixin  # noqa: E402

CHINOOK = O.CHINOOK
BURTON = TID["AmericaInfantryColonelBurton"]
BURTON_COST = 1500
P_TIMED = 33                     # powers.json: SpecialAbilityColonelBurtonTimedCharges
TIMED_C4 = TID["TimedC4Charge"]  # his planted charge (if the observation shows it: the charge is in)
OUT = r"C:\WarRoomBot\scripted_destructor"
LEAGUE_NAME = "destructor"

# brief.md, Scenario A (spawn 1 frame, used through self.M): x, y, facing
DS_SK = {"rax": (0.830, 0.063, 88.0), "sc": (0.711, 0.192, -15.0), "wf": (0.744, 0.065, 87.0), "strat": (0.791, 0.377, -179.0),
         "fb1": (0.639, 0.345, 127.0)}
OUT_ROUTE = [(0.080, 0.106), (0.050, 0.447)]       # his arrows (5:37-5:40): round the map's edge; he waits at the last point
DROP_AT = (0.043, 0.882)                            # his arrow (6:18): to its oils
BACK_ROUTE = [(0.061, 0.878), (0.129, 0.131), (0.833, 0.129)]    # his arrows (6:52-6:54): home round the edge
REST = (0.827, 0.122)                               # his box next to the Barracks (7:46): the Chinook waits here
FRONT_D = 0.20           # the team empties this far from its start toward the middle of the map: the front of its base
# the game's data (INIZH.big, the offline Trainer): Burton's TimedC4Charge takes UnpackTime 5.5 s to plant, goes off 20 s later
# (LifetimeUpdate) with BurtonC4ChargeWeapon, 2000 EXPLOSION damage; TechOilDerrick has 2000 HP (StructureArmor, 100%): one charge
# kills an oil; one charge per target at a time (UniqueSpecialObjectTargets); the charge goes off even if he dies
# (the player's game of 9 Nov 16:32: the next order went out 7 s after Burton came within 100 units, before the plant was done) he walks
# 30 units/s and touches a derrick about 33 units from its middle (its box 23 x 21, his radius 10), then plants for 5.5 s and runs off
# 100 units (FleeRangeAfterCompletion)
CONTACT = 0.025          # Burton this near the derrick's middle (50 units): at it, planting; no order then
FLEE_D = 0.04            # he is this far from it again, on his own, LEFT_S or more after reaching it: the plant is done
LEFT_S = 5.0
PLANT_MAX = 9.0          # or at it this long
RECHARGE_S = 25.0        # its oil still there this long after a charge (20 s fuse): plant again
TEAM_WAIT_S = 60.0       # the team goes with 3+ aboard this long after Burton is on his way (addition 3)
ALONE_S = 120.0          # Burton waits this long at his point with no team coming: he goes in alone (addition 4)

# the camp after the oils: the super weapon bot's ladder keys (fb, xfb, xfb_gap, bombard, hum, sdz, rax2, wf2) + the raids: team (MDs,
# Rangers, Humvees) of the first raid, and of the next ones
# think_s: one decision every think_s s (his "at the lower level ... we are making decisions slower, because I want to give it time");
# 0 = every decision (8 frames)
DS_LEVELS = {2: dict(SW_LEVELS[4], name="middle", sdz=3, team1=(2, 3, 1), team2=(2, 3, 1), think_s=1.0),
             3: dict(SW_LEVELS[7], name="top", sdz=2, xfb_gap=30.0, team1=(2, 3, 1), team2=(4, 6, 2), think_s=0.0)}
DS_DEFAULT = 3
CAMP_PUSH_S, CAMP_PUSH_N = 240.0, 10      # league-1011: the camp pushes out this long after it begins, with this many fighters


class DestructorBot(PushMixin, SuperweaponBot):
    OPENING_Q = (("md1", MD), ("md2", MD), ("r1", RANGER), ("r2", RANGER), ("r3", RANGER), ("upg", "upg"))

    def __init__(self, spawn: int = 1, takeover_model: str | None = None, takeover_at: float | None = None, seed: int = 0,
                 level: int | None = None, slow: float | None = None):
        super().__init__(spawn, takeover_model, takeover_at, seed, slow=slow)       # slow: the slowness toolkit (OpusBot.slow_layer)
        self.ds_level = DS_DEFAULT if level is None else int(level)
        self.lv = dict(DS_LEVELS[self.ds_level])
        self.oils = {}
        self.oil_kills = []
        self.camping = False
        self.camp_t = None                # league-1011: when the camp began
        self.n_raid = 0
        self.raid = None                  # the raid under way: dict
        self.team = []                    # unit ids of the raid team (MDs, Rangers; Humvees in self.team_h)
        self.team_h = []
        self.fighters = set()             # the teams, out of their Humvees
        self.fgroups = {}                 # raid n -> {"ids": its team out, "wp", "sweep"}: each pushes as one group
        self.push_state()
        self.burton = None                # his id
        self.charged = {}                 # its oil spot -> when a charge was planted
        self.btgt = None                  # (oil spot, since) Burton is at
        self.ch_route = []
        self.ch_state = "home"            # home / out (to the wait point) / wait / in (to its oils) / back
        self.raids_log = []               # (t, team MDs, Rangers, Humvees)
        self.wait_since = None            # when the Chinook reached his wait point
        self.last_think = -1e9

    def decide(self, obs):
        gap = self.lv.get("think_s", 0.0)
        if gap:
            t = obs.header["frame"] / 60.0
            if t - self.last_think < gap - 1e-6:
                return []
            self.last_think = t
        return super().decide(obs)

    # ---------------------------------------------------------------- the base's hooks
    def sk(self, key):
        if key in DS_SK:
            x, y, a = DS_SK[key]
            return self.M.p((x, y)), self.M.a(a)
        return super().sk(key)

    in_view = OilKillerBot.in_view
    oil_rows = OilKillerBot.oil_rows

    def push_now(self, w) -> bool:
        """league-1011 (design review 4.3.4, the player's "has clearly won but does not finish"): the camp had no way out but the clearly-ahead
        rule, so a game where neither side was clearly ahead idled to the 40-minute cap (20% of destructor games, 51% of its actor time).
        After CAMP_PUSH_S (+-25%) of camp the free fighters go at the bot's base like the oil killer's (ahead_go), once there are CAMP_PUSH_N."""
        if self.ahead_now:
            return True
        return bool(self.camping and self.camp_t is not None and w.t - self.camp_t >= self.jit("camp_push_s", CAMP_PUSH_S)
                    and len(self.ahead_fighters(w, 0)) >= CAMP_PUSH_N)

    def armed(self) -> bool:
        return self.camping                # the super weapon bot's camp (units, drop zones, Fire Bases, power) once its oils are gone

    def late(self) -> bool:
        return self.camping

    def cannon(self, w):
        return

    def scans(self, w):
        return

    def tech(self, w):
        """the super weapon bot's Strategy Center (once the War Factory stands; his spot) and Bombardment; no cannon. His Fire Base "once we
        come back into our base": after the first raid"""
        sc_done = self.built_any(w, SC) or "sell_sc" in self.done
        wf_up = self.built_any(w, WF)
        if "sc" in self.done and sc_done and "strat" not in self.done:
            q, a = self.sk("strat")
            if ("strat", round(q[0], 3), round(q[1], 3)) in self.spots_failed and self.nearest_legal(w, STRAT, q, a, 0.04) is None:
                q, _ = self.sk("strat_alt")
            self.build(w, "strat", STRAT, q, a, role="a", gate=wf_up and w.money >= COST[STRAT], prio=1)
        strat = self.mine(w, STRAT, True)
        if self.lv["bombard"] and strat and self.scal(w, "plan_bombard") < 0.5 and w.power(P_BOMBARD) >= 0.999:
            self.want(1, B.Order("power", [strat[0]], power=P_BOMBARD), "Strategy Center: battle plan Bombardment", key="bombard", gap=12.0,
                      then=lambda: self.mark("bombard", w))
        if wf_up and "fb1" not in self.done and (self.camping or self.n_raid >= 1):
            q, a = self.sk("fb1")
            self.build(w, "fb1", FIREBASE, q, a, gate="strat" in self.done and w.money >= COST[FIREBASE] + (0 if self.camping else BURTON_COST),
                       prio=3)

    # ---------------------------------------------------------------- the raid
    def mission(self, w):
        if self.home is None:
            return
        live = self.oil_rows(w)
        if not live and not self.camping and self.oil_kills:
            self.camping = True
            self.camp_t = w.t
            self.set_phase("camp")
            self.mark("camp", w, "every oil of its is gone: the camp (defences, drop zones, army), the Chinook rests by the Barracks")
        self.fight(w)
        b = w.row.get(self.burton) if self.burton is not None else None
        if b is None:
            bs = [r for r in np.flatnonzero((w.rel == 0) & (w.tm == BURTON))]
            if bs:
                b = int(bs[0])
                self.burton = w.ids[b]
                self.note("Colonel Burton is out")
            elif self.burton is not None:
                self.note("Colonel Burton is dead" + (": a new one and a new team, and again" if live else ""))
                self.burton, self.btgt = None, None
        chs = np.flatnonzero((w.rel == 0) & (w.tm == CHINOOK)).tolist()
        ch = chs[0] if chs else None
        if self.camping:
            if ch is not None:
                self.rest(w, ch)
            return
        self.buy(w, b, ch)
        self.chinook(w, ch, b, live)
        if b is not None and not w.inside[b]:
            self.burton_job(w, b, live)
        self.team_job(w, ch, b, live)
        if self.due("raid_status", 15.0):
            self.last["raid_status"] = w.t
            self.note(f"raid {self.n_raid}: {self.raid['step'] if self.raid else 'none'}; Burton {'out' if b is not None else 'none'}"
                      f"{' (in the Chinook)' if b is not None and w.inside[b] else ''}; Chinook {self.ch_state}; team {len(self.team)} + "
                      f"{len(self.team_h)} Humvees; at the front {len(self.fighters)}; its oils left {len(live)}")

    def want_team(self):
        return self.lv["team1"] if self.n_raid == 0 else self.lv["team2"]

    def buy(self, w, b, ch):
        """Burton once the Strategy Center stands (and again when he died); the team's Humvees, MDs and Rangers; a Supply Center for a new
        Chinook when none is left (addition 2)"""
        raxes, wfs = self.mine(w, RAX, True), self.mine(w, WF, True)
        money = w.money - (COST[STRAT] if "strat" not in self.done else 0.0)     # the Strategy Center first (Burton needs it)
        if "strat" in self.done and self.built_any(w, STRAT) and b is None and raxes:
            if not any(k == 1 and i == BURTON for rx in raxes for k, i in w.queue_at(rx)):
                if money >= BURTON_COST:
                    self.want(2, B.Order("queue_unit", [raxes[0]], tmpl=BURTON), "queue Colonel Burton (Barracks)", key="burton", gap=5.0,
                              then=lambda: self.mark("burton_q", w))
                money -= BURTON_COST
        if ch is None and "sell_sc" in self.done and not self.mine(w, SC) and "sc_new" not in self.done:
            q, a = self.sk("sc")
            if self.build(w, "sc_new", SC, q, a, gate=money >= COST[SC], prio=3):
                self.note("no Chinook left: a new Supply Center (its free Chinook)")
            money -= COST[SC]
        n_md, n_rg, n_h = self.want_team()
        out = self.fighters
        hums = [r for r in self.mine(w, HUMVEE) if w.ids[r] not in out and not w.enemy_half(r)]
        q_h = sum(1 for wf in wfs for k, i in w.queue_at(wf) if k == 1 and i == HUMVEE)
        for wf in wfs:
            if len(hums) + q_h < n_h and not w.queue_at(wf) and money >= COST[HUMVEE]:
                self.want(4, B.Order("queue_unit", [wf], tmpl=HUMVEE), "queue a Humvee for the raid team", key=("dsh", w.ids[wf]), gap=2.0)
                money -= COST[HUMVEE]
                q_h += 1
        if "upg" not in self.done:
            return
        home = lambda tm: sum(1 for r in np.flatnonzero((w.rel == 0) & (w.tm == tm)) if w.ids[r] not in out and not w.enemy_half(int(r)))
        queued = lambda tm: sum(1 for rx in raxes for k, i in w.queue_at(rx) if k == 1 and i == tm)
        for tm, n in ((MD, n_md), (RANGER, n_rg)):
            have = home(tm) + queued(tm)              # (the Rangers on our oils included: they board once the oils are ours)
            if have < n and raxes and money >= COST[tm]:
                rx = min(raxes, key=lambda x: len(w.queue_at(x)))
                if len(w.queue_at(rx)) < 3:
                    self.want(4, B.Order("queue_unit", [rx], tmpl=tm), f"queue {short(tm)} for the raid team", key=("dsq", tm), gap=1.5)
                    money -= COST[tm]

    def chinook(self, w, ch, b, live):
        """the free Chinook: Burton aboard, round the edge to his wait point; in to its oils when the team is out; Burton out; home by
        his return route; it rests by the Barracks"""
        if ch is None:
            self.ch_state = "home"
            return
        self.chinook_step(w, ch, b, live)
        self.claimed.add(w.ids[ch])          # after its orders (unit_job gives none to a claimed unit)

    def chinook_step(self, w, ch, b, live):
        cid = w.ids[ch]
        st = self.ch_state
        if st == "home":
            if b is not None and not w.inside[b] and not w.enemy_half(b):         # (a Burton at work in its base stays there)
                if w.d(b, w.p(ch)) > 0.25:
                    self.rest(w, ch)                     # he walks to it
                self.want(2, B.Order("enter", [b], target_kind="entity", target_row=ch), None, key="burton_in", gap=4.0,
                          jobs={self.burton: ("board", cid)})
                return
            if b is not None and w.inside[b] and live:
                self.ch_state, self.ch_route = "out", [self.M.p(q) for q in OUT_ROUTE]
                self.note("the Chinook with Colonel Burton: round the map's edge to his wait point")
                return
            self.rest(w, ch)
        elif st == "out":
            if self.fly(w, ch, "out"):
                self.ch_state, self.wait_since = "wait", w.t
                self.note("the Chinook waits at his point with Colonel Burton")
        elif st == "wait":
            if b is None:
                self.ch_state, self.ch_route = "back", [self.M.p(q) for q in BACK_ROUTE[1:]]
                return
            alone = self.raid is not None and self.raid["step"] == "load" and w.t - (self.wait_since or w.t) > self.jit("alone_s", ALONE_S)
            if alone:
                self.note(f"no team after {self.jit('alone_s', ALONE_S):.0f} s: Colonel Burton goes in alone (addition 4)")
            if (self.raid is not None and self.raid["step"] in ("front", "burton")) or alone:
                tgt = live[0][0] if live else self.M.p(DROP_AT)
                q = min((o[0] for o in live), key=lambda o: dist(o, w.p(ch))) if live else tgt
                d = unit((w.p(ch)[0] - q[0], w.p(ch)[1] - q[1]))
                self.ch_state, self.ch_route = "in", [clip01((q[0] + 0.03 * d[0], q[1] + 0.03 * d[1]))]
                self.note("the team is out at the front: the Chinook flies in to its oils")
        elif st == "in":
            if b is not None and not w.inside[b]:
                self.ch_state, self.ch_route = "back", [self.M.p(q) for q in BACK_ROUTE]
                self.mark("burton_drop1", w, "Colonel Burton is down by its oils: the Chinook goes home at once")
                if self.raid is not None and self.raid["step"] == "front":
                    self.raid["step"] = "burton"         # (alone, addition 4: the team at home keeps loading for the next Burton)
                return
            if self.fly(w, ch, "in"):
                self.want(0, B.Order("evacuate", [ch]), "Colonel Burton out by its oils", key="burton_evac", gap=1.5)
            if w.hp[ch] < 0.4:
                self.want(0, B.Order("evacuate", [ch]), "the Chinook is hit: Burton out where it is", key="burton_evac", gap=1.5)
        elif st == "back":
            if self.fly(w, ch, "back"):
                self.ch_state = "home"
                self.note("the Chinook is home by the Barracks")

    def fly(self, w, ch, tag):
        while len(self.ch_route) > 1 and w.d(ch, self.ch_route[0]) < 0.04:
            self.ch_route.pop(0)
        if not self.ch_route:
            return True
        q = self.ch_route[0]
        if len(self.ch_route) == 1 and (w.d(ch, q) <= 0.02 or (w.idle[ch] and w.d(ch, q) <= 0.04)):
            return True
        self.unit_job(0, w.ids[ch], ("dsfly", tag, round(q[0], 3), round(q[1], 3)), B.Order("move", [ch], target_kind="point", x=q[0], y=q[1]),
                      w.idle[ch], gap=2.0)
        return False

    def rest(self, w, ch):
        q = self.M.p(REST)
        if w.d(ch, q) > 0.04:
            self.unit_job(5, w.ids[ch], ("dsrest",), B.Order("move", [ch], target_kind="point", x=q[0], y=q[1]), w.idle[ch], gap=6.0)

    def burton_job(self, w, b, live):
        """his "planting bombs ... a timed demo charge": a charge on each oil in turn, the nearest first (one kills an oil: the game's
        data above). The player's game of 9 Nov 16:32 ("it's pulling away the [Burton] too fast ... We only managed to plant ... on the
        last oil"): the next order went out 7 s after he came within 100 units of an oil, before he had touched it and planted (2 s of
        walking + 5.5 s); every plant but the last was cut by it. Now he is left alone from the moment he is at the oil (CONTACT) until
        the game shows the plant done: he walks off on his own (FleeRangeAfterCompletion 100 units) LEFT_S or more after reaching it,
        or the charge is seen, or PLANT_MAX s at it. An oil out of the observation: he walks to its spot (seen there without a derrick:
        dead); again on one still there RECHARGE_S after its charge (addition 1)"""
        uid = self.burton
        if not w.enemy_half(b) and self.ch_state == "home":
            return                                       # at home: boarding
        todo = [(q, r) for q, r in live if q not in self.charged or w.t - self.charged[q] > RECHARGE_S]
        if not todo:
            self.claimed.add(uid)
            return
        if self.btgt is not None and not any(dist(self.btgt[0], q) < 0.01 for q, _ in todo):
            self.btgt = None
        if self.btgt is None:
            self.btgt = (min(todo, key=lambda o: dist(o[0], w.p(b)))[0], None)
        q, touched = self.btgt                           # touched: when he was first at the oil after the charge order
        r = next((rr for qq, rr in todo if dist(qq, q) < 0.01), None)
        sent = r is not None and self.job.get(uid, (None,))[0] == ("charge", w.ids[r])
        dq = w.d(b, w.p(r)) if r is not None else w.d(b, q)
        seen = any(w.d(int(c), q) < 0.04 for c in np.flatnonzero((w.rel == 0) & (w.tm == TIMED_C4)))
        why = "the charge is seen" if seen else None
        if why is None and sent and touched is not None:
            if dq > FLEE_D and w.t - touched >= LEFT_S:
                why = f"he walked off on his own {w.t - touched:.1f} s after reaching it"
            elif w.t - touched >= PLANT_MAX:
                why = f"{PLANT_MAX:.0f} s at it"
        if why is not None:
            self.charged[q] = w.t
            self.job.pop(uid, None)                      # (a fresh order next, even on this oil again later)
            self.note(f"Colonel Burton: a timed charge on its oil @({q[0]:.2f},{q[1]:.2f}) ({why}); on to the next")
            self.btgt = None
            self.claimed.add(uid)
            return
        if sent and dq <= CONTACT:
            if touched is None:
                self.btgt = (q, w.t)
            self.claimed.add(uid)                        # at it, planting: no order (a new one would start the 5.5 s again)
            return
        if sent and touched is not None:
            if dq <= FLEE_D:
                self.claimed.add(uid)                    # stepping off it: left alone
                return
            self.btgt = (q, None)                        # off it before LEFT_S: the plant was cut; the order again
        if r is not None and w.ok("power_at_object", b, r, power=P_TIMED):
            self.unit_job(1, uid, ("charge", w.ids[r]), B.Order("power_at_object", [b], target_kind="entity", target_row=r, power=P_TIMED), w.idle[b],
                          gap=4.0, note=f"Colonel Burton goes to plant a timed charge on its oil @({q[0]:.2f},{q[1]:.2f})")
        else:
            self.unit_job(1, uid, ("chmove", round(q[0], 3), round(q[1], 3)), B.Order("move", [b], target_kind="point", x=q[0], y=q[1]),
                          w.idle[b], gap=4.0)

    def rg_busy(self, w):
        """Rangers on our oils: sent to a derrick (the base's one Ranger per derrick) or capturing one now (its order under 30 s old, the
        derrick not ours yet: unpack 3 s + 20 s + pack 2 s)"""
        busy = set(self.der_of.values())
        for uid, (tid, t0) in self.cap_sent.items():
            r = w.row.get(tid)
            if r is not None and w.rel[r] != 0 and w.t - t0 < 30.0:
                busy.add(uid)
        return busy

    def oils_first(self, w):
        """our side's derricks not ours with no Ranger sent yet: the base's Ranger logic gets the Rangers first (his "three ranges, and
        then the capture upgrade ... we capture our oils", then "we're going to grab these units as well, the ranges")"""
        return [d for d in w.derricks if w.rel[d] != 0 and not w.enemy_half(d) and w.ids[d] not in self.der_of and not self.unsafe(w, w.p(d))]

    def team_job(self, w, ch, b, live):
        """the team: MDs and Rangers board the Humvees at home; when Burton is aboard the Chinook and on his way, the Humvees drive to the
        front of its base and empty there; then they fight (fight())"""
        n_md, n_rg, n_h = self.want_team()
        if self.raid is None:
            self.raid = {"step": "load", "since": w.t}
        rd = self.raid
        self.team_h = [k for k in self.team_h if k in w.row]
        self.team = [k for k in self.team if k in w.row]
        if rd["step"] == "load":
            out = self.fighters
            ok = lambda r: not w.enemy_half(r) and w.ids[r] not in out and w.ids[r] not in self.claimed
            self.team_h = [k for k in self.team_h if ok(w.row[k])]
            for r in sorted(self.mine(w, HUMVEE), key=lambda r: w.d(r, self.home)):
                if len(self.team_h) < n_h and ok(r) and w.ids[r] not in self.team_h:
                    self.team_h.append(w.ids[r])
            self.team = [k for k in self.team if w.inside[w.row[k]] or ok(w.row[k])]
            busy, oils_first = self.rg_busy(w), bool(self.oils_first(w))
            for tm, n in ((MD, n_md), (RANGER, n_rg)):
                if tm == RANGER and oils_first:
                    continue                             # our oils first
                have = sum(1 for k in self.team if w.tm[w.row[k]] == tm)
                pool = [int(r) for r in np.flatnonzero((w.rel == 0) & (w.tm == tm) & ~w.inside)
                        if ok(int(r)) and w.ids[r] not in self.team and w.ids[r] not in busy]
                for r in sorted(pool, key=lambda r: w.d(r, self.home))[:max(0, n - have)]:
                    self.team.append(w.ids[r])
            hums = [w.row[k] for k in self.team_h]
            if not hums:
                for k in self.team:
                    self.claimed.add(k)
                return
            # board: fill each Humvee (5 infantry slots)
            room = {w.ids[h]: 5 - int(w.contained[h]) for h in hums}
            for k in self.team:
                r = w.row[k]
                if w.inside[r]:
                    continue
                h = next((hh for hh in hums if room[w.ids[hh]] > 0), None)
                if h is None:
                    break
                room[w.ids[h]] -= 1
                self.unit_job(3, k, ("dsboard", w.ids[h]), B.Order("enter", [r], target_kind="entity", target_row=h), w.idle[r], gap=5.0)
            aboard = sum(int(w.contained[h]) for h in hums)
            on_way = b is not None and self.ch_state in ("out", "wait")      # Burton is aboard the Chinook, on his way or waiting
            if on_way:
                rd.setdefault("ready", w.t)
            full = len(hums) >= n_h and aboard >= n_md + n_rg
            waited = "ready" in rd and w.t - rd["ready"] > self.jit("team_wait_s", TEAM_WAIT_S) and aboard >= 3
            if on_way and (full or waited):
                self.team = [k for k in self.team if w.inside[w.row[k]]]       # the rest wait for the next raid
                self.n_raid += 1
                self.raids_log.append((round(w.t, 1), n_md, n_rg, len(hums)))
                fq = self.front_point()
                rd.update(step="go", since=w.t, front=fq)
                self.mark(f"raid{self.n_raid}", w, f"RAID {self.n_raid}: {len(hums)} Humvee{'s' if len(hums) > 1 else ''} with {aboard} aboard drive to the "
                          f"front of its base @({fq[0]:.2f},{fq[1]:.2f}): the distraction{'' if full else ' (without the rest: addition 3)'}")
            for h in hums:
                self.claimed.add(w.ids[h])
            for k in self.team:
                self.claimed.add(k)
            return
        hums = [w.row[k] for k in self.team_h]
        if rd["step"] == "go":
            fq = rd["front"]
            late = w.t - rd["since"] > 60.0
            for h in hums:
                hid = w.ids[h]
                loaded = int(w.contained[h]) > 0
                there = w.d(h, fq) < 0.03
                if loaded and (there or w.hp[h] < 0.5 or late):
                    self.want(1, B.Order("evacuate", [h]), None if there else "a raid Humvee hit hard or held up: its team out where it is (addition 5)",
                              key=("dsevac", hid), gap=2.0)
                    self.claimed.add(hid)
                elif loaded:
                    self.unit_job(1, hid, ("dsgo", self.n_raid), B.Order("move", [h], target_kind="point", x=fq[0], y=fq[1]), w.idle[h], gap=3.0)
                else:
                    self.claimed.add(hid)
            inside = [k for k in self.team if w.inside[w.row[k]]]
            for k in self.team:
                self.claimed.add(k)                      # (also in the decision they become fighters: nothing else orders them)
            if not inside or w.t - rd["since"] > 90.0:
                self.fighters |= set(self.team) | set(self.team_h)
                self.fgroups[self.n_raid] = {"ids": set(self.team) | set(self.team_h), "wp": 0, "sweep": None}
                rd.update(step="front", since=w.t)
                self.mark(f"front{self.n_raid}", w, f"RAID {self.n_raid}: out at the front: they attack whatever is there")
                self.team, self.team_h = [], []
            return
        if rd["step"] in ("front", "burton") and self.burton is None and live:
            self.raid = None                             # Burton is dead: the next raid

    def front_point(self):
        es, mid = self.es, (0.5, 0.5)
        u = unit((mid[0] - es[0], mid[1] - es[1]))
        return clip01((es[0] + FRONT_D * u[0], es[1] + FRONT_D * u[1]), 0.04)

    def fight(self, w):
        """the raid teams out of their Humvees: the push protocol (bot/scripted_push.py), each raid's team one group (his game of 16:32:
        "we are using the same protocol as the previous ... rangers in front and missile defenders protecting them ... after you
        evacuate. They all move together in unison and attack everything together"): at its nearest building and on (none known: its
        start, then a sweep); never back"""
        self.fighters = {k for k in self.fighters if k in w.row and not w.inside[w.row[k]]}
        grouped = set().union(*[g["ids"] for g in self.fgroups.values()]) if self.fgroups else set()
        if self.fighters - grouped:                      # (every fighter in a group: one left out gets no order, and the base's Rangers logic took it)
            self.fgroups.setdefault(self.n_raid, {"ids": set(), "wp": 0, "sweep": None})["ids"] |= self.fighters - grouped
        for n in sorted(self.fgroups):
            g = self.fgroups[n]
            g["ids"] &= self.fighters
            if not g["ids"]:
                del self.fgroups[n]
                continue
            cl = [w.row[k] for k in g["ids"] if k not in self.claimed]
            if not cl:
                continue
            c = self.centre_of(w, cl)
            goal, bgoal = self.push_goal(w, cl, c, [self.es], g)
            self.push_fight(w, cl, c, goal, bgoal, True, ("ds", n))

    def board(self, w):
        """the super weapon bot's (spare MDs fill Humvees at home, 3 each), but never the raid team's Humvees"""
        keep = set(self.team_h) | self.fighters
        free_md = [r for r in w.mds if w.ids[r] not in self.claimed and not w.enemy_half(r)]
        for h in self.mine(w, HUMVEE):
            hid = w.ids[h]
            room = 3 - int(w.contained[h])
            if hid in keep or room <= 0 or w.enemy_half(h) or not free_md:
                continue
            coming = [r for r in free_md if self.job.get(w.ids[r], (None,))[0] == ("board", hid)]
            grp = coming[:room] + sorted([r for r in free_md if r not in coming], key=lambda r: w.d(r, w.p(h)))[:max(0, room - len(coming))]
            free_md = [r for r in free_md if r not in grp]
            for r in grp:
                self.unit_job(4, w.ids[r], ("board", hid), B.Order("enter", [r], target_kind="entity", target_row=h), w.idle[r], gap=6.0)
            self.claimed.add(hid)

    def army_rows(self, w):
        rows = super().army_rows(w)
        if self.camping:
            return [r for r in rows if w.ids[r] not in self.fighters]
        keep = set(self.team) | set(self.team_h) | self.fighters | ({self.burton} if self.burton is not None else set())
        return [r for r in rows if w.ids[r] not in keep]


# ---------------------------------------------------------------- games
def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m bot.scripted_destructor")
    ap.add_argument("--spawn", type=int, default=1)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--level", type=int, default=DS_DEFAULT, choices=sorted(DS_LEVELS), help="3 = the top (default), 2 = the middle")
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--human", action="store_true", help="you play slot 0 (live, -wrbot); the Destructor is the other seat")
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
    extra = lambda b: {"level": b.ds_level, "level_cfg": {k: v for k, v in b.lv.items()}, "raids": b.raids_log, "oil_kills": b.oil_kills,
                       "camp": b.camping}
    if a.human:
        bot = DestructorBot(spawn=1 - a.you_spawn, takeover_model=None, seed=a.seed + 1, level=a.level)
        bot.note(f"the Destructor, level {bot.ds_level} ({bot.lv['name']}), v the human")
        return DH.human_game(a, bot=bot, tag=f"{LEAGUE_NAME}_human_L{a.level}_you{a.you_spawn}", title="You vs the Destructor", res_extra=extra)
    bot = DestructorBot(spawn=a.spawn, takeover_model=None, seed=a.seed + 1, level=a.level)
    bot.note(f"the Destructor, level {bot.ds_level} ({bot.lv['name']})")
    tag = f"{LEAGUE_NAME}_s{a.spawn}_{a.seed}" + (f"_L{a.level}" if a.level != DS_DEFAULT else "")
    return DH.lockstep_game(a, bot, tag, res_extra=extra)


if __name__ == "__main__":
    sys.exit(main())
