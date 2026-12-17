"""The Cautious Tomahawk (9 Nov 2026; league name cautioustomahawk): a scripted bot that walls its base with Missile Defenders on posts,
garrisoned Fire Bases and Patriots, makes "loads of money" with supply drop zones, then pumps Tomahawks and MDs out of four War Factories
and two Barracks and attacks with the mega army: MDs in front, Tomahawks behind them. USA v USA. The drawing: C:\\WarRoomBot\\scripted\\
sketches\\tomahok\\ (brief.md: the build order with coordinates, spawn 1 frame; A.png); his voice: C:\\WarRoomBot\\scripted\\sketches\\
session 2026-11-09-16-25\\ (brief.md: the timeline, 0:02-18:15; the rest, 18:23-19:19, is the Tomahawk rusher: bot/scripted_tomahawkrush.py).

His words (the recording of 9 Nov 16:25):
  "I want to call this bot the Cautious Tomahawk ... we're going to come and make loads of money. I mean, loads of money. And then,
  basically, after we've made loads of money, we are going to just attack out with like a mega army ... this one is going to be very
  cautious. So again, you start with two [Dozers]"; "You can just have the fastest way. It doesn't really matter."
  "this other dozer ... it's going to move into this position where you will create a firebase ... a missile defender that will come
  here. And another missile defender ... There is this line ... And then there is this line here ... this dozer ... create a patriot
  ... I want this, this, and this to cover the whole even spacing in this box ... if I'm going to create a patriot and I'm going to go
  low power, you create the power first and then go create the patriot. But we want this line of defense."
  "then we create our three [Rangers] and capture our oil ... anything that from the enemy base that comes like this [a Chinook] ...
  These missile defenders should laser lock immediately. And, of course, the patriot should be attacking automatically ... [a Humvee]
  is trying to come into our defense. These two missile defenders here should move into position here to laser lock the [Humvee] ...
  And then they move back ... if they see anything that is coming from the enemy base, that is a vehicle, they instantly move in and
  move back."
  "after they [the oils] are captured, these [Rangers] should just go and fit into the [Fire Base] ... the firebase can only hold four
  items ... we will make one more missile defender ... and load it into the firebase as well"
  "one of the [Dozers] should build a strategy center ... It's going to even make more missile defender to cover here ... we are going
  to make even more defense ... two more firebases ... now we can create two supply [drop zones] at the back of our base ... they both
  mix up their jobs, making power and supply drop zones ... every firebase should have, after the first supply drop zone, from the
  barracks ... two more [Rangers] and put them in each firebase ... and then put three missile defenders in each firebase. And then we
  are safe to continue making money ... every two supply drop zones, we add a defense ... for every three firebases, we want at least
  one patriot ... we're just creating two supply drop zones, adding a firebase, adding a patriot ... we set on bombardment. And of
  course, we killed the drone in our base."
  "it's not going to be able to spend enough money in time ... At that point, it should build a command center and make more [Dozers],
  like four more ... all these boxes should be supply drop zone ... let's not block the production units ... we're going to build back
  our supply center as well ... We have a lot of money. We want to spend all our money now. So we are going to make more war factories
  ... three ... we pump out Tomahawks ... we are going to make some barracks as well ... rallied ... a little bit behind the defense
  since the Tomahawks are very delicate."
  "we have some Tomahawks and missile defenders only ... a lot of missile defenders ... It's fine for it to be like a one to one ratio
  ... they [the Tomahawks] should always be behind the missile defenders ... If anything comes into our circle, the missile defenders,
  they should just [laser lock] things instantly and kill them ... The Tomahawks are just going to be attacking anything they see ...
  everything moves forward ... Missile defenders are always in front ... when you get to level three, it should also start spamming
  pathfinders as well ... from one [Barracks] ... that is the strategy, basically, until you kill the enemy."

How it plays (the base is the super weapon bot's: its frame and spawn mirroring, build(), the opening (Dozer 1 the Power Plant and the
Supply Center, Dozer 2 the Barracks and the War Factory), the SpyDrone and the Spy Satellite over our base, selling the Supply Center and
the Command Center once the War Factory stands (his "this supply center should have been sold off", "build back its command center"),
power upkeep (Control Rods, then plants; a building that would leave power short waits for it), the Dozers' safety and upkeep, the
Rangers on our oils):
  1. The line (his drawing, spawn 1; mirrored at spawn 0): Fire Base 1 (Dozer 1 after the Supply Center), Patriot 1 (Dozer 2 after the
     War Factory), Patriot 2 (Dozer 1 after the Fire Base). Barracks: 4 MDs to his 4 posts, 3 Rangers and the capture upgrade, a 5th MD.
  2. The posts (posts()): each MD holds its post; a vehicle or aircraft of the bot (a Chinook too) within POST_R of the post: it walks in
     and laser-locks it; past POST_LEASH from its post it walks back (a move). The bot's drone over our base: the 2 nearest MDs lock it.
  3. The garrisons (garrison()): our oils captured, the 3 Rangers and the 5th MD enter Fire Base 1 (4 at most); every other Fire Base, once
     the first drop zone is placed: 3 MDs and 1 Ranger.
  4. The Strategy Center (his spot) once the line is placed: Bombardment while camping, Search and Destroy while the army attacks (tw_plan:
     the player, 9 Nov ~18:50: "when we are camping into our base, it's mostly going to be bombardment. But when we make the decision to
     start attacking, we switch"); a 5th post; Fire Bases 2 and 3.
  5. The money loop (money_loop()): two drop zones, then a defence (his Patriot, his Fire Base, then the two in turn, each on the front
     line where the defences are sparsest: "even spacing in this box"), again and again; the drop zones and the plants on his boxes at
     the back of the base, in the order drawn, never the production buildings' fronts. A Patriot takes power (the player, 9 Nov ~18:50:
     "you can alternate. The only problem with Patriot is that they take power. So we need to keep making power as well"): it waits
     until power() has queued Control Rods or a plant for it.
  6. Money left over (FLOAT_S with FLOAT_MONEY or more; or his boxes full): the Command Center back on his spot and 4 more Dozers. Money
     left over again: the Supply Center back (the War Factories need one), his 3 War Factories and his 2nd Barracks; then Tomahawks from
     every War Factory with an Avenger for every 2 Tomahawks (the player, 9 Nov 18:10: "for every 2 Tomahawks that we make, we should be
     making an Avenger ... for both"), MDs 1 to 1 with the Tomahawks from Barracks 1, rallied on his lines; general rank 3: the Pathfinder
     science and Pathfinders from Barracks 2. The loop goes on with what production leaves.
  7. The mega army (TomahawkArmy below, shared with the Tomahawk rusher): it gathers behind the line (MDs at his Barracks' rally points,
     Tomahawks behind them); at push_at (art_min of them Tomahawks) it walks into the bot's base with the push protocol and its artillery
     and escort ranks (bot/scripted_push.py): MDs in front locking what comes into the circle, Tomahawks behind them shooting what they see
     (defences first, from out of their reach), Avengers between the two shooting down missiles (the bot's Tomahawks' too) and aircraft,
     all moving forward together, to its nearest building and on until it is dead; production never stops for the attack (the player, 9 Nov
     ~18:50: "this doesn't mean that they stop spamming units just because of those attacks ... it keeps making units in the back and
     reinforcing those units"): reinforcements straight to the army while it wins, in groups of 3 otherwise; losing: back behind the line
     to make a blob again.
Levels (CT_LEVELS): 3 = the top (default): every box, a defence every 2 drop zones, 4 more Dozers, 3 more War Factories, a 2nd Barracks
(Pathfinders), attack at 20 (8 Tomahawks). 2 = the middle: one decision a second, 12 boxes, 6 loop defences, 2 more Dozers, 1 more War
Factory, attack at 16 (6 Tomahawks).

For the hybrid (9 Nov: "If they have more than one defense, we're going to fall back and do the Super Weapon and Tomahawk,
Conservative Tomahawk Rush"; "the cautious Tomahawk one is the one that's going to be combined with the Super Weapon ... create a lot of
money and camp in our base ... a lot of Tomahawks and missile defenders ... a lot of defenses as well around the base and cover all angles
and all air units"): the pieces are separate methods (posts, garrison, hunt_drones, the line in tech(), money_loop, more_dozers,
army_buildings, army_units) and the army is the TomahawkArmy mixin (tw_produce: the units); cannon() is off here only.

Our additions, each logged when it acts:
  1. The opening's Supply Center on the super weapon bot's spot beside the Power Plant (his "the fastest way"; it is sold); built back on
     his drawn spot.
  2. Loop defences after his two: on his front line where the defences are sparsest; facing the bot's start.
  3. Money left over = FLOAT_MONEY or more for FLOAT_S (his "not able to spend enough money in time"; his number was "completely
     arbitrary").
  4. A box with no legal place for a building is skipped (none of his boxes is ever moved in front of a production building).
  5. Up to two plants at once when power is short by more than one plant (the drop zones take 4 each).
  6. The mega army goes at push_at, art_min of them Tomahawks; regroups like the Flashbang rusher's army (the push protocol).

    python -m bot.scripted_cautioustomahawk --spawn 1 --seed 3001 [--level 3]      # one lockstep game v the main bot
    python -m bot.scripted_cautioustomahawk --human --level 3 --you-spawn 1         # you v the Cautious Tomahawk
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import bridge as B  # noqa: E402
from bot import scripted_opus as O  # noqa: E402
from bot import scripted_dozerhunter as DH  # noqa: E402
from bot.scripted_destructor import DestructorBot  # noqa: E402
from bot.scripted_opus import CC, DOZER, MD, PP, RANGER, RAX, SC, WF, clip01, dist, short, unit  # noqa: E402
from bot.scripted_superweapon import (COST, COSTS, FIREBASE, P_BOMBARD, PATRIOT, RODS, SDZ, STRAT, TOMAHAWK,  # noqa: E402
                                      SuperweaponBot)
from bot.scripted_push import ART_GAP, ART_MIN, AVENGER, ESC_GAP, PATHFINDER, WIN_S, PushMixin  # noqa: E402

OUT = r"C:\WarRoomBot\scripted_cautioustomahawk"
LEAGUE_NAME = "cautioustomahawk"
PATRIOT_COST, TOMAHAWK_COST, PATHFINDER_COST, AVENGER_COST = 1000, 1200, 600, 2000      # INIZH.big BuildCost
TOM_PER_AVENGER = 2      # the player (9 Nov 18:10): "for every 2 Tomahawks that we make, we should be making an Avenger ... for both"
P_SEARCH = 81            # powers.json Command_InitiateBattlePlanSearchAndDestroy (P_BOMBARD 31: the battle plans' base choice, Bombardment)
SCI_PATHFINDER = 69      # sciences.json SCIENCE_Pathfinder (Science.ini: needs SCIENCE_Rank3, 1 point; Rank.ini: rank 3 at 1500 skill points)

# brief.md, Scenario A (spawn 1 frame, used through self.M): x, y, facing
CT_SK = {"pp": (0.775, 0.183, 46.0), "rax": (0.859, 0.063, 90.0), "wf": (0.800, 0.068, 86.0),
         "fb1": (0.663, 0.373, 136.0), "pat1": (0.609, 0.178, -179.0), "pat2": (0.851, 0.397, 83.0),
         "strat": (0.767, 0.381, 180.0), "fb2": (0.610, 0.348, 112.0), "fb3": (0.705, 0.406, 134.0),
         "def1": (0.639, 0.361, 121.0), "def2": (0.628, 0.285, 102.0),      # his #29 Patriot and #30 Fire Base: the loop's first two
         "ppx1": (0.751, 0.055, 0.0),                                        # his #25 plant
         "cc2": (0.626, 0.235, 2.0), "sc2": (0.888, 0.383, -178.0),          # the Command Center back (#31); the Supply Center (#5)
         "wfx1": (0.695, 0.232, 83.0), "wfx2": (0.744, 0.181, 90.0), "wfx3": (0.853, 0.245, -179.0), "rax2": (0.852, 0.304, -179.0)}
DEF_TMPL = {1: PATRIOT, 2: FIREBASE}     # the loop's defences: his #29 Patriot, #30 Fire Base, then in turn
# his MDs' posts: #8 -> (0.925, 0.386), #9 -> (0.811, 0.393) (moved there when the Strategy Center went up beside its first spot),
# #10 -> (0.621, 0.275), #11 -> (0.619, 0.079); MD #20 -> (0.684, 0.411) once the Strategy Center is there
POSTS = [(0.925, 0.386), (0.811, 0.393), (0.621, 0.275), (0.619, 0.079), (0.684, 0.411)]
# his boxes for drop zones (and plants: "they both mix up their jobs, making power and supply drop zones"), in the order drawn: his 3
# drawn drop zones (#23, #24, #26), then his rectangles (12:47-13:17)
SLOTS = [(0.950, 0.145, 91.0), (0.947, 0.192, 88.0), (0.712, 0.058, 91.0)]
RECTS = [((0.638, 0.075), (0.681, 0.033)), ((0.606, 0.071), (0.632, 0.020)), ((0.607, 0.105), (0.637, 0.068)),
         ((0.639, 0.115), (0.666, 0.073)), ((0.671, 0.116), (0.700, 0.073)), ((0.713, 0.109), (0.745, 0.061)),
         ((0.746, 0.112), (0.770, 0.076)), ((0.609, 0.139), (0.631, 0.102)), ((0.655, 0.135), (0.673, 0.103)),
         ((0.686, 0.146), (0.703, 0.115)), ((0.715, 0.139), (0.732, 0.103)), ((0.737, 0.139), (0.755, 0.108)),
         ((0.774, 0.139), (0.785, 0.100)), ((0.611, 0.159), (0.636, 0.134)), ((0.639, 0.171), (0.666, 0.140)),
         ((0.928, 0.251), (0.961, 0.206)), ((0.939, 0.282), (0.963, 0.248)), ((0.937, 0.310), (0.963, 0.275)),
         ((0.929, 0.334), (0.961, 0.306)), ((0.930, 0.366), (0.955, 0.341)), ((0.929, 0.398), (0.957, 0.361)),
         ((0.899, 0.153), (0.924, 0.118)), ((0.902, 0.184), (0.922, 0.157)), ((0.900, 0.220), (0.926, 0.189)),
         ((0.893, 0.268), (0.929, 0.225)), ((0.886, 0.291), (0.911, 0.273)), ((0.893, 0.339), (0.919, 0.300)),
         ((0.897, 0.359), (0.935, 0.320))]
SLOTS += [((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, 90.0) for a, b in RECTS]
# the front line his defences stand on (his two lines, 3:26-3:30, and his drawn defences): the west side, the corner, the south side
FRONT = [(0.615, 0.06), (0.615, 0.33), (0.645, 0.37), (0.93, 0.405)]
RALLY_RAX = [(0.585, 0.397), (0.652, 0.422)]        # his Barracks' rally lines (14:39, 14:43)
RALLY_WF = (0.686, 0.327)                           # his War Factories' (14:53, 14:55): "a little bit behind the defense"
STAGE = (0.6185, 0.41)                              # the mega army gathers here (the MDs; the Tomahawks behind them)
HOLD = (0.74, 0.30)                                 # before the army (stage 2): a spare MD waits here, behind the line
POST_R = 0.13            # a posted MD answers a vehicle this near its post (his MDs moved in 0.08-0.10 to lock the Humvee)
POST_LEASH = 0.09        # a posted MD this far from its post walks back to it (a move: no chase)
POST_AT = 0.015
FB1_MIX, FB_MIX = (1, 3), (3, 1)      # (MDs, Rangers) in Fire Base 1 (his drawing) and in every other ("three missile defenders, one ranger")
SLOT_R, SLOT_TAKEN = 0.02, 0.025      # a box: a legal place this near its middle; taken by a building of ours this near it
FRONT_STEP = 0.015
# the mega army (TomahawkArmy)
JOIN_R = 0.12            # the army is the units this near its point; the others are reinforcements
STAGE_R = 0.12           # the blob: the units this near the stage (the Tomahawks stand ART_GAP behind the MDs)
MIN_GO = 3               # fewer together: the army is beaten (regroup); reinforcements go in groups of at least this many

# float_money / float_s: money left over (addition 3); slots: his boxes used at most; defs: loop defences at most; dozers_more, wf_more,
# rax_more: the stage-1 and stage-2 buildings; push_at / art_min: the mega army goes at this many, this many of them Tomahawks;
# regroup_max: a regrouped blob goes again at this many whatever beat it; think_s: one decision every think_s s (0: every decision)
CT_LEVELS = {2: dict(name="middle", think_s=1.0, slots=12, defs=6, dozers_more=2, wf_more=1, rax_more=0, push_at=16, art_min=6,
                     regroup_max=24, float_money=3000.0, float_s=30.0),
             3: dict(name="top", think_s=0.0, slots=99, defs=99, dozers_more=4, wf_more=3, rax_more=1, push_at=20, art_min=8,
                     regroup_max=30, float_money=3000.0, float_s=20.0)}
CT_DEFAULT = 3


class TomahawkArmy(PushMixin):
    """The Tomahawk + MD army (the Cautious Tomahawk's mega army and the Tomahawk rusher's): it gathers at tw_stage(); at push_at units
    (art_min of them Tomahawks) it walks into the bot's base with the push protocol and its artillery rank (bot/scripted_push.py) and keeps
    pushing; reinforcements straight to it while it wins, in groups of MIN_GO from the stage otherwise; losing (or under MIN_GO left
    together): back to the stage, a blob again, and again once the blob is worth the bot's army that beat it (or regroup_max units).
    The bot gives tw_rows() (its army's units) and tw_stage()."""

    def tw_init(self, push_at, art_min, regroup_max):
        self.push_state()
        self.mode = "gather"              # gather (the first blob) / attack (the push) / regroup (back to the stage, a blob again)
        self.army_c = None
        self.pst = {"wp": 0, "sweep": None}
        self.winning = False
        self.en_route = set()
        self.n_push = 0
        self.n_regroup = 0
        self.beaten_by = 0.0
        self.peak = 0
        self.tw = dict(push_at=push_at, art_min=art_min, regroup_max=regroup_max)

    def tw_rows(self, w):
        raise NotImplementedError

    def tw_stage(self):
        raise NotImplementedError

    def tw_path(self):
        return [self.es]

    def tw_plan(self, w):
        """the Strategy Center's battle plan. The player (9 Nov ~18:50): "when we are camping into our base, it's mostly going to be
        bombardment. But when we make the decision to start attacking, we switch" (to Search and Destroy; "both of these, the Tomahawk
        and the other one"): the army attacking: Search and Destroy; gathering or regrouping: Bombardment"""
        strat = self.mine(w, STRAT, True)
        if not strat:
            return
        attack = self.mode == "attack"
        p, col, name = (P_SEARCH, "plan_search", "Search and Destroy") if attack else (P_BOMBARD, "plan_bombard", "Bombardment")
        if self.scal(w, col) < 0.5 and w.power(p) >= 0.999:
            self.want(1, B.Order("power", [strat[0]], power=p), f"Strategy Center: battle plan {name} ({'the army attacks' if attack else 'camping'})",
                      key="plan", gap=12.0, then=lambda: self.mark("plan_search" if attack else "bombard", w))

    def tw_produce(self, w, rx_md, wfs, money, md_floor=0):
        """the army's units, all the money: from the War Factories a Tomahawk, with an Avenger for every TOM_PER_AVENGER Tomahawks; from
        rx_md MDs 1 to 1 with the Tomahawks (one ahead; at least md_floor). The player: "It's fine for it to be like a one to one ratio";
        "for every 2 Tomahawks that we make, we should be making an Avenger. For this applies for the both of them"."""
        queued = lambda tm, src: sum(1 for x in src for kk, i in w.queue_at(x) if kk == 1 and i == tm)
        n_tom = len(self.mine(w, TOMAHAWK)) + queued(TOMAHAWK, wfs)
        n_av = len(self.mine(w, AVENGER)) + queued(AVENGER, wfs)
        n_md = sum(1 for r in self.tw_rows(w) if int(w.tm[r]) == MD) + queued(MD, rx_md)
        free_wf = [x for x in wfs if len(w.queue_at(x)) < 2] if self.built_any(w, STRAT) else []
        free_rx = [x for x in rx_md if len(w.queue_at(x)) < 2]
        for _ in range(4):
            if n_md < max(n_tom + 1, md_floor) and free_rx and money >= COST[MD]:
                rx = free_rx.pop(0)
                if self.want(4, B.Order("queue_unit", [rx], tmpl=MD), f"queue MD for the army (1 to 1: {n_md} MDs, {n_tom} Tomahawks)",
                             key=("tw_md", w.ids[rx]), gap=1.0):
                    money -= COST[MD]
                    n_md += 1
                continue
            av = n_av < n_tom // TOM_PER_AVENGER
            cost = AVENGER_COST if av else TOMAHAWK_COST
            if not free_wf or money < cost:
                break
            wf = free_wf.pop(0)
            if av:
                ok = self.want(4, B.Order("queue_unit", [wf], tmpl=AVENGER), f"queue Avenger ({n_av + 1}; 1 for every {TOM_PER_AVENGER} "
                               f"Tomahawks: {n_tom})", key=("tw_veh", w.ids[wf]), gap=1.0, then=lambda: self.mark("avenger1", w))
                n_av += int(ok)
            else:
                ok = self.want(4, B.Order("queue_unit", [wf], tmpl=TOMAHAWK), f"queue Tomahawk ({n_tom + 1})", key=("tw_veh", w.ids[wf]), gap=1.0,
                               then=lambda: self.mark("tomahawk1", w))
                n_tom += int(ok)
            money -= cost if ok else 0
        return money

    def tomahawk_army(self, w):
        t = w.t
        tw = self.tw
        allrows = self.tw_rows(w)
        self.push_score(w, allrows)
        rows = [r for r in allrows if w.ids[r] not in self.claimed]
        if not rows:
            self.army_c = None
            return
        stage = self.tw_stage()
        self.peak = max(self.peak, len(rows))
        threat = self.threats(w)
        winning, losing, lost, killed = self.push_momentum(w, allrows)
        self.winning = winning
        if self.mode != "attack":
            self.army_c = stage
        elif self.army_c is None:
            self.army_c = self.front_centre(w, rows)
        cl = [r for r in rows if w.d(r, self.army_c) < JOIN_R]
        c = self.front_centre(w, cl) if cl and self.mode == "attack" else self.army_c
        # ---- the modes: the blob at the stage -> the push -> (losing) back to the stage
        if self.mode != "attack":
            blob = [r for r in rows if w.d(r, stage) < STAGE_R]
            n_art = sum(1 for r in blob if int(w.tm[r]) == TOMAHAWK)
            ready = len(blob) >= tw["push_at"] and n_art >= tw["art_min"] and not threat
            if ready and self.mode == "regroup":
                ready = sum(COSTS[w.tm[r]] for r in blob) >= self.beaten_by or len(blob) >= tw["regroup_max"]
            if ready:
                self.mode, self.pst = "attack", {"wp": 0, "sweep": None}
                self.n_push += 1
                self.push_lost, self.push_killed, self.en_route = [], [], set()
                cl, c = blob, self.front_centre(w, blob)
                self.set_phase("attack")
                self.mark(f"push{self.n_push}", w, f"PUSH {self.n_push}: the army of {len(blob)} ({n_art} Tomahawks, "
                          f"{sum(1 for r in blob if w.tm[r] == MD)} MDs) walks into the bot's base and keeps pushing: MDs in front, "
                          f"Tomahawks behind them")
        elif losing or len(cl) < MIN_GO:
            self.mode = "regroup"
            self.n_regroup += 1
            self.beaten_by = max([v for _, v in self.push_foe_hi] + [0.0])
            self.mark(f"regroup{self.n_regroup}", w, f"REGROUP {self.n_regroup}: losing (lost ${lost:.0f}, killed ${killed:.0f} in the last "
                      f"{WIN_S:.0f} s; {len(cl)} together): back to the stage to make a blob again; it goes again at {tw['push_at']}+ worth "
                      f"the ${self.beaten_by:.0f} of the bot's army it saw, or at {tw['regroup_max']}")
            c = stage
            cl = [r for r in rows if w.d(r, stage) < JOIN_R]
            self.en_route = set()
        self.army_c = c
        # ---- the bot in our base: the units at home defend it
        home = set()
        for r in rows:
            if threat and w.d(r, self.home) < 0.35:
                home.add(r)
                me = w.p(r)
                e = min(threat, key=lambda k: w.d(k, me))
                if w.tm[r] == MD and (w.veh[e] or w.air[e]):
                    self.lock(2, w, r, e, ("def", w.ids[e]), 1.0)
                elif w.ok("attack_object", r, e) and not (int(w.tm[r]) == TOMAHAWK and (w.air[e] or w.d(e, me) < ART_MIN)):
                    self.unit_job(2, w.ids[r], ("def", w.ids[e]), B.Order("attack_object", [r], target_kind="entity", target_row=e), w.idle[r], gap=2.0)
        cls = {r for r in cl if r not in home}
        cl = [r for r in cl if r in cls]
        walkers = [r for r in rows if r not in home and r not in cls]
        # ---- the army: the push protocol with the artillery rank (at the stage: the formation facing its base, no walk)
        if self.mode == "attack":
            goal, bgoal = self.push_goal(w, cl, c, self.tw_path(), self.pst)
            self.push_fight(w, cl, c, goal, bgoal, len(cl) >= MIN_GO, "tw")
        else:
            goal, bgoal = stage, None
            self.push_fight(w, cl, c, stage, None, False, "tw")
        # ---- the others: reinforcements (winning: straight to the army; else in groups of MIN_GO from the stage), or the retreat
        if self.mode == "attack":
            go_now, wait = [], []
            for r in walkers:
                (go_now if winning or w.ids[r] in self.en_route else wait).append(r)
            at = [r for r in wait if w.d(r, stage) < STAGE_R]
            if len(at) >= MIN_GO:
                self.note(f"{len(at)} reinforcements go to the army together")
                go_now += at
                wait = [r for r in wait if r not in at]
            if winning and [r for r in go_now if w.ids[r] not in self.en_route] and self.due("win_note", 20.0):
                self.last["win_note"] = t
                self.note(f"winning (killed ${killed:.0f}, lost ${lost:.0f} in {WIN_S:.0f} s): reinforcements straight to the army")
            self.en_route = {w.ids[r] for r in go_now} | (self.en_route & {w.ids[r] for r in walkers})
            u = unit((goal[0] - c[0], goal[1] - c[1])) if dist(goal, c) > 0.02 else unit((self.es[0] - c[0], self.es[1] - c[1]))
            back = clip01((c[0] - ART_GAP * u[0], c[1] - ART_GAP * u[1]))
            mid = clip01((c[0] - ESC_GAP * u[0], c[1] - ESC_GAP * u[1]))
            self.push_go(w, [r for r in go_now if int(w.tm[r]) in (TOMAHAWK, PATHFINDER)], back, "join_art", 4)
            self.push_go(w, [r for r in go_now if int(w.tm[r]) == AVENGER], mid, "join_esc", 4)
            self.push_go(w, [r for r in go_now if int(w.tm[r]) not in (TOMAHAWK, PATHFINDER, AVENGER)], c, "join", 4)
            self.push_go(w, wait, stage, "stage", 6)
        else:
            self.push_go(w, [r for r in walkers if w.enemy_half(r)], stage, "retreat", 2, kind="move")
            self.push_go(w, [r for r in walkers if not w.enemy_half(r)], stage, "stage", 6)
        if self.due("army_status", 15.0):
            self.last["army_status"] = t
            self.note(f"army: {self.mode}; {len(rows)} units ({sum(1 for r in rows if w.tm[r] == TOMAHAWK)} Tomahawks, "
                      f"{sum(1 for r in rows if w.tm[r] == MD)} MDs, {sum(1 for r in rows if w.tm[r] == AVENGER)} Avengers, "
                      f"{sum(1 for r in rows if w.tm[r] == PATHFINDER)} Pathfinders), "
                      f"{len(cl)} together @({c[0]:.2f},{c[1]:.2f}), to ({goal[0]:.2f},{goal[1]:.2f})"
                      f"{' (its ' + short(w.tm[bgoal]) + ')' if bgoal is not None else ''}; killed ${killed:.0f}, lost ${lost:.0f} in {WIN_S:.0f} s"
                      f"{' (winning)' if winning else ' (losing)' if losing else ''}")


class CautiousTomahawkBot(TomahawkArmy, SuperweaponBot):
    # his Barracks: 4 MDs to the posts, the 3 Rangers for our oils (the capture upgrade after the first), the 5th MD for Fire Base 1
    OPENING_Q = (("md1", MD), ("md2", MD), ("md3", MD), ("md4", MD), ("r1", RANGER), ("upg", "upg"), ("r2", RANGER), ("r3", RANGER),
                 ("md5", MD))

    def __init__(self, spawn: int = 1, takeover_model: str | None = None, takeover_at: float | None = None, seed: int = 0,
                 level: int | None = None, slow: float | None = None):
        super().__init__(spawn, takeover_model, takeover_at, seed, slow=slow)       # slow: the slowness toolkit (OpusBot.slow_layer)
        self.ct_level = CT_DEFAULT if level is None else int(level)
        self.lv = dict(CT_LEVELS[self.ct_level])
        self.done["rally_md"] = 0.0       # no rally to the drop bot's MD spot: the MDs get their posts
        self.post_of = {}                 # post index -> MD id
        self.gar_of = {}                  # unit id -> the Fire Base id it was sent into (or is in)
        self.stage = 0                    # 0: the line and the money loop; 1: the Command Center back + more Dozers; 2: the army
        self.stage_t = {}
        self.float_since = None
        self.slots_full = False
        self.slot_dead = set()            # (box index, template): no legal place there
        self.pf_bought = False
        self.last_think = -1e9
        self.tw_init(self.lv["push_at"], self.lv["art_min"], self.lv["regroup_max"])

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
        if key in CT_SK:
            x, y, a = CT_SK[key]
            return self.M.p((x, y)), self.M.a(a)
        return super().sk(key)

    rg_busy = DestructorBot.rg_busy
    oils_first = DestructorBot.oils_first

    def armed(self) -> bool:
        return "wf" in self.done           # power upkeep (and power first for every building that takes it) from the War Factory on

    def late(self) -> bool:
        return False

    def cannon(self, w):
        return

    def scans(self, w):
        return

    def drone(self, w):
        return                             # hunt_drones() in mission(), all game

    def post_q(self, i):
        return self.M.p(POSTS[i])

    def n_posts(self):
        return len(POSTS) if "strat" in self.done else len(POSTS) - 1

    # ---------------------------------------------------------------- the posts, the garrisons, the drone
    def mission(self, w):
        if self.home is None:
            return
        self.hunt_drones(w)
        self.assign(w)
        self.posts(w)
        self.garrison(w)

    def hunt_drones(self, w):
        """his "we killed the drone in our base": the bot's drone over our base, the 2 nearest MDs at home lock it (posts or spare)"""
        drones = [r for r in w.edrone if w.d(r, self.home) < 0.35]
        for r in drones:
            if w.ids[r] not in self.drone_seen_ids:
                self.drone_seen_ids.add(w.ids[r])
                self.event("drone_seen", f"the bot's {short(w.tm[r])} seen over our base @({w.x[r]:.2f},{w.y[r]:.2f}): the MDs lock it")
        if not drones:
            return
        dr = min(drones, key=lambda r: w.hp[r])
        hunters = sorted([m for m in w.mds if not w.enemy_half(m) and w.ids[m] not in self.claimed and w.ids[m] not in self.gar_of],
                         key=lambda m: w.d(m, w.p(dr)))[:2]
        for m in hunters:
            self.lock(0, w, m, dr, ("drone", w.ids[dr]), 1.0, f"laser lock on the {short(w.tm[dr])} over our base")

    def free_md(self, w):
        taken = set(self.post_of.values()) | set(self.gar_of)
        return [r for r in w.mds if w.ids[r] not in taken and not w.enemy_half(r) and w.ids[r] not in self.claimed]

    def free_rg(self, w):
        if self.oils_first(w):
            return []                      # our oils first ("after they are captured, these [Rangers] should just go and fit into the [Fire Base]")
        busy = self.rg_busy(w)
        return [r for r in w.rangers if w.ids[r] not in self.gar_of and w.ids[r] not in busy and not w.enemy_half(r)
                and w.ids[r] not in self.claimed]

    def fb_mix(self, w, fb):
        """(MDs, Rangers) a Fire Base of ours should hold: Fire Base 1 his drawing's 1 MD and 3 Rangers; every other 3 MDs and 1 Ranger once
        the first drop zone is placed (his "after the first supply drop zone ... and then we are safe to continue making money")"""
        if w.ids[fb] == self.done.get("sid_fb1"):
            return FB1_MIX
        return FB_MIX if "sdz1" in self.done else (0, 0)

    def assign(self, w):
        """who does what: an MD on each post, the garrisons' MDs and Rangers; the rest is the army"""
        n = self.n_posts()
        for i in list(self.post_of):
            r = w.row.get(self.post_of[i])
            if r is None or int(w.tm[r]) != MD or w.inside[r] or i >= n:
                del self.post_of[i]
        for uid in list(self.gar_of):
            if uid not in w.row or self.gar_of[uid] not in w.row:
                del self.gar_of[uid]           # dead, or its Fire Base is gone (it walked out)
        pool = self.free_md(w)
        for i in range(n):
            if i in self.post_of or not pool:
                continue
            q = self.post_q(i)
            r = min(pool, key=lambda k: w.d(k, q))
            pool.remove(r)
            self.post_of[i] = w.ids[r]
            self.note(f"an MD takes post {i + 1} @({q[0]:.2f},{q[1]:.2f})")
        rgs = self.free_rg(w)
        fb1 = self.done.get("sid_fb1")
        for fb in sorted(self.mine(w, FIREBASE, True), key=lambda r: (w.ids[r] != fb1, w.ids[r])):
            fid = w.ids[fb]
            want_md, want_rg = self.fb_mix(w, fb)
            mine = [k for k, f in self.gar_of.items() if f == fid]
            have = {MD: sum(1 for k in mine if int(w.tm[w.row[k]]) == MD), RANGER: sum(1 for k in mine if int(w.tm[w.row[k]]) == RANGER)}
            room = 4 - max(int(w.contained[fb]), sum(1 for k in mine if w.inside[w.row[k]]))
            for tm, want, src in ((RANGER, want_rg, rgs), (MD, want_md, pool)):
                while have[tm] < want and src and room > 0:
                    r = min(src, key=lambda k: w.d(k, w.p(fb)))
                    src.remove(r)
                    self.gar_of[w.ids[r]] = fid
                    have[tm] += 1
                    room -= 1

    def posts(self, w):
        """his "if they see anything that is coming from the enemy base, that is a vehicle, they instantly move in and move back": a
        vehicle or aircraft of the bot within POST_R of the post, the MD walks in and laser-locks it; past POST_LEASH it walks back"""
        for i, uid in sorted(self.post_of.items()):
            if uid in self.claimed:
                continue
            r = w.row[uid]
            q, me = self.post_q(i), w.p(r)
            if dist(me, q) > POST_LEASH:
                self.unit_job(1, uid, ("postback", i), B.Order("move", [r], target_kind="point", x=q[0], y=q[1]), w.idle[r], gap=3.0)
                continue
            vs = [e for e in w.enemy if not w.struct[e] and (w.veh[e] or w.air[e]) and w.d(e, q) < POST_R]
            if vs:
                v = min(vs, key=lambda e: w.d(e, q))
                if self.lock(1, w, r, v, ("post", w.ids[v]), 1.0, f"post {i + 1}: the MD moves in and laser-locks its {short(w.tm[v])}"):
                    continue
            if dist(me, q) > POST_AT:
                self.unit_job(6, uid, ("post", i), B.Order("move", [r], target_kind="point", x=q[0], y=q[1]), w.idle[r], gap=4.0)
            else:
                self.claimed.add(uid)

    def garrison(self, w):
        for uid, fid in list(self.gar_of.items()):
            r, fb = w.row[uid], w.row[fid]
            if w.inside[r]:
                self.claimed.add(uid)
                continue
            if uid in self.claimed:
                continue
            if int(w.contained[fb]) >= 4:
                del self.gar_of[uid]           # full (others got in first): free again
                continue
            if w.ok("enter", r, fb):
                self.unit_job(3, uid, ("garrison", fid), B.Order("enter", [r], target_kind="entity", target_row=fb), w.idle[r], gap=5.0,
                              note=f"a {short(w.tm[r])} goes into the Fire Base @({w.x[fb]:.2f},{w.y[fb]:.2f})")

    # ---------------------------------------------------------------- the line: Fire Base 1, the Patriots, the Strategy Center, Fire Bases 2-3
    def tech(self, w):
        if self.corner_up is None:
            self.corner_up = (self.deep_spot(), 0.0)
        money = w.money
        wf_up = self.built_any(w, WF)
        if "sc" in self.done and "fb1" not in self.done:          # Dozer 1 after the Supply Center: his Fire Base
            q, a = self.sk("fb1")
            self.build(w, "fb1", FIREBASE, q, a, role="a", gate=self.built_any(w, PP) and money >= COST[FIREBASE], prio=2)
        if "wf" in self.done and "pat1" not in self.done:          # Dozer 2 after the War Factory: his Patriot (power first: build())
            q, a = self.sk("pat1")
            self.build(w, "pat1", PATRIOT, q, a, role="b", gate=money >= PATRIOT_COST, prio=2)
        if "fb1" in self.done and "pat2" not in self.done:         # Dozer 1 after the Fire Base: the other one
            q, a = self.sk("pat2")
            self.build(w, "pat2", PATRIOT, q, a, role="a", gate=money >= PATRIOT_COST, prio=2)
        if all(k in self.done for k in ("fb1", "pat1", "pat2")) and "strat" not in self.done:
            q, a = self.sk("strat")
            self.build(w, "strat", STRAT, q, a, gate=wf_up and money >= COST[STRAT], prio=2)
        self.tw_plan(w)                                            # Bombardment camping, Search and Destroy attacking
        if "strat" in self.done:                                   # "two more firebases"
            for key in ("fb2", "fb3"):
                if key not in self.done:
                    q, a = self.sk(key)
                    self.build(w, key, FIREBASE, q, a, gate=money >= COST[FIREBASE], prio=3)
                    break
        if "fb3" in self.done and self.phase in ("build", "tech"):
            self.set_phase("camp")
            self.mark("loop", w, "the line stands: the money loop (two drop zones, then a defence, again and again)")
        if not self.pf_bought and w.obs.sciences is not None and w.obs.sciences[SCI_PATHFINDER]:
            self.want(1, B.Order("buy_science", [], power=SCI_PATHFINDER), "general rank 3: buy the Pathfinder science", key="pf_sci", gap=3.0,
                      then=lambda: (setattr(self, "pf_bought", True), self.mark("pathfinder_science", w)))
        own = getattr(w.obs, "own_sciences", None)
        if not self.pf_bought and own is not None and own[SCI_PATHFINDER]:
            self.pf_bought = True

    # ---------------------------------------------------------------- power: his plant, then his boxes
    def power(self, w):
        if not self.armed():
            return
        made, used = self.projected_power(w)
        need = used - made + (self.upcoming if self.t - self.upcoming_t < 3.0 else 0)
        if need > 0:
            free_pp = [r for r in self.mine(w, PP, True) if w.ids[r] not in self.rods_on and not w.queue_at(r)]
            if free_pp and w.money >= COST["rods"]:
                r = free_pp[0]
                self.want(1, B.Order("queue_upgrade", [r], tmpl=RODS), f"Control Rods on a Power Plant (power {made:.0f} made v {used:.0f} used, projected)",
                          key=("rods", w.ids[r]), gap=3.0, then=lambda u=w.ids[r]: (self.rods_on.add(u), self.mark("rods" + str(len(self.rods_on)), w)))
                need -= 5
        # (addition 5) a second plant at once while short by more than one plant
        if need > 0 and len(self.mine(w, PP, False)) < (2 if need > 5 else 1) and self.t - self.done.get("pp_more", -1e9) > 6.0:
            key = next(f"ppx{k}" for k in range(1, 999) if f"ppx{k}" not in self.done)
            q, a = self.sk("ppx1") if key == "ppx1" else self.free_slot(w, PP, key)
            if q is not None and self.build(w, key, PP, q, a, gate=w.money >= COST[PP], prio=1,
                                            note=f"a Power Plant (power {made:.0f} made v {used:.0f} used, projected) @({q[0]:.3f},{q[1]:.3f})"):
                self.done["pp_more"] = self.t

    # ---------------------------------------------------------------- his boxes and his front line
    def taken_spots(self, w):
        pts = [w.p(r) for r in np.flatnonzero((w.rel == 0) & w.struct)]
        for k, v in self.done.items():
            if isinstance(k, str) and k.startswith("at_") and "sid_" + k[3:] not in self.done and self.t - self.done.get(k[3:], -1e9) < 15.0:
                pts.append(v)
        return pts

    def free_slot(self, w, tmpl, key):
        """the next of his boxes (his 3 drawn drop zones, then his rectangles, in the order drawn) with no building of ours on it and a
        legal place within SLOT_R of its middle; a box with none, or whose place the game refused, is skipped (addition 4)"""
        taken = self.taken_spots(w)
        for i, (x, y, a) in enumerate(SLOTS):
            if (i, tmpl) in self.slot_dead:
                continue
            q0, a0 = self.M.p((x, y)), self.M.a(a)
            if any(dist(q0, p) < SLOT_TAKEN for p in taken):
                continue
            q = self.nearest_legal(w, tmpl, q0, a0, SLOT_R)
            if q is None or (key, round(q[0], 3), round(q[1], 3)) in self.spots_failed:
                self.slot_dead.add((i, tmpl))
                self.note(f"{short(tmpl)}: no place in his box {i + 1} @({q0[0]:.3f},{q0[1]:.3f}): skipped")
                continue
            return q, a0
        return None, None

    def place(self, w, tmpl, q, ang, key):
        """his boxes: the spot free_slot() gave, never a wider search (it would put a drop zone in front of a production building)"""
        if isinstance(key, str) and (key.startswith("sdz") or (key.startswith("ppx") and key != "ppx1")):
            return None if (key, round(q[0], 3), round(q[1], 3)) in self.spots_failed else q
        return super().place(w, tmpl, q, ang, key)

    def def_spot(self, w, tmpl, key):
        """(addition 2) his "even spacing in this box": the point of his front line farthest from every defence of ours (placed or
        standing), with a legal place within SLOT_R; facing the bot's start"""
        defs = [w.p(r) for r in np.flatnonzero((w.rel == 0) & w.struct) if int(w.tm[r]) in (FIREBASE, PATRIOT)]
        defs += [v for k, v in self.done.items() if isinstance(k, str) and k.startswith("at_") and self.done.get("tmpl_" + k[3:]) in (FIREBASE, PATRIOT)]
        line = [self.M.p(q) for q in FRONT]
        pts = []
        for a, b in zip(line, line[1:]):
            n = max(1, int(dist(a, b) / FRONT_STEP))
            pts += [(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n) for k in range(n + 1)]
        for p in sorted(pts, key=lambda p: -min((dist(p, d) for d in defs), default=1.0))[:12]:
            ang = math.degrees(math.atan2(self.es[1] - p[1], self.es[0] - p[0]))
            q = self.nearest_legal(w, tmpl, p, ang, SLOT_R)
            if q is not None and (key, round(q[0], 3), round(q[1], 3)) not in self.spots_failed:
                return q, ang
        return None, None

    # ---------------------------------------------------------------- spending: the line's units, the loop, more Dozers, the army
    def camp(self, w):
        raxes, wfs = self.mine(w, RAX, True), self.mine(w, WF, True)
        money = w.money
        if "md5" in self.done:
            money = self.line_units(w, raxes, money)
        if self.phase not in ("camp", "attack"):
            return
        self.stage_step(w)
        if self.stage >= 2:
            money = self.army_buildings(w, money)
            money = self.army_units(w, raxes, wfs, money)
        if self.stage >= 1:
            money = self.more_dozers(w, money)
        self.money_loop(w, money)

    def line_units(self, w, raxes, money):
        """MDs for the posts and the garrisons, Rangers for the garrisons (Barracks 1)"""
        if not raxes:
            return money
        rx = raxes[0]
        fbs = self.mine(w, FIREBASE, True)
        need_md = self.n_posts() - len(self.post_of)
        need_rg = 0
        for fb in fbs:
            want_md, want_rg = self.fb_mix(w, fb)
            mine = [k for k, f in self.gar_of.items() if f == w.ids[fb]]
            need_md += max(0, want_md - sum(1 for k in mine if int(w.tm[w.row[k]]) == MD))
            need_rg += max(0, want_rg - sum(1 for k in mine if int(w.tm[w.row[k]]) == RANGER))
        queued = lambda tm: sum(1 for x in raxes for k, i in w.queue_at(x) if k == 1 and i == tm)
        spare_md = len(self.free_md(w)) + queued(MD)
        spare_rg = sum(1 for r in w.rangers if w.ids[r] not in self.gar_of and not w.enemy_half(r)) + queued(RANGER)
        for tm, need, spare in ((MD, need_md, spare_md), (RANGER, need_rg, spare_rg)):
            if need > spare and len(w.queue_at(rx)) < 2 and money >= COST[tm]:
                self.want(3, B.Order("queue_unit", [rx], tmpl=tm), f"queue {short(tm)} for the line ({need} wanted, {spare} spare)",
                          key=("line", tm), gap=1.5)
                money -= COST[tm]
        return money

    def stage_step(self, w):
        """(addition 3) money left over: FLOAT_MONEY or more for float_s (or his boxes full): stage 1 (the Command Center back, more
        Dozers), then again once they are out: stage 2 (more War Factories, the army)"""
        t, lv = w.t, self.lv
        if w.money >= lv["float_money"]:
            self.float_since = self.float_since if self.float_since is not None else t
        else:
            self.float_since = None
        floated = self.float_since is not None and t - self.float_since >= lv["float_s"]
        if self.stage == 0 and (floated or self.slots_full):
            self.stage, self.float_since = 1, None
            self.stage_t[1] = t
            self.mark("stage1", w, f"money left over (${w.money:.0f}{', his boxes full' if self.slots_full else ''}): the Command Center back "
                                   f"and {lv['dozers_more']} more Dozers")
        elif self.stage == 1:
            dz_out = len(w.dozers_all) >= 2 + lv["dozers_more"] or t - self.stage_t[1] > 150.0
            if dz_out and (floated or self.slots_full):
                self.stage, self.float_since = 2, None
                self.stage_t[2] = t
                self.mark("stage2", w, f"money left over again (${w.money:.0f}): the Supply Center back, {lv['wf_more']} more War Factories"
                                       f"{', a 2nd Barracks' if lv['rax_more'] else ''}; Tomahawks and MDs 1 to 1")

    def money_loop(self, w, money):
        """his loop: two drop zones, then a defence (his Patriot, his Fire Base, then the two in turn), again and again"""
        lv = self.lv
        n_sdz = next(k for k in range(1, 999) if f"sdz{k}" not in self.done) - 1
        n_def = next(k for k in range(1, 999) if f"def{k}" not in self.done) - 1
        if n_sdz >= lv["slots"]:
            self.slots_full = True
            return money
        if n_sdz >= 2 * (n_def + 1) and n_def < lv["defs"]:
            k = n_def + 1
            key, tmpl = f"def{k}", DEF_TMPL.get(k, PATRIOT if k % 2 else FIREBASE)
            q, a = self.sk(key) if key in CT_SK else self.def_spot(w, tmpl, key)
            cost = PATRIOT_COST if tmpl == PATRIOT else COST[FIREBASE]
            if q is not None and self.build(w, key, tmpl, q, a, gate=money >= cost, prio=4):
                money -= cost
            return money
        key = f"sdz{n_sdz + 1}"
        q, a = self.free_slot(w, SDZ, key)
        if q is None:
            if not self.slots_full:
                self.note(f"his boxes are full ({n_sdz} drop zones)")
            self.slots_full = True
            return money
        if self.build(w, key, SDZ, q, a, gate=money >= COST[SDZ], prio=4):
            money -= COST[SDZ]
        return money

    def more_dozers(self, w, money):
        """stage 1: "it should build a command center and make more [Dozers], like four more [Dozers] and keep spending money\""""
        if "cc2" not in self.done and not w.cc:
            q, a = self.sk("cc2")
            if self.build(w, "cc2", CC, q, a, gate=money >= COST[CC], prio=3):
                money -= COST[CC]
            return money
        ccs = [r for r in w.cc if w.built[r]]
        if ccs:
            q_dz = sum(1 for k, i in w.queue_at(ccs[0]) if k == 1 and i == DOZER)
            if len(w.dozers_all) + q_dz < 2 + self.lv["dozers_more"] and q_dz < 2 and money >= COST[DOZER]:
                self.want(3, B.Order("queue_unit", [ccs[0]], tmpl=DOZER), f"queue Dozer {len(w.dozers_all) + q_dz + 1} (more builders)",
                          key="dz_more", gap=2.0)
                money -= COST[DOZER]
        return money

    def army_buildings(self, w, money):
        """stage 2: the Supply Center back (the War Factories need one), his War Factories, his 2nd Barracks; one placed at a time"""
        lv = self.lv
        if not self.mine(w, SC) and "sc2" not in self.done:
            q, a = self.sk("sc2")
            if self.build(w, "sc2", SC, q, a, gate=money >= COST[SC], prio=3):
                money -= COST[SC]
            return money
        if self.built_any(w, SC):
            for k in range(1, lv["wf_more"] + 1):
                key = f"wfx{k}"
                if key in self.done:
                    continue
                q, a = self.sk(key)
                if self.build(w, key, WF, q, a, gate=money >= COST[WF], prio=3):
                    money -= COST[WF]
                return money
        if lv["rax_more"] and "rax2" not in self.done:
            q, a = self.sk("rax2")
            if self.build(w, "rax2", RAX, q, a, gate=money >= COST[RAX], prio=3):
                money -= COST[RAX]
        return money

    def army_units(self, w, raxes, wfs, money):
        """stage 2: Tomahawks from every War Factory, MDs 1 to 1 from Barracks 1, Pathfinders from Barracks 2 (rank 3); his rally lines"""
        rax2 = self.done.get("sid_rax2")
        rx_pf = next((r for r in raxes if w.ids[r] == rax2), None) if self.pf_bought else None
        rx_md = [r for r in raxes if r != rx_pf]
        for r in raxes + wfs:
            q = self.M.p(RALLY_WF) if int(w.tm[r]) == WF else self.M.p(RALLY_RAX[0 if r == (rx_md[0] if rx_md else None) else 1])
            k = ("ct_rally", w.ids[r])
            if dist(self.done.get(k, (9.0, 9.0)), q) > 0.01:
                self.want(5, B.Order("rally_point", [r], target_kind="point", x=q[0], y=q[1]), None, key=k, gap=3.0,
                          then=lambda k=k, q=q: self.done.__setitem__(k, q))
        if not self.built_any(w, STRAT):
            return money
        money = self.tw_produce(w, rx_md, wfs, money)
        if rx_pf is not None and len(w.queue_at(rx_pf)) < 2 and money >= PATHFINDER_COST:
            self.want(5, B.Order("queue_unit", [rx_pf], tmpl=PATHFINDER), "queue Pathfinder (Barracks 2)", key="ct_pf", gap=1.0,
                      then=lambda: self.mark("pathfinder1", w))
            money -= PATHFINDER_COST
        return money

    # ---------------------------------------------------------------- the mega army
    def tw_rows(self, w):
        keep = set(self.post_of.values()) | set(self.gar_of)
        return [r for r in np.flatnonzero((w.rel == 0) & ~w.inside & ~w.struct)
                if int(w.tm[r]) in (TOMAHAWK, AVENGER, PATHFINDER) or (int(w.tm[r]) == MD and w.ids[r] not in keep)]

    def tw_stage(self):
        return self.M.p(STAGE if self.stage >= 2 else HOLD)

    def army_rows(self, w):
        return self.tw_rows(w)

    def army(self, w):
        self.tomahawk_army(w)


# ---------------------------------------------------------------- games
def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m bot.scripted_cautioustomahawk")
    ap.add_argument("--spawn", type=int, default=1)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--level", type=int, default=CT_DEFAULT, choices=sorted(CT_LEVELS), help="3 = the top (default), 2 = the middle")
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--human", action="store_true", help="you play slot 0 (live, -wrbot); the Cautious Tomahawk is the other seat")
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
    extra = lambda b: {"level": b.ct_level, "level_cfg": b.lv, "stage": b.stage, "stage_t": b.stage_t, "pushes": b.n_push,
                       "regroups": b.n_regroup, "army_peak": b.peak, "drop_zones": sum(1 for k in b.done if isinstance(k, str) and k.startswith("sdz")
                                                                                   and k[3:].isdigit()),
                       "loop_defences": sum(1 for k in b.done if isinstance(k, str) and k.startswith("def") and k[3:].isdigit()),
                       "pathfinder_science": b.pf_bought}
    if a.human:
        bot = CautiousTomahawkBot(spawn=1 - a.you_spawn, takeover_model=None, seed=a.seed + 1, level=a.level)
        bot.note(f"the Cautious Tomahawk, level {bot.ct_level} ({bot.lv['name']}), v the human: {bot.lv}")
        return DH.human_game(a, bot=bot, tag=f"{LEAGUE_NAME}_human_L{a.level}_you{a.you_spawn}", title="You vs the Cautious Tomahawk", res_extra=extra)
    bot = CautiousTomahawkBot(spawn=a.spawn, takeover_model=None, seed=a.seed + 1, level=a.level)
    bot.note(f"the Cautious Tomahawk, level {bot.ct_level} ({bot.lv['name']}): {bot.lv}")
    tag = f"{LEAGUE_NAME}_s{a.spawn}_{a.seed}" + (f"_L{a.level}" if a.level != CT_DEFAULT else "")
    return DH.lockstep_game(a, bot, tag, res_extra=extra)


if __name__ == "__main__":
    sys.exit(main())
