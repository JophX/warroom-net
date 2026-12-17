"""The Flashbang rusher (9 Nov 2026; league name flashbang): a scripted bot that pumps Rangers (set on flashbangs) and Missile
Defenders, 1 to 2, out of two Barracks and walks them forward across the map into the bot's base. USA v USA. The player's sketch:
C:\\WarRoomBot\\scripted\\sketches\\Flash Bang rusher\\ (brief.md: the build order with coordinates, spawn 1 frame; transcript.json: his
explanation, the spec; A.png).

His words (the recording of 9 Nov, 12:35):
  "you start with a Dozer and you create one more Dozer. This first Dozer is going to be creating a Power Plant ... The Dozer, as soon
  as it comes out of the Command Center, it's just going to move here ... builds a Barak immediately ... facing the enemy ... there
  should be a little bit of gap between the Command Center and the Barak ... So the Dozer doesn't get bagged."
  "We are queueing up three ranges ... and then we queue up the capture upgrade ... and we queue up the Flashbang upgrade immediately ...
  these units, I want to go capture the oil. And then ... this one, of course, it just continues making its ... supply center, all the
  standard things"
  "This strategy kicks in when we see that the enemy did not make any defense ... after it builds the Barak, it builds another Barak ...
  facing the enemy again ... after we capture our oils ... we're going to have a ratio of one to two ... for every Ranger we make, we are
  going to have two missile defenders ... whenever we have a full ratio, we just go ... move it forward into this position, into the
  middle of the map."
  "Since the enemy doesn't have any defense, we can just keep working them [forward] ... the missile defenders lock on any vehicle that's
  coming closer to us ... we keep pumping out ... and we keep the correct ratio ... We set rally points in, like, very in front of the
  enemy. And we just keep killing. And ... our Rangers are set on flashbangs ... we just keep killing anything that we get close to."
  "the missile defenders always prioritize vehicles that come into our line of sight ... even if we have a building closer to us, the
  missile defenders should lock onto the vehicles, because vehicles are very dangerous ... the Rangers are there to protect us from
  infantry ... attack with flashbangs, anything that comes close ... The missile defenders are there, they always have to be there,
  because otherwise we get [countered]. And then they're also good for killing buildings ... move forward, we keep moving forward and
  clearing the whole map ... I don't want to overextend ... we just keep pumping out of these two barracks."

How it plays (the base is the super weapon bot's: its frame and spawn mirroring, build(), the Dozers' safety and upkeep, power
upkeep, the SpyDrone, the Rangers that capture our oils; nothing is sold; no War Factory):
  1. The opening as drawn (brief.md, spawn 1; mirrored at spawn 0): Dozer 1 the Power Plant, then the Supply Center; Dozer 2 (queued at
     0:00) walks to the Barracks spot in front of the Command Center and builds Barracks 1 (facing the bot), then Barracks 2. Barracks
     1 queues 3 Rangers (our oils), the capture upgrade, then the Flashbang upgrade.
  2. Then both Barracks pump 1 Ranger to 2 MDs, all the money, rallied to the army. Every Ranger is switched to flashbangs once the
     upgrade is done.
  3. The first blob, then the push (the player's game of 9 Nov 16:20, level 3: "It first creates this first blob of units, and then
     pushes with those into the enemy base. It doesn't just stand around outside of the enemy base. It just keeps pushing inside, keeps
     killing buildings and everything that comes closer to its circle radius"): the army gathers in the middle of the map (his drawn
     Ranger and 2 MDs); at 6 ("6 for the first rush") it walks into the bot's base, at its nearest building, then the next (none known:
     along his arrow into its base, then a sweep). It stands and fights while anything is in reach, then walks on; its point is always
     just ahead of its own centre ("I don't want to overextend"). (That game: the old gate, below, never opened: 0 pushes, 24 units
     waiting in the middle.)
  4. The formation ("the flashbangs, they should stand a little bit in front of the missile defenders, because the flashbangs have less
     range ... the missile defenders have longer range. And so they stand at the back to kind of laser off anything, any vehicles that come
     in view while still attacking the any building"): the Rangers in front, the MDs behind them; at a building the Rangers 80 units from
     it, the MDs 150 (the game's data: Ranger rifle 100, flashbang 175; MD missiles 175, laser 300). MDs lock a vehicle within 190 units
     (3 at most on one: the others keep on their target), else a defence, then infantry in the army's circle, then a building, in reach;
     Rangers flashbang infantry in the circle. The formation, the zone and the targets are the push protocol (bot/scripted_push.py),
     shared with the Destructor's raid team.
  5. The zone ("Here, the zone is to be behind the missile defenders, to be behind the ranges. That is the zone we want to maintain.
     Because right now, it was trying to [laser lock] some Humvees, and then it just kept moving and just kept following the Humvees ...
     you can just pull away the missile defenders and kill them with ranges"): an MD farther than MD_LEASH from its place behind the
     Rangers walks back to it (a move: no fight on the way), whatever it was shooting, and MDs never chase a vehicle past their reach
     (lock(chase=False)); a Ranger the same with RG_LEASH from its place in front.
  6. Reinforce or regroup ("when I see that I'm killing a lot, that's when I want to reinforce that army that's already there as fast as
     possible. But when I'm losing, sending one unit one by one is just wasting them. So you fall back"): winning (more killed than lost
     near the army in the last 30 s, $300+): every new unit straight to the army, the rally points at it; otherwise new units gather in
     the middle and go to the army in groups of 3+. Losing (35% of the army's value lost in 30 s, 1.5x more than it killed) or under 3
     left together: the army walks back to the middle (a move) and makes a blob again; it pushes again at 6+ once the blob is worth the
     bot's army that beat it (the most of it seen in the last 60 s), or at 18 whatever.
  Every Ranger is on flashbangs once the upgrade is done. The old gate (his answers of 9 Nov ~12:55: buildings in front of his attack
  lines that no Fire Base protects) is gone from the standalone bot ("standalone bot always plays it. The hybrid should check for
  defenses"); open_targets() stays for the hybrid.
Levels (FB_LEVELS): 3 = the top (default): both Barracks pump; money left over for 20 s with both busy buys a 3rd Barracks. 2 = the middle
(the fallback): Barracks 1 pumps. Both push first at 6.

Our additions, each logged when it acts:
  1. The army walks to a point just ahead of its own centre, never to the far target at once, and on only with MIN_GO together.
  2. A 3rd Barracks at the top level when money floats (all the money spent).
  3. The rally points: the army when it is winning, the middle of the map otherwise (updated every RALLY_S).
  4. A building remembered but not there when the army arrives is skipped for 60 s.
  5. At most MD_PER_VEH MDs lock one vehicle; the army stands while anything is in reach and walks on when nothing is.
  6. The regroup's size: worth the bot's army that beat it, or REGROUP_MAX x push_at units.

    python -m bot.scripted_flashbang --spawn 1 --seed 3001 [--level 3]      # one lockstep game v the main bot
    python -m bot.scripted_flashbang --human --level 3 --you-spawn 1         # you v the Flashbang rusher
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
from bot.scripted_oilkiller import OilKillerBot  # noqa: E402
from bot.scripted_opus import MD, RANGER, RAX, dist, short  # noqa: E402
from bot.scripted_superweapon import COST, COSTS, SuperweaponBot  # noqa: E402
from bot.scripted_push import WIN_S, PushMixin  # noqa: E402

OUT = r"C:\WarRoomBot\scripted_flashbang"


def seg_d(p, a, b):
    """distance from p to the segment ab"""
    vx, vy = b[0] - a[0], b[1] - a[1]
    n2 = vx * vx + vy * vy
    k = 0.0 if n2 <= 1e-12 else max(0.0, min(1.0, ((p[0] - a[0]) * vx + (p[1] - a[1]) * vy) / n2))
    return math.hypot(p[0] - a[0] - k * vx, p[1] - a[1] - k * vy)
LEAGUE_NAME = "flashbang"
FLASH_UPG, FLASH_COST, FLASH_SLOT = 25, 800, 1      # Upgrade_AmericaRangerFlashBangGrenade (upgrade_rules.json, $800); the SECONDARY weapon

# brief.md, Scenario A (spawn 1 frame, used through self.M): x, y, facing
FB_SK = {"pp": (0.770, 0.191, 42.0), "rax": (0.740, 0.295, 127.0), "sc": (0.816, 0.123, 83.0), "rax2": (0.800, 0.336, 133.0)}
STAGE = (0.505, 0.530)                              # the middle of the map: his drawn Ranger and 2 MDs (6:17-6:23)
PUSH = [(0.452, 0.573), (0.293, 0.705)]             # his arrow (6:53): forward, toward the bot's base; then its base itself
# his attack lines (7:55-8:02; "the lines for the fuse for the attack"), spawn 1 frame: a building of the bot on our side of any of them
# is in front; the gate (the player, 9 Nov answers): "If there are buildings before any of those lines, then we attack. But if ... there is
# a defense that's preceding and protecting all those buildings ... then we don't attack"; the defence that counts: "fire bases only"
LINES = [((0.306, 0.607), (0.416, 0.662)), ((0.230, 0.619), (0.406, 0.701)), ((0.415, 0.758), (0.129, 0.614)),
         ((0.085, 0.601), (0.414, 0.810)), ((0.421, 0.855), (0.043, 0.609))]
PROTECT_R = 0.16         # (the hybrid's check) a Fire Base protects what is this near it, or this near the way to it (300 units + a margin)
# the army (the player's game of 9 Nov 16:20): the formation, the zone and the targets are the push protocol's (bot/scripted_push.py)
JOIN_R = 0.12            # the army is the units this near its centre; the others are reinforcements
STAGE_R = 0.08           # the blob: the units this near the middle of the map
MIN_GO = 3               # fewer together: the army is beaten (regroup); reinforcements go to the army in groups of at least this many
REGROUP_MAX = 3          # the regrouped blob goes again at this many times push_at, whatever beat it
RALLY_S = 5.0
FLOAT_MONEY, FLOAT_S = 1500.0, 20.0

# push_at: the first push goes at this many in the middle of the map ("6 for the first rush"; then no waves)
FB_LEVELS = {2: dict(name="middle", raxes=1, push_at=6, rax_max=2),
             3: dict(name="top", raxes=2, push_at=6, rax_max=3)}
FB_DEFAULT = 3


class FlashbangBot(PushMixin, SuperweaponBot):
    OPENING_Q = (("r1", RANGER), ("r2", RANGER), ("r3", RANGER), ("upg", "upg"))

    def __init__(self, spawn: int = 1, takeover_model: str | None = None, takeover_at: float | None = None, seed: int = 0,
                 level: int | None = None, slow: float | None = None):
        super().__init__(spawn, takeover_model, takeover_at, seed, slow=slow)       # slow: the slowness toolkit (OpusBot.slow_layer)
        self.fb_level = FB_DEFAULT if level is None else int(level)
        self.lv = dict(FB_LEVELS[self.fb_level])
        self.lv["push_at"] = max(3, round(self.jit("push_at", self.lv["push_at"])))      # botfix-1011: the first push at 5..7, not always 6
        self.done["wf"] = 0.0             # no War Factory (the base's opening would build one after the Barracks)
        self.done["rally_md"] = 0.0       # the Barracks rally at the army (rally() below)
        self.done["scan"] = 0.0
        self.mode = "gather"              # gather (the first blob) / attack (the push) / regroup (back to the middle, a blob again)
        self.wp = 0                       # the next waypoint of the push when no building of its is known (len(PUSH): its base)
        self.army_c = None                # the army's centre
        self.goal = None
        self.flashed = set()              # Rangers switched to flashbangs
        self.n_push = 0
        self.float_since = None
        self.peak = 0
        self.push_state()                 # the push protocol's tally: what the army killed and lost (bot/scripted_push.py)
        self.pst = {"wp": 0, "sweep": None}
        self.winning = False
        self.en_route = set()             # reinforcements on their way to the army
        self.n_regroup = 0
        self.beaten_by = 0.0              # the bot's army value that beat ours (the regroup waits for a blob worth it)

    # ---------------------------------------------------------------- the base's hooks
    def sk(self, key):
        if key in FB_SK:
            x, y, a = FB_SK[key]
            return self.M.p((x, y)), self.M.a(a)
        return super().sk(key)

    rax2_row = OilKillerBot.rax2_row

    def armed(self) -> bool:
        return "rax2" in self.done

    def late(self) -> bool:
        return False

    def cannon(self, w):
        return

    def mission(self, w):
        return

    def scans(self, w):
        return

    def sells(self, w):
        if "rax2" in self.done and self.phase == "build":
            self.set_phase("tech")

    def tech(self, w):
        """Barracks 2 right after Barracks 1 (Dozer 2); the Flashbang upgrade after the capture upgrade; Rangers to flashbangs; rally"""
        t = w.t
        if self.corner_up is None:
            self.corner_up = (self.deep_spot(), 0.0)
        if "rax" in self.done and "rax2" not in self.done:
            q, a = self.sk("rax2")
            self.build(w, "rax2", RAX, q, a, role="b", gate=w.money >= COST[RAX], prio=1)
        raxes = self.mine(w, RAX, True)
        if raxes and "upg" in self.done and "flash" not in self.done:
            if w.upgrade(FLASH_UPG) > 0:
                self.done["flash"] = t
            elif w.money >= FLASH_COST:
                self.want(3, B.Order("queue_upgrade", [raxes[0]], tmpl=FLASH_UPG), "queue the Flashbang upgrade", key="flash", gap=1.0,
                          then=lambda: self.done.setdefault("flash", self.t))
        if w.upgrade(FLASH_UPG) == 2:
            self.mark("flash_done", w, "Flashbang upgrade done: every Ranger on flashbangs")
            todo = [r for r in w.rangers if w.ids[r] not in self.flashed and w.ids[r] not in self.claimed]
            if todo:
                self.want(2, B.Order("switch_weapon", todo, power=FLASH_SLOT), None, key="flashbang", gap=1.0,
                          then=lambda ids=[w.ids[r] for r in todo]: self.flashed.update(ids))
        front = self.front(w)
        for r in raxes:
            k = ("rally", w.ids[r])
            if self.due(k, RALLY_S) and dist(self.done.get(("rally_at", w.ids[r]), (9, 9)), front) > 0.05:
                self.want(5, B.Order("rally_point", [r], target_kind="point", x=front[0], y=front[1]), None, key=k, gap=RALLY_S,
                          then=lambda u=w.ids[r], f=front: self.done.__setitem__(("rally_at", u), f))

    # ---------------------------------------------------------------- the army
    def oil_rangers(self):
        return set(self.der_of.values()) | set(self.cap_sent)

    def army_rows(self, w):
        busy = self.oil_rangers()
        return [r for r in np.flatnonzero((w.rel == 0) & ~w.inside & ~w.struct)
                if int(w.tm[r]) == MD or (int(w.tm[r]) == RANGER and w.ids[r] not in busy)]

    def home_rangers(self, w):
        """the base's Rangers take our 3 oils (his "these units, I want to go capture the oil"); every other Ranger is the army's, so
        it is held out of that logic (which would send a Ranger in the bot's half to capture its derricks)"""
        oil = self.oil_rangers()
        need = 3 - len(set(self.der_of.values()))
        held = []
        for r in w.rangers:
            uid = w.ids[r]
            if uid in oil or uid in self.claimed:
                continue
            if need > 0 and not w.enemy_half(r) and any(w.rel[d] != 0 and not w.enemy_half(d) for d in w.derricks):
                need -= 1
                continue
            held.append(uid)
        self.claimed.update(held)
        try:
            super().home_rangers(w)
        finally:
            self.claimed.difference_update(held)

    def path(self):
        return [self.M.p(q) for q in PUSH] + [self.es]

    def front(self, w):
        """where new units go (the rally points): the army when it is winning (his "when I see that I'm killing a lot, that's when I want
        to reinforce that army that's already there as fast as possible"), else the middle of the map (the blob)"""
        if self.mode == "attack" and self.winning and self.army_c is not None:
            return self.army_c
        return self.M.p(STAGE)

    def centre(self, w, rows):
        return (float(np.median([w.x[r] for r in rows])), float(np.median([w.y[r] for r in rows])))

    # ---------------------------------------------------------------- the hybrid's check (his answers of 9 Nov ~12:55): his lines and its Fire Bases
    def before(self, q):
        """on our side of at least one of his lines"""
        h = self.home
        for a, b in ((self.M.p(p1), self.M.p(p2)) for p1, p2 in LINES):
            sq = (b[0] - a[0]) * (q[1] - a[1]) - (b[1] - a[1]) * (q[0] - a[0])
            sh = (b[0] - a[0]) * (h[1] - a[1]) - (b[1] - a[1]) * (h[0] - a[0])
            if sq * sh > 0:
                return True
        return False

    def fire_bases(self, w):
        return [w.p(r) for r in w.estruct if "FireBase" in O.NAMES[w.tm[r]]]

    def open_targets(self, w, frm):
        """its buildings in front (before one of his lines) that no Fire Base protects: none within PROTECT_R of the building or of the
        straight way to it from frm"""
        fbs = self.fire_bases(w)
        out = []
        for s in w.estruct:
            nm = O.NAMES[w.tm[s]]
            if w.tm[s] == O.DERRICK or "FireBase" in nm or self.stale.get(w.ids[s], -1.0) >= w.t:
                continue
            q = w.p(s)
            if self.before(q) and not any(dist(f, q) < PROTECT_R or seg_d(f, frm, q) < PROTECT_R for f in fbs):
                out.append(s)
        return out

    # ---------------------------------------------------------------- the army (the player's game of 9 Nov 16:20)
    def army(self, w):
        """the first blob in the middle -> the push (the push protocol: bot/scripted_push.py) -> back to the middle when losing; new units
        straight to the army when it is winning, else in groups from the middle"""
        t = w.t
        allrows = self.army_rows(w)
        self.push_score(w, allrows)
        rows = [r for r in allrows if w.ids[r] not in self.claimed]
        if not rows:
            self.army_c = None
            return
        lv = self.lv
        stage = self.M.p(STAGE)
        self.peak = max(self.peak, len(rows))
        threat = self.threats(w)
        winning, losing, lost, killed = self.push_momentum(w, allrows)
        self.winning = winning
        if self.mode != "attack":
            self.army_c = stage
        elif self.army_c is None:
            self.army_c = self.centre(w, rows)
        cl = [r for r in rows if w.d(r, self.army_c) < JOIN_R]
        c = self.centre(w, cl) if cl and self.mode == "attack" else self.army_c
        # ---- the modes: the blob in the middle -> the push -> (losing) back to the middle
        if self.mode != "attack":
            blob = [r for r in rows if w.d(r, stage) < STAGE_R]
            ready = len(blob) >= lv["push_at"] and not threat
            if ready and self.mode == "regroup":
                ready = sum(COSTS[w.tm[r]] for r in blob) >= self.beaten_by or len(blob) >= REGROUP_MAX * lv["push_at"]
            if ready:
                self.mode, self.pst = "attack", {"wp": 0, "sweep": None}
                self.n_push += 1
                self.push_lost, self.push_killed, self.en_route = [], [], set()
                cl, c = blob, self.centre(w, blob)
                self.mark(f"push{self.n_push}", w, f"PUSH {self.n_push}: the blob of {len(blob)} ({sum(1 for r in blob if w.tm[r] == MD)} MDs) walks into "
                          f"the bot's base and keeps pushing: Rangers in front, MDs behind them")
        elif losing or len(cl) < MIN_GO:
            self.mode = "regroup"
            self.n_regroup += 1
            self.beaten_by = max([v for _, v in self.push_foe_hi] + [0.0])
            self.mark(f"regroup{self.n_regroup}", w, f"REGROUP {self.n_regroup}: losing (lost ${lost:.0f}, killed ${killed:.0f} in the last {WIN_S:.0f} s; "
                      f"{len(cl)} together): back to the middle of the map to make a blob again; it goes again at {lv['push_at']}+ worth the "
                      f"${self.beaten_by:.0f} of the bot's army it saw, or at {REGROUP_MAX * lv['push_at']}")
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
                elif w.ok("attack_object", r, e):
                    typ = "force_attack_object" if w.ok("force_attack_object", r, e) else "attack_object"      # botfix-1011: force-fire
                    self.unit_job(2, w.ids[r], ("def", w.ids[e], typ), B.Order(typ, [r], target_kind="entity", target_row=e), w.idle[r], gap=2.0)
        cls = {r for r in cl if r not in home}
        cl = [r for r in cl if r in cls]
        walkers = [r for r in rows if r not in home and r not in cls]
        # ---- the army: the push protocol (in the middle: the formation facing its base, no walk)
        if self.mode == "attack":
            goal, bgoal = self.push_goal(w, cl, c, self.path(), self.pst)
            self.push_fight(w, cl, c, goal, bgoal, len(cl) >= MIN_GO, "fb")
        else:
            goal, bgoal = stage, None
            self.push_fight(w, cl, c, stage, None, False, "fb")
        # ---- the others: reinforcements (winning: straight to the army; else in groups of MIN_GO from the middle), or the retreat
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
            self.push_go(w, go_now, c, "join", 4)
            self.push_go(w, wait, stage, "stage", 6)
        else:
            self.push_go(w, [r for r in walkers if w.enemy_half(r)], stage, "retreat", 2, kind="move")
            self.push_go(w, [r for r in walkers if not w.enemy_half(r)], stage, "stage", 6)
        if self.due("army_status", 15.0):
            self.last["army_status"] = t
            self.note(f"army: {self.mode}; {len(rows)} units ({sum(1 for r in rows if w.tm[r] == MD)} MDs, {sum(1 for r in rows if w.tm[r] == RANGER)} "
                      f"Rangers), {len(cl)} together @({c[0]:.2f},{c[1]:.2f}), to ({goal[0]:.2f},{goal[1]:.2f})"
                      f"{' (its ' + short(w.tm[bgoal]) + ')' if bgoal is not None else ''}; killed ${killed:.0f}, lost ${lost:.0f} in {WIN_S:.0f} s"
                      f"{' (winning)' if winning else ' (losing)' if losing else ''}")

    # ---------------------------------------------------------------- spending: all of it on the 1:2
    def camp(self, w):
        t = w.t
        lv = self.lv
        if "upg" not in self.done:
            return                                       # the opening's queue at Barracks 1 first
        r2 = self.rax2_row(w)
        raxes = self.mine(w, RAX, True)
        r1 = [r for r in raxes if r2 is None or r != r2]
        extra = [r for r in r1[1:]]
        pump = (r1[:1] + ([r2] if r2 is not None and lv["raxes"] >= 2 else []) + extra)
        money = w.money - (FLASH_COST if "flash" not in self.done else 0.0)
        busy = self.oil_rangers()
        n_rg = sum(1 for r in w.rangers_all if w.ids[r] not in busy)
        n_md = len(w.mds_all)
        for rx in pump:
            q = w.queue_at(rx)
            q_md = sum(1 for x in pump for k, i in w.queue_at(x) if k == 1 and i == MD)
            q_rg = sum(1 for x in pump for k, i in w.queue_at(x) if k == 1 and i == RANGER)
            if len(q) >= 2:
                continue
            tm = MD if n_md + q_md < 2 * max(1, n_rg + q_rg) else RANGER
            if money < COST[tm]:
                break
            self.want(4, B.Order("queue_unit", [rx], tmpl=tm), f"queue {short(tm)} (1 Ranger to 2 MDs: {n_rg + q_rg} to {n_md + q_md})",
                      key=("pump", w.ids[rx]), gap=0.8)
            money -= COST[tm]
            if tm == MD:
                n_md += 1
            else:
                n_rg += 1
        # (addition 3) money left over with every Barracks busy: one more Barracks, up to rax_max
        allbusy = bool(pump) and all(len(w.queue_at(x)) >= 2 for x in pump)
        if money >= FLOAT_MONEY and allbusy and len(raxes) + len(self.mine(w, RAX, False)) < lv["rax_max"]:
            self.float_since = self.float_since if self.float_since is not None else t
        else:
            self.float_since = None
        if self.float_since is not None and t - self.float_since >= FLOAT_S and raxes:
            key = next(f"raxx{k}" for k in range(1, 9) if f"raxx{k}" not in self.done)
            if key not in self.spot2:
                self.spot2[key] = (self.nearest_legal(w, RAX, w.p(raxes[-1]), self.sk("rax2")[1], 0.12), self.sk("rax2")[1])
            q, a = self.spot2[key]
            if q is not None and self.build(w, key, RAX, q, a, gate=True, prio=4):
                self.note(f"money floats (${w.money:.0f}, every Barracks busy {FLOAT_S:.0f} s): one more Barracks")


# ---------------------------------------------------------------- games
def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m bot.scripted_flashbang")
    ap.add_argument("--spawn", type=int, default=1)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--level", type=int, default=FB_DEFAULT, choices=sorted(FB_LEVELS), help="3 = the top (default), 2 = the middle")
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--human", action="store_true", help="you play slot 0 (live, -wrbot); the Flashbang rusher is the other seat")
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
    extra = lambda b: {"level": b.fb_level, "level_cfg": b.lv, "pushes": b.n_push, "regroups": b.n_regroup, "army_peak": b.peak, "flashed": len(b.flashed)}
    if a.human:
        bot = FlashbangBot(spawn=1 - a.you_spawn, takeover_model=None, seed=a.seed + 1, level=a.level)
        bot.note(f"the Flashbang rusher, level {bot.fb_level} ({bot.lv['name']}), v the human: {bot.lv}")
        return DH.human_game(a, bot=bot, tag=f"{LEAGUE_NAME}_human_L{a.level}_you{a.you_spawn}", title="You vs the Flashbang rusher", res_extra=extra)
    bot = FlashbangBot(spawn=a.spawn, takeover_model=None, seed=a.seed + 1, level=a.level)
    bot.note(f"the Flashbang rusher, level {bot.fb_level} ({bot.lv['name']}): {bot.lv}")
    tag = f"{LEAGUE_NAME}_s{a.spawn}_{a.seed}" + (f"_L{a.level}" if a.level != FB_DEFAULT else "")
    return DH.lockstep_game(a, bot, tag, res_extra=extra)


if __name__ == "__main__":
    sys.exit(main())
