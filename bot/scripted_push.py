"""The push protocol (9 Nov 2026), shared by the Flashbang rusher's army (bot/scripted_flashbang.py) and the Destructor's raid team
(bot/scripted_destructor.py): a blob that walks into the bot's base and keeps pushing, Rangers (and Humvees) in front, MDs behind them,
every unit fighting what comes into the army's circle, the MDs never pulled out of their place behind the Rangers.

The player's words, his Flashbang game of 9 Nov 16:20: "It first creates this first blob of units, and then pushes with those into the
enemy base. It doesn't just stand around outside of the enemy base. It just keeps pushing inside, keeps killing buildings and everything
that comes closer to its circle radius. And then one other thing is that the flashbangs, they should stand a little bit in front of the
missile defenders, because the flashbangs have less range ... So they stand in front to protect the missile defenders, and the missile
defenders have longer range. And so they stand at the back to kind of laser off anything, any vehicles that come in view while still
attacking the any building ... the same mistake that was afraid of, with the oil, for example, the oil AI, it had its own zone that it had
to hold. Here, the zone is to be behind the missile defenders, to be behind the ranges. That is the zone we want to maintain. Because right
now, it was trying to [laser lock] some Humvees, and then it just kept moving and just kept following the Humvees ... then you can just
pull away the missile defenders and kill them with ranges, and that's what I did."
His Destructor game of 16:32: "we are using the same protocol as the previous. The other AIs that just keep pushing in, and we have this
composition of rangers in front and missile defenders protecting them. The same composition, you just keep moving when it evacuates, it's
the same composition when after you evacuate. They all move together in unison and attack everything together, and everything that comes
into view, we switch targets and attack everything that is kind of attacking us, everything that will be of threat to us."

What push_fight() does for one group (the units cl around their centre c, facing its goal):
  1. The zone: an MD farther than MD_LEASH from its place behind the front (c - MD_BACK toward the goal) walks back to it with a move
     (no fight on the way), whatever it was shooting; a Ranger or Humvee the same with RG_LEASH from its place in front.
  2. Targets, threats first ("we switch targets and attack everything that is kind of attacking us"): MDs lock a vehicle within 190
     units of themselves (MD_PER_VEH at most on one; never a chase: lock(chase=False)), else a defence, then infantry in the circle,
     then a building, each within their missiles' reach; Rangers flashbang infantry in the circle, else the group's building in rifle
     reach; Humvees infantry and vehicles in the circle, else a building in reach. One order per target for all its shooters.
  3. The places: at a building, the MDs MD_STAND from it and the front RG_STAND from it; walking, just ahead of the centre ("I don't
     want to overextend"); while anything is being fought, where they stand ("They all move together in unison").
The game's data (INIZH.big, the offline Trainer): Ranger rifle 100 units, flashbang 175; MD missiles 175, laser 300 (lock() orders it
within 190); Humvee gun 150; infantry walk 20 units/s.

The artillery rank (9 Nov 17:40, the player's Tomahawk recording, for bot/scripted_cautioustomahawk.py and bot/scripted_tomahawkrush.py):
"they should always be behind the missile defenders. And missile defenders, if anything comes ... into our circle, the missile
defenders, they should just [laser lock] things instantly and kill them ... The Tomahawks ... are literally just attacking anything they
see. Because they have a much bigger range ... everything moves forward ... Missile defenders are always in front." A group with
Tomahawks (or Pathfinders) and no Rangers / Humvees: the MDs are its front (their place is the group's point), the artillery ART_GAP
behind them; at a building the MDs MD_STAND from it, the artillery ART_STAND; at a defence (Fire Base 275 units, Patriot 225 on the
ground) the MDs stop out of its reach and the Tomahawks shell it from theirs (350). Tomahawks shoot defences, then the bot's units, then
buildings, then its oils, each within 340 units and beyond their minimum range (100), never at what stands within ART_SAFE of a unit
of ours (their splash hurts ours: 50 damage in 25 units, + 20 of scatter on infantry); the game's Tomahawk does not pick targets by
itself when idle (AutoAcquireEnemiesWhenIdle = No), so every shot is ordered here. A Tomahawk with the bot's unit inside its minimum
range backs off from it. Pathfinders stand with the artillery and snipe infantry (300 units). The escort rank (the player, 9 Nov 18:10:
"for every 2 Tomahawks that we make, we should be making an Avenger ... the [Avengers] are there to counter the enemy's Tomahawks"):
Avengers stand between the MDs and the Tomahawks (ESC_GAP behind the MDs), where their point-defence lasers (ScanRange 200, AttackRange
100: BALLISTIC_MISSILE, SMALL_MISSILE) cover both ranks and their designator / air laser pick targets by themselves (AutoAcquire Yes).
Groups without these ranks: as before.
"""
from __future__ import annotations

import numpy as np

from bot import bridge as B
from bot import scripted_opus as O
from bot.scripted_opus import MD, RANGER, clip01, dist, short, unit
from bot.scripted_superweapon import COSTS, TOMAHAWK

ARMY_R = 0.12            # the group's circle: what comes this near its centre is fought ("everything that comes closer to its circle radius")
STEP = 0.06              # walking: the group's point is this far ahead of its centre
RG_AHEAD, MD_BACK = 0.02, 0.02     # walking: the front this far ahead of the group's point, the MDs this far behind it (80 units apart)
RG_STAND, MD_STAND = 0.04, 0.075   # at a building: the front this near it (rifle 100 units), the MDs this far, behind them (missiles 175)
MD_LEASH = 0.06          # an MD this far from its place behind the front walks back to it (never a chase)
RG_LEASH = 0.08          # a Ranger / Humvee this far from its place in front walks back to it
MD_HIT = 0.085           # an MD shoots what is this near it (missiles 175 units)
HV_HIT = 0.075           # a Humvee shoots a building this near it (gun 150 units)
RG_HIT = 0.05            # a Ranger shoots the group's building this near it (rifle 100 units)
LOCK_R = 0.095           # an MD locks a vehicle this near it (lock(): 190 units)
MD_PER_VEH = 3           # at most this many MDs lock one vehicle; the others keep on their target
WIN_S = 30.0             # winning / losing: what the units killed and lost in the last WIN_S s
KILL_R = 0.10            # a unit or building of its gone from the observation this near one of ours: killed (ours reveal 400 units
                         # around them, ShroudClearingRange: it cannot have left the view in a decision; MDs hit buildings from 150)
LOSE_FRAC = 0.35         # losing: this share of the value lost in WIN_S, and 1.5x more lost than killed (+$300)
DEFENCE_NAMES = ("FireBase", "PatriotBattery")
# the artillery rank (Tomahawk: AttackRange 350, MinimumAttackRange 100, PrimaryDamage 150 in 10 units + 50 in 25, ScatterRadiusVsInfantry
# 20, RadiusDamageAffects ... ALLIES; Pathfinder: sniper rifle 300 units, infantry only)
PATHFINDER = O.TID["AmericaInfantryPathfinder"]
AVENGER = O.TID["AmericaTankAvenger"]
ART = (TOMAHAWK,)
SNIPER = (PATHFINDER,)
ESCORT = (AVENGER,)
ART_GAP = 0.05           # the artillery this far behind the MDs' place (100 units)
ESC_GAP = 0.025          # the escort (Avengers) this far behind the MDs' place: 50 units from both ranks (point defence 100)
ART_STAND = 0.13         # at a building: the artillery this far from it (260 units: in its reach, beyond its minimum range)
DEF_STAND, ART_DEF = 0.15, 0.165   # at a defence, with artillery: the MDs out of its reach (300 units), the Tomahawks in theirs (330)
ART_LEASH = 0.08         # an artillery unit this far from its place walks back to it
ART_HIT, ART_MIN = 0.17, 0.055     # a Tomahawk shoots what is this near it (340 units) and not nearer (110: its minimum range 100)
ART_SAFE = 0.025         # nor what stands this near a unit of ours (its splash)
ART_PER_UNIT = 2         # at most this many Tomahawks on one of its units (a Ranger or a Humvee dies to 2); buildings: all of them
ART_OFF = 0.05           # a Tomahawk backs off this far from the bot's unit inside its minimum range
PF_HIT = 0.145           # a Pathfinder snipes infantry this near it (300 units)


class PushMixin:
    """the push protocol's pieces; the bot keeps its own modes (when to push, regroup, reinforce)"""

    def push_state(self):
        self.push_lost, self.push_killed = [], []     # (t, $): ours lost, its killed near ours (WIN_S window)
        self.push_mine, self.push_foes = {}, {}
        self.push_foe_hi = []                         # (t, its army in view $), 60 s

    # ---------------------------------------------------------------- winning or losing
    def push_score(self, w, rows):
        """what the units lost and killed in the last WIN_S s: ours = units gone from the observation; its = units and buildings gone while
        within KILL_R of one of ours (in plain sight: they did not walk out of view)"""
        t = w.t
        for k, v in self.push_mine.items():
            if k not in w.row:
                self.push_lost.append((t, v))
        self.push_mine = {w.ids[r]: COSTS[w.tm[r]] for r in rows}
        pts = np.array([w.p(r) for r in rows], dtype=float).reshape(-1, 2)
        for k, (v, q) in self.push_foes.items():
            if k not in w.row and len(pts) and float(np.min(np.hypot(pts[:, 0] - q[0], pts[:, 1] - q[1]))) < KILL_R:
                self.push_killed.append((t, v))
        seen = {}
        if len(pts):
            for e in w.enemy:
                if w.ghost[e] or "Drone" in O.NAMES[w.tm[e]]:
                    continue
                if float(np.min(np.hypot(pts[:, 0] - w.x[e], pts[:, 1] - w.y[e]))) < KILL_R:
                    seen[w.ids[e]] = (COSTS[w.tm[e]], w.p(e))
        self.push_foes = seen
        self.push_lost = [x for x in self.push_lost if t - x[0] < WIN_S]
        self.push_killed = [x for x in self.push_killed if t - x[0] < WIN_S]
        self.push_foe_hi = [x for x in self.push_foe_hi if t - x[0] < 60.0] + [(t, self.enemy_army_value(w))]

    def push_momentum(self, w, rows):
        """(winning, losing, $ lost, $ killed) over the last WIN_S s"""
        lost = sum(v for _, v in self.push_lost)
        killed = sum(v for _, v in self.push_killed)
        val = sum(COSTS[w.tm[r]] for r in rows)
        losing = lost >= LOSE_FRAC * (val + lost) and lost > 1.5 * killed + 300.0
        winning = killed >= 300.0 and killed >= lost
        return winning, losing, lost, killed

    # ---------------------------------------------------------------- orders for many units
    def push_group(self, w, rows, job, make, prio, gap=3.0):
        """one order for many units (32 at most an order; two orders go out a decision): those whose job changed, or idle gap s after the
        last send"""
        send = []
        for r in rows:
            uid = w.ids[r]
            if uid in self.claimed:
                continue
            self.claimed.add(uid)
            cur = self.job.get(uid)
            if cur is None or cur[0] != job or (w.idle[r] and self.t - cur[1] >= gap):
                send.append(r)
        for i in range(0, len(send), 32):
            part = send[i:i + 32]
            self.want(prio, make(part), None, jobs={w.ids[r]: job for r in part})

    def push_go(self, w, rows, q, tag, prio, kind="attack_move", gap=3.0):
        q = clip01(q, 0.02)
        far = []
        for r in rows:
            if w.d(r, q) <= 0.015:
                self.claimed.add(w.ids[r])
            else:
                far.append(r)
        self.push_group(w, far, (tag, round(q[0] / 0.02) * 0.02, round(q[1] / 0.02) * 0.02),
                        lambda part: B.Order(kind, part, target_kind="point", x=q[0], y=q[1]), prio, gap)

    # ---------------------------------------------------------------- where a group goes
    def push_goal(self, w, cl, c, path, st):
        """its nearest building to the group (one remembered but not there when they arrive: skipped 60 s), else the next point of path
        (st["wp"]), then the nearest place none of ours has seen for 60 s (st["sweep"]). (goal, building row or None)"""
        t = w.t
        cand = [x for x in w.estruct if w.tm[x] != O.DERRICK and self.stale.get(w.ids[x], -1.0) < t]
        b = w.near(cand, c) if cand else None
        if b is not None:
            if w.ghost[b] and w.d(b, c) < MD_STAND + 0.02 and cl and all(w.idle[r] for r in cl):
                self.stale[w.ids[b]] = t + 60.0
            return w.p(b), b
        while st["wp"] < len(path) - 1 and dist(c, path[st["wp"]]) < 0.06:
            st["wp"] += 1
        goal = path[st["wp"]]
        if st["wp"] == len(path) - 1 and dist(c, goal) < 0.08:
            sw = st.get("sweep")
            if sw is None or dist(c, sw) < 0.05:
                free = [q for q in self.SWEEP if t - self.seen_pts.get(q, -1e9) > 60.0]
                st["sweep"] = min(free, key=lambda q: dist(q, c)) if free else None
            goal = st.get("sweep") or goal
        return goal, None

    # ---------------------------------------------------------------- one group: the zone, the targets, the places
    def push_fight(self, w, cl, c, goal, bgoal, walk, tag):
        """the formation for the units cl around c, facing goal (bgoal: its building there, or None); walk: the group may walk on.
        Returns True while it fights (it stands)."""
        t = w.t
        if not cl:
            return False
        fwd = goal if dist(goal, c) > 0.02 else self.es
        u = unit((fwd[0] - c[0], fwd[1] - c[1]))
        behind = lambda q, k: (q[0] - k * u[0], q[1] - k * u[1])
        is_art = lambda r: int(w.tm[r]) in ART or int(w.tm[r]) in SNIPER
        is_esc = lambda r: int(w.tm[r]) in ESCORT
        has_art = any(is_art(r) or is_esc(r) for r in cl)
        has_front = any(not is_art(r) and not is_esc(r) and w.tm[r] != MD for r in cl)
        md_off = 0.0 if has_art and not has_front else MD_BACK     # artillery and no Rangers / Humvees: the MDs are the front
        zmd = behind(c, md_off)                                    # the MDs' zone: behind the front (or the front itself)
        zfr = (c[0] + RG_AHEAD * u[0], c[1] + RG_AHEAD * u[1])
        zart = behind(c, md_off + ART_GAP)                         # the artillery's: behind the MDs
        zesc = behind(c, md_off + ESC_GAP)                         # the escort's: between them
        foes = [e for e in w.enemy if not w.struct[e] and (w.veh[e] or w.inf[e] or w.air[e]) and "Drone" not in O.NAMES[w.tm[e]]]
        inside = [e for e in foes if w.d(e, c) < ARMY_R]
        vehs = [e for e in foes if w.veh[e] or w.air[e]]
        bld = [x for x in w.enemy if w.struct[x] and w.tm[x] != O.DERRICK and not w.ghost[x]]
        defs = [x for x in bld if any(k in O.NAMES[w.tm[x]] for k in DEFENCE_NAMES)]
        back_md, back_fr, back_art, back_esc, mds, front, arts, escs = [], [], [], [], [], [], [], []
        for r in cl:
            me = w.p(r)
            if is_art(r):
                (back_art if dist(me, zart) > ART_LEASH else arts).append(r)
            elif is_esc(r):
                (back_esc if dist(me, zesc) > ART_LEASH else escs).append(r)
            elif w.tm[r] == MD:
                (back_md if dist(me, zmd) > MD_LEASH else mds).append(r)
            else:
                (back_fr if dist(me, zfr) > RG_LEASH else front).append(r)
        if (back_md or back_fr or back_art or back_esc) and self.due(("zone_note", tag), 20.0):
            self.last[("zone_note", tag)] = t
            if has_art:
                self.note(f"the zone: {len(back_md)} MDs back to their place in front, {len(back_art)} Tomahawks / Pathfinders back behind the MDs, "
                          f"{len(back_esc)} Avengers back between them, {len(back_fr)} others back in front (a move, no chase)")
            else:
                self.note(f"the zone: {len(back_md)} MDs walk back behind the front, {len(back_fr)} back in front (a move, no chase)")
        self.push_go(w, back_md, zmd, (tag, "zmd"), 1, kind="move")
        self.push_go(w, back_fr, zfr, (tag, "zfr"), 1, kind="move")
        self.push_go(w, back_art, zart, (tag, "zart"), 1, kind="move")
        self.push_go(w, back_esc, zesc, (tag, "zesc"), 1, kind="move")
        hits, lockers, per = {}, {}, {}
        for _, r, v in sorted(((w.d(v, w.p(r)), r, v) for r in mds for v in vehs if w.d(v, w.p(r)) <= LOCK_R), key=lambda x: x[0]):
            if r in lockers or per.get(v, 0) >= MD_PER_VEH:
                continue
            lockers[r] = v
            per[v] = per.get(v, 0) + 1
        fighting = False
        walk_md, walk_fr = [], []

        def first(rows_, me, reach):
            rows_ = [x for x in rows_ if w.d(x, me) <= reach]
            return min(rows_, key=lambda x: w.d(x, me)) if rows_ else None

        for r in mds:
            uid, me = w.ids[r], w.p(r)
            if w.wslot[r] == 1:                                      # its lock is running (lock()): left alone
                self.claimed.add(uid)
                fighting = True
                continue
            v = lockers.get(r)
            where = "in front of the Tomahawks" if has_art and not has_front else "from behind the front"
            if v is not None and self.lock(1, w, r, v, ("pveh", w.ids[v]), 1.0, f"laser lock on its {short(w.tm[v])} ({where})", chase=False):
                fighting = True
                continue
            tg = first(defs, me, MD_HIT)
            if tg is None:
                tg = first([e for e in inside if w.inf[e]], me, MD_HIT)
            if tg is None:
                tg = bgoal if bgoal is not None and not w.ghost[bgoal] and w.d(bgoal, me) <= MD_HIT else first(bld, me, MD_HIT)
            if tg is not None and w.ok("attack_object", r, tg):
                hits.setdefault(tg, []).append(r)
            else:
                walk_md.append(r)
        for r in front:
            me = w.p(r)
            hv = w.tm[r] != RANGER
            near = [e for e in inside if w.inf[e] or (hv and (w.veh[e] or w.air[e]))]
            tg = min(near, key=lambda x: w.d(x, me)) if near else None
            if tg is None:
                reach = HV_HIT if hv else RG_HIT
                tg = bgoal if bgoal is not None and not w.ghost[bgoal] and w.d(bgoal, me) <= reach else (first(defs + bld, me, reach) if hv else None)
            if tg is not None and w.ok("attack_object", r, tg):
                hits.setdefault(tg, []).append(r)
            else:
                walk_fr.append(r)
        walk_art = self.art_targets(w, arts, c, foes, defs, bld, bgoal, hits) if arts else []
        fighting = fighting or bool(hits)
        # (botfix-1011: the Flashbang units "do not force-fire at all") every shot at something in view is a FORCE-FIRE (the laser
        # lock stays the MDs' vehicle order); the units that cannot be legally ordered to force-fire it get the plain attack
        for tg, rs in hits.items():
            ff = [r for r in rs if w.ok("force_attack_object", r, tg)]
            pl = [r for r in rs if r not in ff]
            if ff:
                self.push_group(w, ff, ("phitf", w.ids[tg]), lambda part, tg=tg: B.Order("force_attack_object", part, target_kind="entity", target_row=tg), 3, gap=2.0)
            if pl:
                self.push_group(w, pl, ("phit", w.ids[tg]), lambda part, tg=tg: B.Order("attack_object", part, target_kind="entity", target_row=tg), 3, gap=2.0)
        at_def = has_art and bgoal is not None and any(k in O.NAMES[w.tm[bgoal]] for k in DEFENCE_NAMES)
        md_stand = DEF_STAND if at_def else MD_STAND
        if bgoal is not None and dist(c, goal) < md_stand + STEP:
            mdq = behind(goal, md_stand)                                          # at the building: their reach, the front nearer
            frq = behind(goal, max(RG_STAND, md_stand - (MD_STAND - RG_STAND)))
            art_k = ART_DEF if at_def else ART_STAND
            artq = behind(goal, art_k)                                            # the artillery behind them, in its own reach
            escq = behind(goal, (md_stand + art_k) / 2)
        else:
            p0 = ((c[0] + STEP * u[0], c[1] + STEP * u[1]) if dist(c, goal) > STEP else goal) if walk and not fighting else c
            mdq = behind(p0, md_off)
            frq = (p0[0] + RG_AHEAD * u[0], p0[1] + RG_AHEAD * u[1])
            artq = behind(p0, md_off + ART_GAP)
            escq = behind(p0, md_off + ESC_GAP)
        self.push_go(w, walk_md, mdq, (tag, "md"), 5)
        self.push_go(w, walk_fr, frq, (tag, "fr"), 5)
        self.push_go(w, walk_art, artq, (tag, "art"), 5)
        self.push_go(w, [r for r in escs if w.ids[r] not in self.claimed], escq, (tag, "esc"), 5)
        return fighting

    def art_targets(self, w, arts, c, foes, defs, bld, bgoal, hits):
        """the artillery rank's shots (added to hits); returns the units with none (they walk). Tomahawks: a defence, then the bot's units,
        then the group's building, then any building, then its oils, each within ART_HIT and beyond ART_MIN, none within ART_SAFE of a unit
        of ours; one with the bot's unit inside its minimum range backs off. Pathfinders: infantry within PF_HIT."""
        own = np.flatnonzero((w.rel == 0) & ~w.struct & ~w.inside)
        oxy = np.stack([w.x[own], w.y[own]], 1).astype(float) if len(own) else np.zeros((0, 2))
        clear = lambda e: not len(oxy) or float(np.min(np.hypot(oxy[:, 0] - w.x[e], oxy[:, 1] - w.y[e]))) >= ART_SAFE
        oils = [x for x in w.enemy if w.tm[x] == O.DERRICK]
        ground = [e for e in foes if not w.air[e]]
        per, walk = {}, []
        for r in arts:
            uid, me = w.ids[r], w.p(r)
            if uid in self.claimed:
                continue
            if int(w.tm[r]) in SNIPER:
                inf = [e for e in foes if w.inf[e] and w.d(e, me) <= PF_HIT]
                tg = min(inf, key=lambda e: w.d(e, me)) if inf else None
            else:
                close = [e for e in ground if w.d(e, me) < ART_MIN]
                if close:                    # inside its minimum range: it cannot shoot it; back off (the MDs deal with it)
                    e = min(close, key=lambda k: w.d(k, me))
                    v = unit((me[0] - w.x[e], me[1] - w.y[e]))
                    q = clip01((me[0] + ART_OFF * v[0], me[1] + ART_OFF * v[1]))
                    self.unit_job(2, uid, ("artoff", w.ids[e]), B.Order("move", [r], target_kind="point", x=q[0], y=q[1]), w.idle[r], gap=1.0)
                    continue
                inr = lambda e: ART_MIN <= w.d(e, me) <= ART_HIT and clear(e)
                pick = lambda xs, key: min(xs, key=key) if xs else None
                tg = pick([d for d in defs if inr(d)], lambda e: w.d(e, me))
                if tg is None:
                    tg = pick([e for e in ground if inr(e) and per.get(e, 0) < ART_PER_UNIT], lambda e: w.d(e, c))
                    if tg is not None:
                        per[tg] = per.get(tg, 0) + 1
                if tg is None and bgoal is not None and not w.ghost[bgoal] and inr(bgoal):
                    tg = bgoal
                if tg is None:
                    tg = pick([b for b in bld if inr(b)], lambda e: w.d(e, me))
                if tg is None:
                    tg = pick([d for d in oils if inr(d)], lambda e: w.d(e, me))
            if tg is not None and w.ok("attack_object", r, tg):
                hits.setdefault(tg, []).append(r)
            else:
                walk.append(r)
        return walk

    def front_centre(self, w, rows):
        """the group's point for the formation: the middle of its MDs and front units (its artillery stands behind them, so the median of
        all would drift back every decision while it stands)"""
        fr = [r for r in rows if int(w.tm[r]) not in ART and int(w.tm[r]) not in SNIPER and int(w.tm[r]) not in ESCORT]
        return self.centre_of(w, fr or rows)

    def centre_of(self, w, rows):
        return (float(np.median([w.x[r] for r in rows])), float(np.median([w.y[r] for r in rows])))
