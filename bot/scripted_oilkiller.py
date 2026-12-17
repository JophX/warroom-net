"""The Oil Killer ("oil kill rush", 9 Nov 2026; league name oilkiller): a scripted bot that drops 5 MDs and 3 Rangers next to the
bot's oils and kills them, wave after wave, then camps behind a wall of defences. The player's sketch: C:\\WarRoomBot\\scripted\\sketches\\
oil kill rush\\ (brief.md: the build order with coordinates, spawn 1 frame; transcript.json: his explanation, the spec; A.png).

His words (the recording of 9 Nov, 12:20):
  "Dozer1, the one that you spawn with, is going to build a Power Plant immediately ... While Dozer2 is going to come here and build a
  Barrack ... when Dozer1 is done, it's going to come and build a supply center ... when Dozer2 is finished with the Barrack, it's going
  to queue up five missile defenders, and it's going to queue up three ranges ... After it's done immediately building the Barracks,
  it's going to come to build the second Barracks immediately ... when this second Barracks is done, we are going to queue up three
  ranges and then the capture upgrades. This is capture our oil."
  "after the five missile defenders and three ranges are finished here, we're going to load them up in a [Chinook] and go into the enemy
  base in either of these positions ... some kind of circle around it that if anything comes into that circle, we kill it. Anything
  outside of that and it's not attacking us, we leave it alone ... The missile defenders are going to laser lock any vehicles ... if
  there is nothing that's coming into our line of sight and into this box area, we keep attacking the oil ... We don't move out of this
  box area ... If it goes outside of our line of sight and we can't reach it without leaving our circle, we leave it."
  "Just force fire the oil and kill them ... the three rangers are just standing guard at this position while the three missile
  defenders are standing a little bit behind them ... After killing this oil, kill this one, kill this one."
  "we don't leave the Chinook into the enemy base. Every time, after we attack the oil, we go back into our base immediately, the Chinook
  goes back."
  "After we capture our oils ... four missile defenders into [the second Barracks] ... three rangers and one missile defender into [the
  first] ... producing at the fastest speed of the same composition ... keep loading them up in the Chinook and going into the enemy base."
  "When the enemy has no oils ... we stop dropping ... We are going to just start camping ... We just spam defenses. At the highest level,
  it's just going to spam an insane amount of defenses ... when we have, for example, two defenses, we could start with our strategy
  center sitting at this position again ... And then we set bombardment. That is also extra defense. And then we put some defense, more
  defense as we are just waiting because now the enemy has to attack this."

How it plays (the base is the super weapon bot's: its sketch frame and spawn mirroring, build(), the Dozers' safety and upkeep, power
upkeep, the SpyDrone, the Rangers that capture our oils; nothing is sold; no War Factory):
  1. The opening as drawn (brief.md, spawn 1; mirrored at spawn 0): Dozer 1 the Power Plant, then the Supply Center; Dozer 2 (queued at
     0:00) Barracks 1, then Barracks 2 at once. Barracks 1 queues 5 MDs and 3 Rangers (the raid); Barracks 2 3 Rangers and the capture
     upgrade (our oils, the base's Ranger logic).
  2. The raid: the 8 board the Supply Center's free Chinook, fly straight to one of his two drop spots by the bot's oils and get out; the
     Chinook goes home at once. The team holds a circle of CIRCLE_R round the drop spot: the Rangers stand guard on the bot's side, the
     MDs force-fire its derricks one after the other; a vehicle that comes into the circle is laser-locked, infantry is shot; nothing
     outside the circle is chased, and a unit that strays past it walks back.
  3. Waves: Barracks 2 makes 4 MDs and Barracks 1 3 Rangers and 1 MD; each wave of 5 MDs and 3 Rangers flies as soon as it is ready.
  4. The bot has no oil left (each of its 3 derricks seen gone: its spot in view, no derrick there): no more drops; camp. Defences at
     his drawn spots, then the super weapon bot's Fire Base spots, then ever wider round the front; the Strategy Center (his "same
     spot") after 2 defences, then Bombardment.
Levels (OK_LEVELS): 3 = the top (default; "the highest level ... an insane amount of defenses"): both Barracks make waves; every dollar
goes to Fire Bases in the camp (his "fire bases only"); a 3rd Dozer builds them. 2 = the middle (the fallback): waves from Barracks 1
only, 5 defences.

Our additions, each logged when it acts:
  1. The drop spot: of his two, the one with more of the bot's live oils within reach, then the less anti-air (ties: his first).
  2. A lost Chinook is replaced at once and before anything else (one at a time, like the Dozer hunter v2.1).
  3. A wave that waits WAVE_WAIT_S with at least WAVE_MIN aboard-ready goes without the rest (losses at home must not stall the raid).
  4. The waiting wave fights the bot's units that come within HOME_DEF of the Chinook's spot.
  5. (his answers, 9 Nov) the dropped survivors hit the buildings near the circle once no oil is left in reach; the camp is Fire Bases
     only; waves keep flying while the last one still fights ("we are attacking continuously and piling up all these missile
     defenders into the enemy base").

    python -m bot.scripted_oilkiller --spawn 1 --seed 3001 [--level 3]      # one lockstep game v the main bot
    python -m bot.scripted_oilkiller --human --level 3 --you-spawn 1         # you v the Oil Killer
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import bridge as B, obs_spec as S  # noqa: E402
from bot import scripted_opus as O  # noqa: E402
from bot import scripted_dozerhunter as DH  # noqa: E402
from bot.scripted_opus import DOZER, MD, RANGER, RAX, SC, clip01, dist, short, unit  # noqa: E402
from bot.scripted_superweapon import COST, FIREBASE, P_BOMBARD, PATRIOT, SK_EXTRA_FB, SK_FRONT, STRAT, SuperweaponBot  # noqa: E402

CHINOOK = O.CHINOOK
CHINOOK_COST = 1200
PATRIOT_COST = 1000
OUT = r"C:\WarRoomBot\scripted_oilkiller"
LEAGUE_NAME = "oilkiller"           # the name in leagues, folders and logs (every bot a distinct, recognisable name)

# brief.md, Scenario A (spawn 1 frame, used through self.M): x, y, facing
OK_SK = {"pp": (0.805, 0.180, 38.0), "rax": (0.840, 0.079, 83.0), "sc": (0.730, 0.232, -38.0), "rax2": (0.765, 0.079, 83.0)}
DROPS = [(0.135, 0.956), (0.030, 0.881)]          # his two arrows' ends ("either of these positions"), by the bot's oils
DEF_SPOTS = [(0.600, 0.377), (0.651, 0.409), (0.690, 0.412)]       # his drawn defences (7:07-7:46), spawn 1 frame
EOILS = [(0.04, 0.90), (0.05, 0.95), (0.09, 0.96)]                  # FRAME.md: the oils of spawn 0 = the bot's, in the spawn 1 frame

CIRCLE_R = 0.10          # his circle round the drop spot (200 world units: reaches all 3 oils from either spot)
CAMP_PUSH_N = 6        # (botfix-1011) fighters at home that start the camp's push
CAMP_RESERVE = 1500.0  # the defences' money kept back before the camp's army
DEAD_HP = 0.02          # (botfix-1011) a derrick below this is a destroyed husk: the oil is dead
LEASH = 0.03             # a unit this far past the circle walks back
MD_VIEW = 0.08           # a dropped MD turns to a vehicle this near it (its view: VisionRange 150 units, + a margin), then back to the oils
HOME_DEF = 0.12          # the waiting wave fights what comes this near the Chinook's spot
WAVE_WAIT_S, WAVE_MIN = 45.0, 5

# wave: MDs and Rangers per drop (his "five missile defenders, three ranges": the Chinook's 8 slots); wave_raxes: Barracks making the
# waves after the first; defences: in the camp, at most; patriot_every: every n-th defence a Patriot (0: none); dozers: in the camp
# (the player, 9 Nov answers: the defences: "fire bases only": no Patriots)
OK_LEVELS = {2: dict(name="middle", wave_md=5, wave_rg=3, wave_raxes=1, defences=5, patriot_every=0, dozers=2),
             3: dict(name="top", wave_md=5, wave_rg=3, wave_raxes=2, defences=999, patriot_every=0, dozers=3)}
OK_DEFAULT = 3


class OilKillerBot(SuperweaponBot):
    OPENING_Q = tuple((f"md{k}", MD) for k in range(1, 6)) + tuple((f"r{k}", RANGER) for k in range(1, 4))

    def __init__(self, spawn: int = 1, takeover_model: str | None = None, takeover_at: float | None = None, seed: int = 0,
                 level: int | None = None, slow: float | None = None):
        super().__init__(spawn, takeover_model, takeover_at, seed, slow=slow)       # slow: the slowness toolkit (OpusBot.slow_layer)
        self.ok_level = OK_DEFAULT if level is None else int(level)
        self.lv = dict(OK_LEVELS[self.ok_level])
        self.done["wf"] = 0.0             # no War Factory (the base's opening would build one after the Barracks)
        self.done["rally_md"] = 0.0       # the Barracks rally at the Chinook (rally() below), not at the drop bot's MD spot
        self.done["scan"] = 0.0           # no Spy Satellite over our own base
        self.trip = None                  # the wave under way: dict, or None
        self.n_waves = 0
        self.wave = []                    # unit ids of the next wave (waiting by the Chinook)
        self.wave_t = None                # since when the next wave has had WAVE_MIN
        self.dropped = set()              # unit ids holding the circle
        self.circle = None                # the circle's centre (the last drop spot)
        self.oils = {}                    # the bot's oil spot -> None (alive or unknown) / game time it was seen gone
        self.camping = False
        self.n_def = 0
        self.sc_up = {}
        self.ch_owed = False
        self.drops_log = []               # (t, spot, n MDs, n Rangers)
        self.rg_from = {}                 # Ranger id -> "rax2" (Barracks 2: our oils) / "rax1" (the waves), where it was first seen
        self.oil_kills = []               # (t, spot)

    # ---------------------------------------------------------------- the base's hooks
    def sk(self, key):
        if key in OK_SK:
            x, y, a = OK_SK[key]
            return self.M.p((x, y)), self.M.a(a)
        return super().sk(key)

    def armed(self) -> bool:
        return "rax2" in self.done             # power upkeep (and the power gate on buildings) once the opening is placed

    def late(self) -> bool:
        return self.camping

    def cannon(self, w):
        return

    def sells(self, w):
        """nothing is sold; Barracks 2 placed ends the opening"""
        if "rax2" in self.done and self.phase == "build":
            self.set_phase("tech")

    def scans(self, w):
        return

    def tech(self, w):
        """Barracks 2 right after Barracks 1 (Dozer 2); its 3 Rangers and the capture upgrade; the rally points; in the camp the Strategy
        Center after 2 defences, then Bombardment"""
        t = w.t
        if self.corner_up is None:
            self.corner_up = (self.deep_spot(), 0.0)
        if "rax" in self.done and "rax2" not in self.done:
            q, a = self.sk("rax2")
            self.build(w, "rax2", RAX, q, a, role="b", gate=w.money >= COST[RAX], prio=1)
        raxes = self.mine(w, RAX, True)
        r2 = self.rax2_row(w)
        if r2 is not None:
            for k in ("c1", "c2", "c3", "upg2"):
                if k in self.done:
                    continue
                if k == "upg2":
                    if w.upgrade(O.CAPTURE_UPG) > 0:
                        self.done[k] = t
                        continue
                    order, cost, note = B.Order("queue_upgrade", [r2], tmpl=O.CAPTURE_UPG), COST["upg"], "Barracks 2: the capture upgrade (our oils)"
                else:
                    order, cost, note = B.Order("queue_unit", [r2], tmpl=RANGER), COST[RANGER], f"Barracks 2: a Ranger for our oils ({k})"
                if w.money - self.owed() >= cost:
                    self.want(3, order, note, key=("q", k), gap=0.5, then=lambda kk=k: self.done.__setitem__(kk, self.t))
                break
        load = self.M.p(O.LOAD_AT)
        for r in raxes:
            if ("rally", w.ids[r]) not in self.done:
                self.want(4, B.Order("rally_point", [r], target_kind="point", x=load[0], y=load[1]), None, key=("rally", w.ids[r]), gap=2.0,
                          then=lambda k=w.ids[r]: self.done.setdefault(("rally", k), self.t))
        strat = self.mine(w, STRAT, True)
        if self.camping and self.n_def >= 2 and "strat" not in self.done:
            q, a = self.sk("strat")
            if ("strat", round(q[0], 3), round(q[1], 3)) in self.spots_failed and self.nearest_legal(w, STRAT, q, a, 0.04) is None:
                q, _ = self.sk("strat_alt")
            self.build(w, "strat", STRAT, q, a, gate=w.money - self.owed() >= COST[STRAT], prio=2)
        if strat and self.scal(w, "plan_bombard") < 0.5 and w.power(P_BOMBARD) >= 0.999:
            self.want(1, B.Order("power", [strat[0]], power=P_BOMBARD), "Strategy Center: battle plan Bombardment", key="bombard", gap=12.0,
                      then=lambda: self.mark("bombard", w))

    def rax2_row(self, w):
        sid = self.done.get("sid_rax2")
        r = w.row.get(sid) if sid is not None else None
        if r is None and "rax2" in self.done:
            q = self.done.get("at_rax2")
            got = [x for x in self.mine(w, RAX) if q is not None and w.d(x, q) < 0.04]
            r = got[0] if got else None
            if r is not None:
                self.done["sid_rax2"] = w.ids[r]
        return r if r is not None and w.built[r] else None

    def power(self, w):
        owed = self.owed()
        w.money -= owed
        try:
            super().power(w)
        finally:
            w.money += owed

    def owed(self):
        return CHINOOK_COST if self.ch_owed else 0.0

    # ---------------------------------------------------------------- what we know
    def in_view(self, w, q) -> bool:
        fog = w.obs.planes[S.PLANE_NAMES.index("fog")]
        g = fog.shape[0]
        return int(fog[min(g - 1, max(0, int(q[1] * g))), min(g - 1, max(0, int(q[0] * g)))]) == 255

    def oil_rows(self, w):
        """the bot's live oils: (spot, derrick row or None when not in the observation). A spot is dead once it is in view with no
        derrick there (a derrick out of view can drop out of the observation without being destroyed: the super weapon bot's watch)"""
        if not self.oils:
            self.oils = {self.M.p(q): None for q in EOILS}
        out = []
        for q, dead in self.oils.items():
            if dead is not None:
                continue
            row = next((d for d in w.derricks if w.d(d, q) < 0.03 and w.hp[d] >= DEAD_HP), None)    # a destroyed derrick stays in the observation as a husk (hp 0, not attackable)
            if row is None and self.in_view(w, q):
                self.oils[q] = w.t
                self.oil_kills.append((round(w.t, 1), q))
                left = sum(1 for v in self.oils.values() if v is None)
                self.mark(f"oil_dead{len(self.oil_kills)}", w, f"the bot's oil @({q[0]:.2f},{q[1]:.2f}) is gone ({left} left)")
                continue
            if row is not None and w.rel[row] == 0:
                continue                                  # ours (captured): not a target
            out.append((q, row))
        return out

    def aa_at(self, w, q):
        n = 0.0
        for r in w.enemy:
            if w.struct[r] and "Patriot" not in O.NAMES[w.tm[r]]:
                continue
            if int(w.obs.entities[r, O.E("antimask")]) & 0x01 and w.d(r, q) < w.wu(300.0):
                n += 3.0 if w.struct[r] else 1.0
        return n

    def chinook_owed(self, w, chs):
        scs = self.mine(w, SC, True)
        for r in scs:
            self.sc_up.setdefault(w.ids[r], w.t)
        if chs or not scs or any(k == 1 and i == CHINOOK for sc in scs for k, i in w.queue_at(sc)):
            return False
        return all(w.t - self.sc_up[w.ids[r]] >= DH.CH_FREE_S for r in scs)

    # ---------------------------------------------------------------- the raid
    def mission(self, w):
        if self.home is None:
            return
        live = self.oil_rows(w)
        if not live and not self.camping and self.drops_log:
            self.camping = True
            self.set_phase("camp")
            self.mark("camp", w, "the bot has no oil left: no more drops; camp (defences, the Strategy Center, Bombardment)")
        chs = np.flatnonzero((w.rel == 0) & (w.tm == CHINOOK)).tolist()
        self.ch_owed = self.chinook_owed(w, chs) and not self.camping       # no drops in the camp: no Chinook
        if self.ch_owed and w.money >= CHINOOK_COST:
            self.want(1, B.Order("queue_unit", [self.mine(w, SC, True)[0]], tmpl=CHINOOK), "queue a Chinook (Supply Center): the last one died",
                      key="chinook", gap=5.0, then=lambda: self.mark("chinook_q", w))
        ch = chs[0] if chs else None
        if self.trip is not None and (ch is None or w.ids[ch] != self.trip["ch"]):
            self.note(f"WAVE {self.trip['i']}: the Chinook is lost ({self.trip['step']})")
            self.trip = None
        if self.trip is not None:
            tr = self.trip
            self.step(w, ch, tr)
            self.claimed.add(tr["ch"])
            self.claimed.update(tr["team"])
        self.hold(w, live)                       # after the step: a team dropped this decision is held (claimed) at once
        if not self.camping:
            self.gather(w, ch)
        if self.due("raid_status", 15.0):
            self.last["raid_status"] = w.t
            self.note(f"raid: wave out: {self.trip['i'] if self.trip else 'none'} ({self.trip['step'] if self.trip else '-'}); next wave "
                      f"{sum(1 for k in self.wave if k in w.row)} ready; holding the circle {len([k for k in self.dropped if k in w.row])}; "
                      f"its oils left {len(live)}; Chinooks {len(chs)}{' (one owed)' if self.ch_owed else ''}")

    def oil_rangers(self, w):
        """(the player's game of 13:06: "it forgot to capture [our] oils ... The 3 ranges [of the second Barracks] go to capture the oils,
        while the other from the first barracks go to drop"; the log said "oils 0" to the end: the waves took every Ranger as it came out,
        before the base's Ranger logic could send one to a derrick) Barracks 2's Rangers, told by where each was first seen, are kept
        for our oils while one of ours is not taken; and every Ranger on a derrick or capturing"""
        r2 = self.rax2_row(w)
        for r in w.rangers_all:
            uid = w.ids[r]
            if uid not in self.rg_from and not w.inside[r]:
                rx = self.mine(w, RAX)
                near = min(rx, key=lambda x: w.d(x, w.p(r))) if rx else None
                self.rg_from[uid] = "rax2" if near is not None and r2 is not None and near == r2 and w.d(near, w.p(r)) < 0.08 else "rax1"
        ours_left = any(w.rel[d] != 0 and not w.enemy_half(d) for d in w.derricks)
        keep = set(self.der_of.values()) | set(self.cap_sent)
        if ours_left:
            keep |= {k for k, v in self.rg_from.items() if v == "rax2"}
        return keep

    def gather(self, w, ch):
        """the next wave: MDs and Rangers at home (not the Rangers on our oils), waiting by the Chinook; it boards when complete, or after
        WAVE_WAIT_S with WAVE_MIN (addition 3)"""
        lv = self.lv
        busy_rg = self.oil_rangers(w)
        out = set(self.dropped) | (set(self.trip["team"]) if self.trip else set())
        ok = lambda r: not w.enemy_half(r) and w.ids[r] not in out and w.ids[r] not in self.claimed
        self.wave = [k for k in self.wave if k in w.row and ok(w.row[k]) and not w.inside[w.row[k]]]
        for tm, n in ((MD, lv["wave_md"]), (RANGER, lv["wave_rg"])):
            have = sum(1 for k in self.wave if w.tm[w.row[k]] == tm)
            cand = [r for r in (w.mds if tm == MD else w.rangers) if ok(r) and w.ids[r] not in self.wave and (tm == MD or w.ids[r] not in busy_rg)]
            for r in sorted(cand, key=lambda r: w.d(r, self.M.p(O.LOAD_AT)))[:max(0, n - have)]:
                self.wave.append(w.ids[r])
        n_all = len(self.wave)
        self.wave_t = (self.wave_t if self.wave_t is not None else w.t) if n_all >= WAVE_MIN else None
        load = self.M.p(O.LOAD_AT)
        threat = [e for e in self.threats(w) if w.d(e, load) < HOME_DEF]
        ready = n_all >= lv["wave_md"] + lv["wave_rg"] or (self.wave_t is not None and w.t - self.wave_t >= self.jit("wave_wait_s", WAVE_WAIT_S))
        home = ch is not None and self.trip is None and not w.enemy_half(ch) and w.hp[ch] >= 0.5
        if ready and home and not threat and self.oil_rows(w):
            self.launch(w, ch)
            return
        for k in self.wave:
            r = w.row[k]
            if threat:
                tgt = min(threat, key=lambda e: w.d(r, w.p(e)))
                if w.tm[r] == MD and (w.veh[tgt] or w.air[tgt]):
                    self.lock(2, w, r, tgt, ("wdef", w.ids[tgt]), 1.0)
                elif w.ok("attack_object", r, tgt):
                    self.unit_job(2, k, ("wdef", w.ids[tgt]), B.Order("attack_object", [r], target_kind="entity", target_row=tgt), w.idle[r], gap=2.0)
            elif w.d(r, load) > 0.04:
                self.unit_job(6, k, ("wave", (round(load[0], 2), round(load[1], 2))), B.Order("move", [r], target_kind="point", x=load[0], y=load[1]),
                              w.idle[r], gap=6.0)
            self.claimed.add(k)
        if ch is not None and self.trip is None and w.d(ch, load) > 0.05:
            self.unit_job(7, w.ids[ch], ("park", (round(load[0], 2), round(load[1], 2))), B.Order("move", [ch], target_kind="point", x=load[0], y=load[1]),
                          w.idle[ch], gap=6.0)
        if ch is not None and self.trip is None:
            self.claimed.add(w.ids[ch])

    def pick_drop(self, w):
        """(addition 1) of his two spots: more of the bot's live oils within the circle, then less anti-air, then his first"""
        live = [q for q, _ in self.oil_rows(w)]
        best = None
        for i, q0 in enumerate(DROPS):
            q = self.M.p(q0)
            n = sum(1 for o in live if dist(o, q) < CIRCLE_R)
            key = (-n, self.aa_at(w, q), self.rng.random())      # botfix-1011: a tie is a coin flip (the variant)
            if best is None or key < best[0]:
                best = (key, q, n)
        return best[1], best[2]

    def launch(self, w, ch):
        self.n_waves += 1
        drop, n = self.pick_drop(w)
        team = list(self.wave)
        self.wave, self.wave_t = [], None
        self.trip = {"i": self.n_waves, "ch": w.ids[ch], "team": team, "step": "load", "since": w.t, "t0": w.t, "drop": drop}
        n_md = sum(1 for k in team if w.tm[w.row[k]] == MD)
        self.note(f"WAVE {self.n_waves}: {n_md} MDs and {len(team) - n_md} Rangers board the Chinook for the drop @({drop[0]:.3f},{drop[1]:.3f}) "
                  f"({n} of its oils in reach)")
        self.event("wave1")
        self.claimed.add(w.ids[ch])
        self.claimed.update(team)
        self.step(w, ch, self.trip)

    def step(self, w, ch, tr):
        team = [k for k in tr["team"] if k in w.row]
        tr["team"] = team
        if tr["step"] == "load":
            outside = [w.row[k] for k in team if not w.inside[w.row[k]]]
            if not team:
                self.note(f"WAVE {tr['i']}: the team is dead before boarding")
                self.trip = None
                return
            if not outside or w.t - tr["since"] > 40.0:
                tr["team"] = [k for k in team if w.inside[w.row[k]]]
                if not tr["team"]:
                    self.trip = None
                    return
                tr["step"], tr["since"] = "fly", w.t
                self.note(f"WAVE {tr['i']}: loaded ({len(tr['team'])} aboard): to the drop")
                return
            self.want(1, B.Order("enter", outside, target_kind="entity", target_row=ch), None, key=("wave_enter", tr["i"]), gap=3.0,
                      jobs={w.ids[r]: ("board", w.ids[ch]) for r in outside})
        elif tr["step"] == "fly":
            d = tr["drop"]
            if w.d(ch, d) <= 0.018 or (w.idle[ch] and w.d(ch, d) <= 0.04):
                tr["step"], tr["since"] = "drop", w.t
                return
            self.unit_job(0, w.ids[ch], ("wfly", tr["i"]), B.Order("move", [ch], target_kind="point", x=d[0], y=d[1]), w.idle[ch], gap=2.0)
            if w.hp[ch] < 0.4:
                self.note(f"WAVE {tr['i']}: the Chinook is hit ({w.hp[ch]:.0%}): it drops where it is")
                tr["step"], tr["since"] = "drop", w.t
        elif tr["step"] == "drop":
            if all(not w.inside[w.row[k]] for k in team):
                n_md = sum(1 for k in team if w.tm[w.row[k]] == MD)
                self.drops_log.append((round(w.t, 1), tuple(round(v, 3) for v in w.p(ch)), n_md, len(team) - n_md))
                self.circle = tr["drop"] if w.d(ch, tr["drop"]) < 0.05 else w.p(ch)
                self.dropped |= set(team)
                self.mark(f"drop{len(self.drops_log)}", w, f"WAVE {tr['i']}: dropped ({n_md} MDs, {len(team) - n_md} Rangers): they hold the circle; "
                          f"the Chinook goes home at once")
                tr["step"], tr["since"], tr["team"] = "home", w.t, []
                return
            self.want(0, B.Order("evacuate", [ch]), f"WAVE {tr['i']}: drop @({w.x[ch]:.3f},{w.y[ch]:.3f})" if w.t - tr["since"] < 0.2 else None,
                      key=("wave_evac", tr["i"]), gap=1.5)
            if w.t - tr["since"] > 20.0:
                self.note(f"WAVE {tr['i']}: the drop did not happen in 20 s: home")
                tr["step"], tr["since"] = "home", w.t
        elif tr["step"] == "home":
            q = self.M.p(O.LOAD_AT)
            if w.d(ch, q) <= 0.05:
                if any(w.inside[w.row[k]] for k in team) and w.t - tr["since"] < 60.0:
                    self.want(0, B.Order("evacuate", [ch]), None, key=("wave_evac_home", tr["i"]), gap=2.0)
                    return
                self.note(f"WAVE {tr['i']} over: the Chinook is home after {w.t - tr['t0']:.0f} s")
                self.trip = None
                return
            self.unit_job(0, w.ids[ch], ("whome", tr["i"]), B.Order("move", [ch], target_kind="point", x=q[0], y=q[1]), w.idle[ch], gap=2.0)

    def hold(self, w, live):
        """his circle: the dropped units force-fire what comes into VIEW inside it at once (MDs: the laser lock on vehicles) and drop it the
        moment it leaves view (never chased, even inside the circle), else every MD force-fires the oils (the bot's and the civilian ones in
        reach) one after the other; no oil left: PUSH OUT (botfix-1011, the player, 11 Nov: "once the oils are dead it must push out and kill
        the enemy base")"""
        self.dropped = {k for k in self.dropped if k in w.row and not w.inside[w.row[k]]}
        if not self.dropped or self.circle is None:
            return
        c = self.circle
        # seen NOW (w.enemy has no remembered ghosts), inside the circle: the only targets
        foes = [e for e in w.enemy if not w.struct[e] and (w.veh[e] or w.inf[e] or w.air[e]) and "Drone" not in O.NAMES[w.tm[e]]
                and w.d(e, c) < CIRCLE_R]
        inf = [e for e in foes if w.inf[e]]
        reach = CIRCLE_R + LEASH
        oils = [(q, r) for q, r in live if dist(q, c) < reach and r is not None]
        # the civilian (neutral) derricks and any not of ours in reach that the bot's three spots do not cover
        spots = [q for q, _ in live]
        for d in w.derricks:
            if w.rel[d] != 0 and w.hp[d] >= DEAD_HP and w.d(d, c) < reach and not any(w.d(d, q) < 0.03 for q in spots) and all(d != r for _, r in oils):
                oils.append((w.p(d), d))
        unseen = [q for q, r in live if dist(q, c) < reach and r is None]       # a live spot with no derrick in the observation: go and look
        c_oil = lambda o: dist(o[0], c)
        tgt_oil = min(oils, key=c_oil)[1] if oils else None
        pushing = tgt_oil is None and not unseen
        rgs = sorted(k for k in self.dropped if w.tm[w.row[k]] == RANGER)
        es = self.es
        u = unit((es[0] - c[0], es[1] - c[1]))
        team = [w.row[k] for k in self.dropped]
        tc = (float(np.mean([w.x[r] for r in team])), float(np.mean([w.y[r] for r in team])))
        bt = None
        if pushing:
            cand = [s_ for s_ in w.estruct if w.tm[s_] != O.DERRICK and self.stale.get(w.ids[s_], -1.0) < w.t]
            bt = w.near(cand, tc)
            if self.due("push_note", 20.0):
                self.last["push_note"] = w.t
                self.mark("pushout", w, "the circle: no oil left in reach: the team PUSHES OUT at the bot's " +
                          (f"{short(w.tm[bt])} @({w.x[bt]:.2f},{w.y[bt]:.2f})" if bt is not None else "base"))
        for k in self.dropped:
            r = w.row[k]
            me = w.p(r)
            if not pushing and dist(me, c) > reach:
                self.unit_job(1, k, ("leash", tuple(round(v, 2) for v in c)), B.Order("move", [r], target_kind="point", x=c[0], y=c[1]), w.idle[r], gap=3.0,
                              note=None)
                continue
            if w.tm[r] == MD:
                # vehicles in view in the circle: the lock now; out of view: dropped at once; else the oils; never infantry
                seen = [e for e in foes if (w.veh[e] or w.air[e]) and w.d(e, me) < MD_VIEW + 0.04]
                v = min(seen, key=lambda e: w.d(e, me)) if seen else None
                if v is not None and self.lock(0, w, r, v, ("ring", w.ids[v]), 1.0, "the circle: laser lock on its " + short(w.tm[v]), chase=False):
                    continue
                if tgt_oil is not None:
                    typ = "force_attack_object" if w.ok("force_attack_object", r, tgt_oil) else ("attack_object" if w.ok("attack_object", r, tgt_oil) else None)
                    if typ is not None:
                        self.unit_job(2, k, ("oil", w.ids[tgt_oil], typ), B.Order(typ, [r], target_kind="entity", target_row=tgt_oil),
                                      w.idle[r], gap=3.0, note=f"the MDs force-fire its oil @({w.x[tgt_oil]:.2f},{w.y[tgt_oil]:.2f})")
                        continue
                    q = w.p(tgt_oil)           # not legal from here (out of reach / not seen yet): walk up to it, no fight on the way
                    self.unit_job(2, k, ("oilgo", tuple(round(v, 2) for v in q)), B.Order("move", [r], target_kind="point", x=q[0], y=q[1]),
                                  w.idle[r], gap=3.0)
                    continue
                if unseen:
                    q = min(unseen, key=lambda q: dist(q, me))
                    self.unit_job(2, k, ("look", tuple(round(v, 2) for v in q)), B.Order("move", [r], target_kind="point", x=q[0], y=q[1]),
                                  w.idle[r], gap=3.0, note=f"the circle: its oil @({q[0]:.2f},{q[1]:.2f}) is not in view: the MDs walk to look")
                    continue
            else:
                f = min(inf or foes, key=lambda e: w.d(e, me)) if foes else None
                if f is not None:
                    typ = "force_attack_object" if w.ok("force_attack_object", r, f) else "attack_object"
                    if w.ok(typ, r, f):
                        self.unit_job(1, k, ("ringr", w.ids[f], typ), B.Order(typ, [r], target_kind="entity", target_row=f), w.idle[r], gap=2.0)
                        continue
                if not pushing:
                    j = rgs.index(k)
                    g = clip01((c[0] + 0.03 * u[0] + 0.02 * (j - 1) * -u[1], c[1] + 0.03 * u[1] + 0.02 * (j - 1) * u[0]))
                    if w.d(r, g) > 0.015:
                        self.unit_job(3, k, ("guard", tuple(round(v, 3) for v in g)), B.Order("move", [r], target_kind="point", x=g[0], y=g[1]),
                                      w.idle[r], gap=4.0)
                    self.claimed.add(k)
                    continue
            if pushing:
                # the oils are dead: the building nearest the team (force-fire it in view, else attack-move there); none known: the base
                if bt is not None and not w.ghost[bt] and w.d(r, w.p(bt)) < 0.14:
                    typ = "force_attack_object" if w.ok("force_attack_object", r, bt) else "attack_object"
                    if w.ok(typ, r, bt):
                        self.unit_job(2, k, ("pbld", w.ids[bt], typ), B.Order(typ, [r], target_kind="entity", target_row=bt), w.idle[r], gap=3.0,
                                      note=f"PUSH: {short(w.tm[r])} force-fires its {short(w.tm[bt])}")
                        continue
                q = w.p(bt) if bt is not None else es
                if bt is not None and w.ghost[bt] and w.idle[r] and w.d(r, q) < 0.05:
                    self.stale[w.ids[bt]] = w.t + 60.0
                self.unit_job(3, k, ("pgo", round(q[0], 2), round(q[1], 2)), B.Order("attack_move", [r], target_kind="point", x=q[0], y=q[1]),
                              w.idle[r], gap=4.0)
            self.claimed.add(k)

    # ---------------------------------------------------------------- spending
    def camp(self, w):
        """the waves while it has oil (Barracks 2: 4 MDs, Barracks 1: 3 Rangers and 1 MD, his split); then every dollar into defences"""
        money = w.money - self.owed()
        lv = self.lv
        if not self.camping:
            r1 = self.mine(w, RAX, True)
            r2 = self.rax2_row(w)
            r1 = [r for r in r1 if r2 is None or r != r2]
            if "r3" not in self.done:
                return                                     # the opening's queue at Barracks 1 first
            out = set(self.dropped) | (set(self.trip["team"]) if self.trip else set())
            home = lambda tm: sum(1 for r in np.flatnonzero((w.rel == 0) & (w.tm == tm)) if w.ids[r] not in out and not w.enemy_half(r))
            queued = lambda tm: sum(1 for x in r1 + ([r2] if r2 is not None else []) for k, i in w.queue_at(x) if k == 1 and i == tm)
            busy_rg = len(self.oil_rangers(w) & {w.ids[r] for r in w.rangers_all})
            need_md = lv["wave_md"] - home(MD) - queued(MD)
            need_rg = lv["wave_rg"] - (home(RANGER) - busy_rg) - queued(RANGER)
            plan = []
            use2 = r2 is not None and lv["wave_raxes"] >= 2 and "upg2" in self.done
            if need_md > 0:
                plan.append((r2 if use2 else (r1[0] if r1 else None), MD))
                if need_md > 4 and r1:
                    plan.append((r1[0], MD))
            if need_rg > 0 and r1:
                plan.append((r1[0], RANGER))
            for rx, tm in plan:
                if rx is None or len(w.queue_at(rx)) >= 6 or money < COST[tm]:
                    continue
                self.want(4, B.Order("queue_unit", [rx], tmpl=tm), f"queue {short(tm)} for the next wave", key=("wq", w.ids[rx], tm), gap=1.0)
                money -= COST[tm]
            return
        # the camp: defences (his "spam defenses"), a Patriot every patriot_every-th, a 3rd Dozer at the top level
        ccs = [r for r in w.cc if w.built[r]]
        if ccs and len(w.dozers_all) < lv["dozers"] and not any(k == 1 and i == DOZER for k, i in w.queue_at(ccs[0])) and money >= COST[DOZER] + 1000:
            self.want(5, B.Order("queue_unit", [ccs[0]], tmpl=DOZER), f"queue Dozer {len(w.dozers_all) + 1} (more defences at once)", key="dz_more", gap=5.0)
            money -= COST[DOZER]
        self.n_def = sum(1 for k in self.done if isinstance(k, str) and k.startswith("def") and k[3:].isdigit())     # placed
        self.camp_army(w, money)
        if self.n_def >= lv["defences"]:
            return
        if self.n_def >= 2 and "strat" not in self.done and self.free_dozer(w) is not None:
            return                                         # his "when we have ... two defenses ... our strategy center": its $2500 first (tech())
        k = self.n_def + 1
        pat = lv["patriot_every"] and k % lv["patriot_every"] == 0
        tmpl, cost = (PATRIOT, PATRIOT_COST) if pat else (FIREBASE, COST[FIREBASE])
        key = f"def{k}"
        q, a = self.def_spot(w, k, tmpl)
        if q is None:
            return
        self.build(w, key, tmpl, q, a, gate=money >= cost, prio=3)

    def push_now(self, w) -> bool:
        """camp (the bot has no oil left, the game goes on): every free fighter at home goes at the bot's base once there are CAMP_PUSH_N of them
        (botfix-1011: once the oils are dead it must push out and kill the base; never stand there with the money piling up)"""
        return self.ahead_now or (self.camping and len(self.ahead_fighters(w, 0)) >= CAMP_PUSH_N)

    def camp_army(self, w, money):
        """camp, money to spare: keep Rangers and MDs coming from every Barracks (they gather at home and push out in groups)"""
        raxes = self.mine(w, RAX, True)
        for i, rx in enumerate(raxes):
            tm = MD if i % 2 == 0 else RANGER
            if len(w.queue_at(rx)) < 4 and money >= COST[tm] + CAMP_RESERVE:
                self.want(5, B.Order("queue_unit", [rx], tmpl=tm), f"camp: queue {short(tm)} (the push needs an army)", key=("cq", w.ids[rx]), gap=1.0)
                money -= COST[tm]

    def def_spot(self, w, k, tmpl):
        """his 3 drawn spots, then the super weapon bot's Fire Base spots, then the nearest legal spot ever wider round the front"""
        spots = [self.M.p(q) for q in DEF_SPOTS] + [self.sk("fb1")[0], self.sk("fb2")[0]] + [self.K.p(q) for q, _ in SK_EXTRA_FB]
        front = self.K.p(SK_FRONT)
        if k <= len(spots):
            q = spots[k - 1]
        else:
            ang = 2.399963 * k                                     # a sunflower spiral round the front
            rr = 0.03 + 0.012 * math.sqrt(k)
            q = clip01((front[0] + rr * math.cos(ang), front[1] + rr * math.sin(ang)), 0.05)
        a = math.degrees(math.atan2(self.es[1] - q[1], self.es[0] - q[0]))
        return q, a

    def army(self, w):
        """home units outside the wave and the circle (none, mostly): at the bot's units in our base"""
        threat = self.threats(w)
        out = set(self.dropped) | set(self.wave) | (set(self.trip["team"]) if self.trip else set())
        for r in np.flatnonzero((w.rel == 0) & ~w.inside & ~w.struct):
            uid = w.ids[r]
            if uid in self.claimed or uid in out or int(w.tm[r]) not in (MD, RANGER) or not threat:
                continue
            tgt = min(threat, key=lambda e: w.d(r, w.p(e)))
            if w.ok("attack_object", r, tgt):
                self.unit_job(2, uid, ("def", w.ids[tgt]), B.Order("attack_object", [r], target_kind="entity", target_row=tgt), w.idle[r], gap=2.0)


# ---------------------------------------------------------------- games
def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m bot.scripted_oilkiller")
    ap.add_argument("--spawn", type=int, default=1)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--level", type=int, default=OK_DEFAULT, choices=sorted(OK_LEVELS), help="3 = the top (default), 2 = the middle")
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--human", action="store_true", help="you play slot 0 (live, -wrbot); the Oil Killer is the other seat")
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
        bot = OilKillerBot(spawn=1 - a.you_spawn, takeover_model=None, seed=a.seed + 1, level=a.level)
        bot.note(f"the Oil Killer, level {bot.ok_level} ({bot.lv['name']}), v the human: {bot.lv}")
        return DH.human_game(a, bot=bot, tag=f"{LEAGUE_NAME}_human_L{a.level}_you{a.you_spawn}", title="You vs the Oil Killer",
                             res_extra=lambda b: {"level": b.ok_level, "drops": b.drops_log, "oil_kills": b.oil_kills, "camp": b.camping})
    bot = OilKillerBot(spawn=a.spawn, takeover_model=None, seed=a.seed + 1, level=a.level)
    bot.note(f"the Oil Killer, level {bot.ok_level} ({bot.lv['name']}): {bot.lv}")
    tag = f"{LEAGUE_NAME}_s{a.spawn}_{a.seed}" + (f"_L{a.level}" if a.level != OK_DEFAULT else "")
    return DH.lockstep_game(a, bot, tag, res_extra=lambda b: {"level": b.ok_level, "level_cfg": b.lv, "drops": b.drops_log,
                                                              "oil_kills": b.oil_kills, "camp": b.camping, "defences": b.n_def})


if __name__ == "__main__":
    sys.exit(main())
