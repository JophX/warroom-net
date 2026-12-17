"""The Fortress (10 Nov 2026, fortress-1011; league name fortress): the super weapon camper with a fortress first, never Bombardment, and one
counter-attack once a push has died on its defences. USA v USA. Base: bot/scripted_superweapon.py (its frame, opening, power upkeep, Dozer
safety, cannon, Humvee+MD army); only the order of the tech, the defences and the army's job change.

The player's words (10 Nov 2026): "right now, just attacking earlier seems to be working against almost all enemies ... I need an enemy that
punishes this kind of rushes ... and I need that to be present in the data by a lot ... I need to make it understand that sometimes you need
to sit back in your base and build some money as well ... attacking all the time through enemy defenses and trying to brute force sometimes
is not gonna work ... Make a variant, for example, of a super weapon that it takes more time, like, even before the super weapon, it puts
up, like, what's a good amount of defenses, like 5 defenses, 4 fire bases, and like 1 patriot, and then it makes a super weapon, and then it
keeps making defenses still ... this super weapon, it does not make bombardment. It does not set bombardment, because ... bombardment is
going to block it from using tomahawks."

What it does:
  1. The opening, the Strategy Center and the Power as the super weapon bot's (no battle plan at all: Bombardment is never ordered, any order
     for it is dropped; a test checks that).
  2. Once the Strategy Center is placed: pre_fb Fire Bases and pre_pat Patriot Batteries (the Patriot after the 2nd Fire Base) guarding the
     approach (his two Fire Base spots, then a Fire Base beside our oils, then his extra spots) BEFORE the Particle Cannon is placed. The cannon
     waits for them to stand (at most FORT_WAIT_S after the Strategy Center stands, so a starved economy never stops it for good).
  3. After the cannon: another defence (Fire Base, Fire Base, Patriot, ...) every dgap s while $1200 is spare, up to dmax of them.
  4. A modest army (Humvees with 3 MDs each, hum of them) answers everything at the base.
  5. counter=True: when a push (>= PUSH_MIN $ of the bot's fighting units at our base) is gone for 12 s and our army is clearly bigger than
     what is in view, the army attacks once (the super weapon bot's attack phase) for COUNTER_S s or until it has lost 60%, then goes home and
     the fortress goes back to building; at most MAX_COUNTERS per game, COUNTER_GAP s apart.
Levels (FT_LEVELS, single-knob steps from the weak/slow L1): pre_fb / pre_pat / dgap / dmax / hum / sdz / counter (+ FT_SLOW: delay s).

    python -m bot.scripted_fortress --spawn 1 --seed 4242 --level 6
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
from bot import bridge as B  # noqa: E402
from bot import scripted_opus as O  # noqa: E402
from bot import scripted_superweapon as SW  # noqa: E402
from bot.scripted_opus import MD, PP, RANGER, SC, WF, clip01, dist, short  # noqa: E402
from bot.scripted_opus import RAX  # noqa: E402
from bot.scripted_superweapon import (COST, COSTS, ENERGY, FIREBASE, P_BOMBARD, PATRIOT, SK, SK_EXTRA_FB, SK_FRONT, STRAT,  # noqa: E402
                                      TOMAHAWK, SuperweaponBot)

OUT = r"C:\WarRoomBot\scripted_fortress"
COST[PATRIOT] = 1000
FT_LEVELS = {1: dict(pre_fb=1, pre_pat=0, dgap=240.0, dmax=2, hum=2, sdz=4, counter=False, garr=0, rep=0, tom=0, rax2=False, wf2=False),
             2: dict(pre_fb=2, pre_pat=0, dgap=240.0, dmax=2, hum=2, sdz=4, counter=False, garr=0, rep=0, tom=0, rax2=False, wf2=False),
             3: dict(pre_fb=2, pre_pat=1, dgap=240.0, dmax=2, hum=2, sdz=4, counter=False, garr=0, rep=0, tom=0, rax2=False, wf2=False),
             4: dict(pre_fb=3, pre_pat=1, dgap=240.0, dmax=2, hum=4, sdz=4, counter=False, garr=0, rep=0, tom=0, rax2=False, wf2=False),
             5: dict(pre_fb=4, pre_pat=1, dgap=180.0, dmax=4, hum=4, sdz=2, counter=False, garr=0, rep=0, tom=0, rax2=False, wf2=False),
             6: dict(pre_fb=4, pre_pat=1, dgap=180.0, dmax=4, hum=4, sdz=2, counter=True, garr=0, rep=0, tom=0, rax2=False, wf2=False),
             7: dict(pre_fb=4, pre_pat=1, dgap=60.0, dmax=10, hum=8, sdz=1, counter=True, garr=0, rep=0, tom=0, rax2=False, wf2=False),
             8: dict(pre_fb=5, pre_pat=1, dgap=45.0, dmax=10, hum=10, sdz=1, counter=True, garr=2, rep=1, tom=0, rax2=False, wf2=False),
             9: dict(pre_fb=6, pre_pat=2, dgap=45.0, dmax=12, hum=16, sdz=1, counter=True, garr=3, rep=2, tom=4, rax2=True, wf2=False),
             10: dict(pre_fb=6, pre_pat=2, dgap=40.0, dmax=12, hum=20, sdz=1, counter=True, garr=4, rep=2, tom=8, rax2=True, wf2=True)}
FT_SLOW = {1: 4.0, 2: 3.0, 3: 2.0, 4: 1.0, 5: 0.0, 6: 0.0, 7: 0.0, 8: 0.0, 9: 0.0, 10: 0.0}       # every command this many seconds slower (the generic slowness toolkit)
FT_DEFAULT = 7
FT_ORDER = ("pre_fb", "pre_pat", "hum", "dgap", "dmax", "sdz", "counter", "garr", "rep", "tom", "rax2", "wf2")      # single-knob steps change things in this order
FORT_WAIT_S = 360.0      # the cannon goes ahead this long after the Strategy Center stands, defences or not
PUSH_MIN = 1200.0        # $ of the bot's fighting units at our base that makes a push
CALM_S, EDGE, ARMY_MIN = 12.0, 1.3, 2400.0
COUNTER_S, COUNTER_GAP, MAX_COUNTERS, LOSS_STOP = 150.0, 180.0, 3, 0.4


class FortressBot(SuperweaponBot):
    def __init__(self, spawn: int = 1, takeover_model: str | None = None, takeover_at: float | None = None, seed: int = 0,
                 fl_level: int | None = None, slow: float | None = None, knobs: dict | None = None):
        fl = FT_DEFAULT if fl_level is None else int(fl_level)
        super().__init__(spawn, takeover_model, takeover_at, seed, sw_level=5, slow=FT_SLOW[fl] if slow is None else slow)
        self.fl_level = fl
        # the parent's own keys: no 2nd / extra Fire Bases of its own (this class places the defences), never Bombardment
        self.lv = {"fb": 1, "xfb": 0, "xfb_gap": 1e9, "bombard": False, "garr": 0, "rep": 0, "tom": 0, **FT_LEVELS[fl], **(knobs or {})}
        self.def_seq = None           # [(key, tmpl)]
        self.def_spots = {}           # key -> (q, angle)
        self.pre_t0 = None            # when the Strategy Center stood
        self.push_peak, self.threat_last = 0.0, -1e9
        self.counter_t0, self.counter_ours, self.counters, self.counter_end = None, 0.0, [], -1e9
        self.home_after = False

    # ---------------------------------------------------------------- never Bombardment
    def want(self, prio, order, note=None, key=None, gap=0.0, jobs=None, then=None):
        if order.type == "power" and order.power == P_BOMBARD:
            return False
        return super().want(prio, order, note, key, gap, jobs, then)

    # ---------------------------------------------------------------- the defences
    def n_pat_bad(self) -> bool:
        return len([s for s in self.spots_failed if str(s[0]).startswith("pat")]) >= 4       # the game keeps refusing Patriots: Fire Bases instead

    def sequence(self):
        if self.def_seq is None:
            fbs, pats = ["FB"] * self.lv["pre_fb"], ["PAT"] * self.lv["pre_pat"]
            at = min(2, len(fbs))
            pre = fbs[:at] + pats + fbs[at:]
            post, n = [], 0
            while len(post) < self.lv["dmax"]:
                post.append(("FB", "FB", "PAT")[n % 3])
                n += 1
            kinds = pre + post
            seq, kf, kp = [], 0, 0
            for k in kinds:
                if k == "FB":
                    seq.append(("fb1" if kf == 0 else "fb2" if kf == 1 else f"fbn{kf}", FIREBASE))
                    kf += 1
                else:
                    seq.append((f"pat{kp + 1}", PATRIOT))
                    kp += 1
            self.def_seq = seq
            self.n_pre = len(pre)
        return self.def_seq

    def spot(self, w, key):
        if key in self.def_spots:
            return self.def_spots[key]
        front = self.K.p(SK_FRONT)
        if key in ("fb1", "fb2"):
            q, a = self.sk(key)
        elif key.startswith("fbn"):
            k = int(key[3:])
            own = [w.p(d) for d in w.derricks if w.rel[d] == 0]
            if k == 2 and own:           # beside our oils, on the side facing the bot
                cx, cy = sum(p[0] for p in own) / len(own), sum(p[1] for p in own) / len(own)
                d = max(math.hypot(self.es[0] - cx, self.es[1] - cy), 1e-6)
                q = clip01((cx + 0.03 * (self.es[0] - cx) / d, cy + 0.03 * (self.es[1] - cy) / d))
                a = math.degrees(math.atan2(self.es[1] - q[1], self.es[0] - q[0]))
            elif 3 <= k <= 2 + len(SK_EXTRA_FB):
                (x, y), a0 = SK_EXTRA_FB[k - 3]
                q, a = self.K.p((x, y)), self.K.a(a0)
            else:
                j = k - 3 - len(SK_EXTRA_FB)
                q = self.ring(front, j, 0.06)
                a = math.degrees(math.atan2(self.es[1] - q[1], self.es[0] - q[0]))
        else:
            j = int(key[3:]) - 1
            q = self.ring(front, j, 0.035)
            a = math.degrees(math.atan2(self.es[1] - q[1], self.es[0] - q[0]))
        self.def_spots[key] = (q, a)
        return q, a

    def ring(self, c, j, r):
        ang = math.radians(60.0 * j + 20.0)
        return clip01((c[0] + (r + 0.01 * (j // 6)) * math.cos(ang), c[1] + (r + 0.01 * (j // 6)) * math.sin(ang)))

    def n_def(self, w):
        return len(self.mine(w, FIREBASE, True)) + len(self.mine(w, PATRIOT, True))

    def power_for(self, w, tmpl) -> bool:
        """a Patriot (-3) needs power; before the cannon is placed nothing else adds it, so a Power Plant here"""
        e = ENERGY.get(tmpl, 0)
        if e >= 0 or self.armed():
            return True
        made, used = self.projected_power(w)
        if used - e <= made:
            return True
        if not self.mine(w, PP, False) and w.money >= COST[PP] and self.due("pp_fort", 20.0):
            key = next(f"pp{k}" for k in range(2, 99) if f"pp{k}" not in self.done)
            q, a = self.sk("sc")
            if self.build(w, key, PP, q, a, gate=True, prio=2):
                self.last["pp_fort"] = self.t
        return False

    def mission(self, w):
        if "strat" not in self.done:
            return
        if self.pre_t0 is None and self.built_any(w, STRAT):
            self.pre_t0 = w.t
        seq = self.sequence()
        nxt = next(((i, k, tm) for i, (k, tm) in enumerate(seq) if k not in self.done), None)
        if nxt is None:
            return
        i, key, tm = nxt
        if tm == PATRIOT and self.n_pat_bad():
            tm = FIREBASE
        pre = i < self.n_pre
        gate = w.money >= COST[tm] if pre else (self.armed() and w.money >= COST[tm] + 1200 and self.due("def_gap", self.lv["dgap"]))
        if not gate or not self.power_for(w, tm):
            return
        q, a = self.spot(w, key)
        if self.build(w, key, tm, q, a, gate=True, prio=2 if pre else 5):
            if not pre:
                self.last["def_gap"] = self.t
            self.mark("def_" + key, w, f"defence {i + 1}/{len(seq)}: {SW.short(tm)} ({key})")

    def pre_ready(self, w) -> bool:
        if self.n_def(w) >= self.lv["pre_fb"] + self.lv["pre_pat"]:
            return True
        return self.pre_t0 is not None and w.t - self.pre_t0 > self.jit("fort_wait_s", FORT_WAIT_S)

    def build(self, w, key, tmpl, q, ang, role=None, gate=True, prio=2, walk=True, note=None):
        if key == "uplink" and not self.pre_ready(w):
            return False                      # the fortress first, then the Particle Cannon
        return super().build(w, key, tmpl, q, ang, role=role, gate=gate, prio=prio, walk=walk, note=note)

    # ---------------------------------------------------------------- L8+: garrisons, repair crews, Tomahawks behind the walls
    def garrison_fb(self, w):
        """garr MDs / Rangers inside every Fire Base (a garrisoned Fire Base is far stronger); more MDs are queued to fill them"""
        n = self.lv["garr"]
        fbs = [r for r in self.mine(w, FIREBASE, True)]
        if not n or not fbs or w.t < 120.0:
            return
        free = [r for r in list(w.mds) + list(w.rangers) if w.idle[r] and not w.inside[r] and not w.enemy_half(r) and w.ids[r] not in self.claimed]
        held = int(sum(w.contained[f] for f in fbs))
        for fb in sorted(fbs, key=lambda f: w.contained[f]):
            if int(w.contained[fb]) >= min(n if self.armed() else 1, 4) or not free:
                continue
            r = min(free, key=lambda k: w.d(k, w.p(fb)))
            if w.ok("enter", r, fb):
                free.remove(r)
                self.unit_job(3, w.ids[r], ("garrison", w.ids[fb]), B.Order("enter", [r], target_kind="entity", target_row=fb), True, gap=5.0,
                              note=f"a {short(w.tm[r])} goes into the Fire Base @({w.x[fb]:.2f},{w.y[fb]:.2f})")
        # before the cannon only 1 per Fire Base (L10 7203: 36 MDs wanted, $10000 of MDs, the cannon starved and never came in 18 min)
        want, have = (n if self.armed() else 1) * len(fbs), held + len(free)
        rax = self.mine(w, RAX, True)
        if rax and have < want and w.money >= COST[MD] + 600 and self.pre_ready(w) and self.due("fort_md", 3.0):
            rx = min(rax, key=lambda r: len(w.queue_at(r)))
            if len(w.queue_at(rx)) < 2:
                self.last["fort_md"] = self.t
                self.want(4, B.Order("queue_unit", [rx], tmpl=MD), f"queue an MD for the Fire Bases ({have}/{want})", key=("fort_md", self.t), gap=1.0)

    def tomahawks(self, w):
        n = self.lv["tom"]
        wfs = self.mine(w, WF, True)
        if not n or not wfs or not self.pre_ready(w) or "uplink" not in self.done:
            return
        have = len(self.mine(w, TOMAHAWK)) + sum(1 for wf in wfs for e in w.queue_at(wf) if e[0] == 1)
        wf = min(wfs, key=lambda r: len(w.queue_at(r)))
        if have < n and len(w.queue_at(wf)) < 1 and w.money >= COST.get(TOMAHAWK, 1200) + 800 and self.due("fort_tom", 3.0):
            self.last["fort_tom"] = self.t
            self.want(4, B.Order("queue_unit", [wf], tmpl=TOMAHAWK), f"queue a Tomahawk ({have + 1}/{n}) behind the walls", key=("fort_tom", self.t), gap=1.0)

    def dozer_safety(self, w):
        """rep standby Dozers repair a damaged Fire Base / Patriot even while the bot is at it (the others run as before)"""
        k = self.lv["rep"]
        if k and w.t > 150.0:
            hurt = [s for s in np.flatnonzero((w.rel == 0) & w.struct & w.built) if int(w.tm[s]) in (FIREBASE, PATRIOT) and w.hp[s] < 0.85]
            crew = sorted(w.dozers, key=lambda r: w.ids[r])[:k]
            for r in crew:
                uid = w.ids[r]
                if self.tied_site(w, uid) is not None or not hurt:
                    continue
                s = min(hurt, key=lambda q: w.d(q, w.p(r)) + 3.0 * w.hp[q])
                if w.d(s, w.p(r)) < 0.35 and w.ok("repair", r, s):
                    self.unit_job(1, uid, ("repair", w.ids[s]), B.Order("repair", [r], target_kind="entity", target_row=s), w.idle[r], gap=3.0,
                                  refresh=6.0, note=f"Dozer {self.role_name(uid)} repairs the {short(w.tm[s])} ({w.hp[s]:.0%}) under fire")
        super().dozer_safety(w)

    def unstick(self, w):
        """(7105: the War Factory's order was lost, its key stayed set, the money piled up to $17000 for 7 minutes) a placed building that
        no Dozer is building and that does not exist 45 s later: forget the placement, it is tried again"""
        for k in [k for k in self.done if isinstance(k, str) and k.startswith("builder_")]:
            key = k[len("builder_"):]
            t0, tm, q = self.done.get(key), self.done.get("tmpl_" + key), self.done.get("at_" + key)
            if "sid_" + key in self.done or t0 is None or tm is None or q is None or self.t - t0 < 45.0:
                continue
            if [r for r in self.mine(w, tm) if w.d(r, q) < 0.08]:
                continue
            for kk in (key, "builder_" + key, "tmpl_" + key, "at_" + key):
                self.done.pop(kk, None)
            self.note(f"{key}: placed {self.t - t0:.0f} s ago and nothing stands there (the order was lost): placing it again")

    # ---------------------------------------------------------------- the army: defend, and one counter-attack after a push dies
    def army(self, w):
        t = w.t
        self.unstick(w)
        self.garrison_fb(w)
        self.tomahawks(w)
        rows = self.army_rows(w)
        ours = float(sum(COSTS[w.tm[r]] for r in rows))
        thr = self.threats(w)
        if thr:
            self.push_peak = max(self.push_peak, float(sum(COSTS[w.tm[r]] for r in thr)))
            self.threat_last = t
        if self.phase != "attack":
            if (self.lv["counter"] and self.push_peak >= PUSH_MIN and not thr and t - self.threat_last >= CALM_S
                    and len(self.counters) < MAX_COUNTERS and t - self.counter_end >= COUNTER_GAP and self.beam is None):
                v = self.enemy_army_value(w)
                if ours >= max(ARMY_MIN, EDGE * v):
                    self.counters.append(round(t, 1))
                    self.counter_t0, self.counter_ours = t, ours
                    self.set_phase("attack")
                    self.mark("counter1", w, f"COUNTER-ATTACK {len(self.counters)}: the push (${self.push_peak:.0f}) is gone, our army ${ours:.0f} "
                                             f"v ${v:.0f} in view")
                    self.push_peak = 0.0
            if self.push_peak and not thr and t - self.threat_last > 90.0:
                self.push_peak = 0.0          # no edge to use: forget this push
        elif self.counter_t0 is not None:
            if t - self.counter_t0 > COUNTER_S or ours < LOSS_STOP * self.counter_ours or not rows:
                self.note(f"counter-attack over after {t - self.counter_t0:.0f} s: army ${ours:.0f} of ${self.counter_ours:.0f}; back to building")
                self.counter_t0, self.counter_end = None, t
                self.set_phase("camp")
        saved = self.shots
        if self.phase != "attack":
            self.shots = []              # the parent attacks after its 2nd / 3rd shot: never here, only the counter
        try:
            super().army(w)
        finally:
            self.shots = saved


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m bot.scripted_fortress")
    ap.add_argument("--spawn", type=int, default=1)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--level", type=int, default=FT_DEFAULT, choices=sorted(FT_LEVELS))
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--slow", type=float, default=None)
    ap.add_argument("--knobs", default="", help='JSON single changes on top of --level, e.g. {"counter": false}')
    ap.add_argument("--policy", default=O.POLICY)
    ap.add_argument("--exe", default=O.EXE)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--max-commit", type=float, default=78.0)
    ap.add_argument("--takeover-model", default="none")
    a = ap.parse_args(argv)
    O._no_window()
    if O.commit_pct() >= a.max_commit:
        print("commit charge too high: not starting a game")
        return 2
    busy = O.other_games()
    if busy:
        print("another game is running on this PC: not starting\n  " + "\n  ".join(busy))
        return 3
    import torch
    torch.set_num_threads(int(os.environ.get("WARROOM_TORCH_THREADS", "2" if os.name == "nt" else "1")))
    os.environ["WARROOM_TRAINER_EXE"] = a.exe
    from bot.eval_games import one
    from bot.online import game_env
    from bot.imitate import Policy
    from bot.policy_flags import roll_flags
    from bot import ladder
    tag = f"ft_s{a.spawn}_{a.seed}_L{a.level}" + (f"_slow{a.slow:g}" if a.slow is not None else "")
    work = os.path.join(a.out, time.strftime("%Y-%m-%d_%H%M") + "_" + tag)
    os.makedirs(work, exist_ok=True)
    drill = {"title": "Fortress v Bot", "map": O.MAP, "faction": "FactionAmerica", "observer": True, "end_on_win": True,
             "cash": 10000, "max_s": a.minutes * 60, "seed": a.seed, "you_slot": 0, "holograms": False, "steps": [],
             "session": os.path.join(work, f"{tag}.session.json"),
             "bots": [{"slot": 1, "faction": "FactionAmerica", "start": a.spawn, "color": 1},
                      {"slot": 2, "faction": "FactionAmerica", "start": 1 - a.spawn, "color": 2}]}
    bot = FortressBot(spawn=a.spawn, seed=a.seed + 1, fl_level=a.level, slow=a.slow, knobs=json.loads(a.knobs) if a.knobs else None)
    bot.note(f"level {bot.fl_level}, slow {bot.slow:g} s: {bot.lv}")
    pol = Policy(a.policy, device="cpu", seed=a.seed, temperature=0.8, map_name=O.MAP_NAME, plan=None,
                 **roll_flags(True), units_decode="any", move_bias=1.39)
    t0 = time.time()
    r = one(drill, work, tag, bot, bot_name=O.BOT_NAME, extra_env=game_env(a.policy), policy2=pol.act)
    sess = ladder.result(drill["session"], keep_you=True) or {}
    sides, win = sess.get("sides", []), sess.get("winner")
    res = {"won": r.get("won"), "length_s": r.get("length_s"), "wall_s": round(time.time() - t0),
           "winner": None if win is None else sides[win].get("name"), "seed": a.seed, "spawn": a.spawn, "level": bot.fl_level,
           "level_cfg": bot.lv, "events": bot.ev, "counters": bot.counters, "shots": bot.shots, "built": r.get("built"),
           "units_lost": r.get("units_lost"), "buildings_lost": r.get("buildings_lost")}
    with open(os.path.join(work, "result.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    with open(os.path.join(work, "script_log.txt"), "w", encoding="utf-8") as f:
        for tt, ph, txt in bot.log:
            f.write(f"{int(tt // 60)}:{tt % 60:04.1f} [{ph}] {txt}\n")
    print(json.dumps(res, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
