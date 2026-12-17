"""The Tomahawk rusher (9 Nov 2026; league name tomahawkrush): the Cautious Tomahawk's contrast. No defence at all: the Strategy Center
rush, then every dollar into Tomahawks, Avengers and Missile Defenders, attacking at once with the Cautious Tomahawk's army (MDs in front,
Tomahawks behind them). USA v USA. His voice: C:\\WarRoomBot\\scripted\\sketches\\session 2026-11-09-16-25\\ (brief.md, 18:23-19:19; the
rest of that recording is the Cautious Tomahawk: bot/scripted_cautioustomahawk.py); nothing was drawn for this one.

His words:
  (the recording of 9 Nov 16:25) "this is going to be in contrast to another strategy ... This one is the cautious one. The other one
  that's not cautious ... it's not going to make defenses ... It's just going to play like how the other ones, we are rushing a ...
  strategy center ... Let's actually say it's not even going to make a defense, okay? This one is just not cautious at all ... it's going
  to just rush a strategy center. It's just spamming this unit composition that we just did, the one with missile defenders and Tomahawk
  ... it just starts spamming that immediately and starts attacking. So for it, it's not going to wait until you have like a lot of
  money. It's just going to attack immediately."
  (his answers on the hybrid, 9 Nov ~18:10) "for every 2 Tomahawks that we make, we should be making an Avenger. For this applies for the
  both of them"; "the Tomahawk Rush, the one that goes faster without defenses ... if they only have one defense, we can literally kill
  that defense very easily with Tomahawks, instantly"; "the not cautious tomahawk rusher, the one that doesn't make defense ... it's a
  risky strategy, and I don't believe the AI is able to pull off good micro with the tomahawks".

How it plays (the base is the super weapon bot's: its frame and spawn mirroring, build(), the opening (Power Plant, Barracks, Supply
Center, War Factory; Barracks: an MD, a Ranger, the capture upgrade, 2 Rangers), the SpyDrone and the Spy Satellite over our base, selling
the Supply Center and the Command Center once the War Factory stands, the Strategy Center on its spot, power upkeep, the Dozers' safety
and upkeep, the Rangers on our oils; no Fire Base, no cannon, no drop zone). The battle plan (tw_plan, shared): Bombardment while the army
gathers, Search and Destroy while it attacks (the player, 9 Nov ~18:50: "when we make the decision to start attacking, we switch ... both
of these, the Tomahawk and the other one"):
  1. The Strategy Center rush: its $2500 comes first; 2 MDs meanwhile.
  2. Then all the money into the army (tw_produce, shared with the Cautious Tomahawk): Tomahawks from the War Factory with an Avenger for
     every 2 Tomahawks, MDs 1 to 1 with the Tomahawks from the Barracks.
  3. The army (TomahawkArmy, bot/scripted_cautioustomahawk.py) gathers in front of our base and goes at once, at push_at units (art_min
     of them Tomahawks): the push protocol with the artillery and escort ranks (bot/scripted_push.py): MDs in front locking what comes into
     the circle, Tomahawks behind them shooting what they see (a defence first, from out of its reach: "we can literally kill that defense
     very easily with Tomahawks"), Avengers between them shooting down missiles; on to its nearest building until it is dead; production
     never stops for the attack ("it keeps making units in the back and reinforcing those units"): reinforcements straight to the army
     while it wins, in groups of 3 otherwise; losing: back to the front of our base, a blob, again.
  4. (top level) Money left over with every Barracks and War Factory busy: a Supply Center back (a War Factory needs one), more War
     Factories, then a 2nd Barracks, each beside the first one (all the money spent).
Levels (TR_LEVELS): 3 = the top (default): push at 4 (2 Tomahawks), up to 3 War Factories and 2 Barracks. 2 = the middle: one decision a
second, push at 6 (3 Tomahawks), one War Factory, one Barracks.

Our additions, each logged when it acts:
  1. The army gathers at the super weapon bot's front point (in the Strategy Center's Bombardment reach) and goes at push_at with art_min
     Tomahawks (his "attack immediately"; the first Tomahawks need the Strategy Center).
  2. More production when money floats (top level).
  3. 2 MDs before the Strategy Center stands (the opening's MD and one more), then the MDs one ahead of the Tomahawks.

    python -m bot.scripted_tomahawkrush --spawn 1 --seed 3001 [--level 3]      # one lockstep game v the main bot
    python -m bot.scripted_tomahawkrush --human --level 3 --you-spawn 1         # you v the Tomahawk rusher
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import scripted_opus as O  # noqa: E402
from bot import scripted_dozerhunter as DH  # noqa: E402
from bot.scripted_opus import MD, RAX, SC, WF  # noqa: E402
from bot.scripted_superweapon import COST, SK_FRONT, STRAT, TOMAHAWK, SuperweaponBot  # noqa: E402
from bot.scripted_push import AVENGER  # noqa: E402
from bot.scripted_cautioustomahawk import TomahawkArmy  # noqa: E402

OUT = r"C:\WarRoomBot\scripted_tomahawkrush"
LEAGUE_NAME = "tomahawkrush"

# push_at / art_min: the army goes at this many units, this many of them Tomahawks; regroup_max: a regrouped blob goes again at this
# many whatever beat it; wf_max / rax_max: War Factories and Barracks at most (more when money floats); think_s: one decision every
# think_s s (0: every decision)
TR_LEVELS = {2: dict(name="middle", think_s=1.0, push_at=6, art_min=3, regroup_max=12, wf_max=1, rax_max=1, float_money=1500.0, float_s=20.0),
             3: dict(name="top", think_s=0.0, push_at=4, art_min=2, regroup_max=12, wf_max=3, rax_max=2, float_money=1500.0, float_s=20.0)}
TR_DEFAULT = 3


class TomahawkRushBot(TomahawkArmy, SuperweaponBot):
    def __init__(self, spawn: int = 1, takeover_model: str | None = None, takeover_at: float | None = None, seed: int = 0,
                 level: int | None = None, slow: float | None = None):
        super().__init__(spawn, takeover_model, takeover_at, seed, slow=slow)       # slow: the slowness toolkit (OpusBot.slow_layer)
        self.tr_level = TR_DEFAULT if level is None else int(level)
        self.lv = dict(TR_LEVELS[self.tr_level])
        self.float_since = None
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
    def armed(self) -> bool:
        return "strat" in self.done        # power upkeep (and power first for every building that takes it) from the Strategy Center on

    def late(self) -> bool:
        return False

    def cannon(self, w):
        return

    def mission(self, w):
        return

    def scans(self, w):
        return

    def tech(self, w):
        """the super weapon bot's Strategy Center rush (once the War Factory stands; its spot) and its battle plan; no Fire Base, no cannon"""
        if self.corner_up is None:
            self.corner_up = (self.deep_spot(), 0.0)
        sc_done = self.built_any(w, SC) or "sell_sc" in self.done
        wf_up = self.built_any(w, WF)
        if "sc" in self.done and sc_done and "strat" not in self.done:
            q, a = self.sk("strat")
            if ("strat", round(q[0], 3), round(q[1], 3)) in self.spots_failed and self.nearest_legal(w, STRAT, q, a, 0.04) is None:
                q, _ = self.sk("strat_alt")
            self.build(w, "strat", STRAT, q, a, role="a", gate=wf_up and w.money >= COST[STRAT], prio=1)
        self.tw_plan(w)                    # Bombardment while it gathers, Search and Destroy while the army attacks

    # ---------------------------------------------------------------- spending: all of it on the army
    def camp(self, w):
        if "r3" not in self.done:
            return                                       # the opening's queue at the Barracks first
        raxes, wfs = self.mine(w, RAX, True), self.mine(w, WF, True)
        money = w.money - (COST[STRAT] if "strat" not in self.done else 0.0)      # the Strategy Center first (the Tomahawks need it)
        money = self.tw_produce(w, raxes, wfs, money, md_floor=2)
        self.more_production(w, raxes, wfs, money)

    def more_production(self, w, raxes, wfs, money):
        """(addition 2, top level) money left over with every Barracks and War Factory busy for float_s: a Supply Center back (a War
        Factory needs one), more War Factories (up to wf_max), then a 2nd Barracks (up to rax_max), each beside the first one"""
        t, lv = w.t, self.lv
        busy = bool(wfs) and bool(raxes) and self.built_any(w, STRAT) and all(len(w.queue_at(x)) >= 2 for x in raxes + wfs)
        if money >= lv["float_money"] and busy:
            self.float_since = self.float_since if self.float_since is not None else t
        else:
            self.float_since = None
        if self.float_since is None or t - self.float_since < lv["float_s"]:
            return
        n_wf, n_rax = len(self.mine(w, WF)), len(self.mine(w, RAX))
        if n_wf < lv["wf_max"]:
            if not self.mine(w, SC):
                key, tmpl, first, cost = "sc2", SC, wfs[0], COST[SC]
            elif not self.built_any(w, SC):
                return                                   # a War Factory waits for the Supply Center to stand
            else:
                key, tmpl, first, cost = f"wfx{n_wf}", WF, wfs[0], COST[WF]
        elif n_rax < lv["rax_max"] and raxes:
            key, tmpl, first, cost = f"raxx{n_rax}", RAX, raxes[0], COST[RAX]
        else:
            return
        if key in self.done:
            return
        if key not in self.spot2:
            a0 = self.sk({SC: "sc", WF: "wf", RAX: "rax"}[tmpl])[1]
            self.spot2[key] = (self.nearest_legal(w, tmpl, w.p(first), a0, 0.12), a0)
        q, a0 = self.spot2[key]
        if q is not None and self.build(w, key, tmpl, q, a0, gate=money >= cost, prio=5):
            self.note(f"money left over (${w.money:.0f}, every Barracks and War Factory busy {lv['float_s']:.0f} s): {key}")

    # ---------------------------------------------------------------- the army (the Cautious Tomahawk's)
    def tw_rows(self, w):
        return [r for r in np.flatnonzero((w.rel == 0) & ~w.inside & ~w.struct) if int(w.tm[r]) in (TOMAHAWK, AVENGER, MD)]

    def tw_stage(self):
        return self.K.p(SK_FRONT)

    def army_rows(self, w):
        return self.tw_rows(w)

    def army(self, w):
        self.tomahawk_army(w)


# ---------------------------------------------------------------- games
def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m bot.scripted_tomahawkrush")
    ap.add_argument("--spawn", type=int, default=1)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--level", type=int, default=TR_DEFAULT, choices=sorted(TR_LEVELS), help="3 = the top (default), 2 = the middle")
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--human", action="store_true", help="you play slot 0 (live, -wrbot); the Tomahawk rusher is the other seat")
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
    extra = lambda b: {"level": b.tr_level, "level_cfg": b.lv, "pushes": b.n_push, "regroups": b.n_regroup, "army_peak": b.peak}
    if a.human:
        bot = TomahawkRushBot(spawn=1 - a.you_spawn, takeover_model=None, seed=a.seed + 1, level=a.level)
        bot.note(f"the Tomahawk rusher, level {bot.tr_level} ({bot.lv['name']}), v the human: {bot.lv}")
        return DH.human_game(a, bot=bot, tag=f"{LEAGUE_NAME}_human_L{a.level}_you{a.you_spawn}", title="You vs the Tomahawk rusher", res_extra=extra)
    bot = TomahawkRushBot(spawn=a.spawn, takeover_model=None, seed=a.seed + 1, level=a.level)
    bot.note(f"the Tomahawk rusher, level {bot.tr_level} ({bot.lv['name']}): {bot.lv}")
    tag = f"{LEAGUE_NAME}_s{a.spawn}_{a.seed}" + (f"_L{a.level}" if a.level != TR_DEFAULT else "")
    return DH.lockstep_game(a, bot, tag, res_extra=extra)


if __name__ == "__main__":
    sys.exit(main())
