"""A scripted bot that plays like the player: his Chinook drop, written from his own games and what he said (8 Nov 2026).

No model, no training: rules in the player's seat. Written from the player's replays in C:\\WarRoomBot\\human_games (decision rows
rows\\h*_0.npz, dense views of both seats in C:\\WarRoomBot\\scripted\\clone_cache) and his words of 8 Nov. Only the plumbing of
bot/scripted_user.py is shared (orders through bot.bridge, placement through bot.place_rules.Legal, the game through
bot.eval_games.one); the play is new.

Frame (C:\\WarRoomBot\\scripted\\FRAME.md): every point below is in the player's frame, spawn 1 (his seat in his games). Spawn 0 is the
map's mirror: (x, y) -> (y, x) and every building angle a -> 90 deg - a (imitate.map_symmetry g_map 4). The player: "they are
literally the same positions but mirrored": positions AND rotations, everything.

What the player does, read from his games (game seconds; for each phase his fastest line, as he asked: "where I loaded up my Chinook
the fastest and was in the enemy base the fastest ... obtained their oils the fastest ... obtained my oils the fastest"):
  opening (h1907: his fastest load 0:49, Chinook off 0:54, drop 1:07): 2nd Dozer 0:00, Power Plant 0:01, SpyDrone science 0:05 and
    the drone into the bot's base 0:07, Barracks in his home corner 0:13, Supply Center 0:25, 2 MDs + Rangers 0:31, War Factory 0:39.
  the drone: the bot's SpyDrone is stealthed and hovers over his base; he fires the Spy Satellite over his own base (0:38-0:41), his
    MDs laser-lock it and it dies (0:45-0:51) before the Chinook loads. "If you can't see the drone anymore, it just leaves."
  load: Dozer + 2 MDs + 1 Ranger fill the Chinook's 8 slots (5 + 1 + 1 + 1); sell the Command Center and Supply Center for cash.
  drop: in front of where the forward Barracks will face; the Barracks in a side corner of the bot's base, facing its oils (his click).
  then: Rangers from the forward Barracks, each to its own derrick (spread, never all on one); the Dozer runs over infantry, MDs
    first; the MDs laser-lock every vehicle that comes at the Barracks; always 2 MDs in the enemy base (cancel what is being built,
    build an MD); Humvees hunt MDs first, then Rangers, park inside a Fire Base's minimum range, drive back from a Patriot; every
    enemy Ranger taking an oil is killed; spare Rangers capture the bot's buildings (his 2:20-3:17); once every oil has its Ranger
    the forward and captured Barracks make MDs, which with the Humvees hit the bot's last buildings (his x10 MDs, 3:19), and with
    none known they sweep the map: the game ends only when every building of the bot is gone.
  Every targeted order is asked of the engine first (its pair block), so the game refuses none.
  One change from his order, for speed: the capture upgrade is queued right after the Chinook's Ranger instead of after all 4
  Rangers (one Barracks queue: his way it finished at 1:31-1:37, this way ~1:17, so the oils come ~15 s sooner).

    python -m bot.scripted_opus --spawn 1 --seed 4242          # one lockstep game v rlnp0_s25200: replay, result.json, script log
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import bridge as B, obs_spec as S  # noqa: E402

E = S.ENTITY.index
NAMES = [n[0] for n in B.templates()]
TID = {n: i for i, n in enumerate(NAMES)}
DOZER, PP, RAX, SC, WF, CC = (TID["America" + n] for n in ("VehicleDozer", "PowerPlant", "Barracks", "SupplyCenter", "WarFactory",
                                                           "CommandCenter"))
MD, RANGER, HUMVEE, CHINOOK = (TID["America" + n] for n in ("InfantryMissileDefender", "InfantryRanger", "VehicleHumvee", "VehicleChinook"))
DERRICK = TID["TechOilDerrick"]
CAPTURE_UPG = 80            # Upgrade_InfantryCaptureBuilding (upgrades.json): 30 s, $1000 (Upgrade.ini)
P_LASER, P_CAPTURE, P_DRONE, P_SAT = 38, 39, 46, 47      # powers.json: MD laser-guided missiles, Ranger capture, SpyDrone, SpySatellite
SCI_DRONE = 88              # sciences.json SCIENCE_SpyDrone
COST = {MD: 300, RANGER: 225, HUMVEE: 700, "upg": 1000}

TRAINER = r"C:\WarRoomBot\Trainer"
MAP = "UserData\\Maps\\!1v1 cxn 3 oils test\\!1v1 cxn 3 oils test.map"
MAP_NAME = "!1v1 cxn 3 oils"
POLICY = r"C:\WarRoomBot\rl\rlnp0\rlnp0_s25200_policy.pt"
EXE = "WarRoomTrainer_aggro6_script_names.exe"          # (8 Nov) plain names: this side "Your Script", the bot "Bot s25200"
BOT_NAME = "Your Script"
PLACEMENTS = r"C:\WarRoomBot\scripted\placements.json"   # the player's click: forward Barracks + angle, drop point
OUT = r"C:\WarRoomBot\scripted_opus"
CREATE_NO_WINDOW = 0x08000000

# ---------------------------------------------------------------- the player's own numbers, user frame (spawn 1)
# h1907 (his fastest load and drop): each build spot and angle is his own order in that game
OPENING = {"pp": (0.780, 0.161, -167.0), "rax": (0.847, 0.102, 93.0), "sc": (0.739, 0.230, -37.0), "wf": (0.920, 0.159, -172.0)}
DRONE_AT = (0.212, 0.767)       # his SpyDrone target in the bot's base (0:07)
SCAN_AT = (0.796, 0.212)        # his Spy Satellite over his own base (0:40): it reveals the bot's stealthed drone
MD_HOME = (0.832, 0.150)        # his 2 MDs wait for the drone here (guard_position 0:42)
LOAD_AT = (0.823, 0.167)        # his Chinook picks them up here (0:45)
WF_RALLY = (0.236, 0.717)       # his War Factory rally (0:59): the Humvees head for the bot's base
T_SCI, T_DRONE = 5.0, 7.3
# his other side corner (user frame): the forward Barracks of his two newest games, h2112 and h2117 (averaged), and his drop in front
B_CORNER = ((0.3675, 0.9385), 176.5, (0.300, 0.940))
# his forward Barracks in his games (user frame): fallback spots after his click and his other side corner
HIS_FWD =(("h1901", 0.051, 0.738, 89.0), ("h1855", 0.054, 0.821, 83.0), ("h1907", 0.301, 0.940, -180.0), ("h1838", 0.226, 0.933, -180.0))
# Weapon.ini (INIZH.big), world units
MD_RANGE, LASER_RANGE, FB_MIN, FB_RANGE, PATRIOT_RANGE = 175.0, 300.0, 50.0, 275.0, 225.0
# The difficulty ladder (9 Nov) for the league members opus_L1..: the player, "it's gonna win 0% against my scripted bots ... I'm worried
# about us not giving enough signal", then (no fixed delay before the drop) "every move that it makes is like a little bit slower ... a
# bit slower through everything. But yeah, it's still trying to deny oils ... We need some kind of progressive, a little bit of
# progressiveness, like a little bit of a buffer". So one slowness s (seconds) per level, on everything the script does: an order goes
# out only once the script has wanted it for s on end (every move, the drop's included, s later; a want that goes away first is never
# sent), a new thing of the bot exists for it only s/2 after it came into view, and it decides every (1 + s/2) x 8 frames instead of 8.
# The plan itself is unchanged: the drop and the oil denial still happen, slower. The top level is the full script (s 0).
# (A slower decision interval alone did nothing up to 1.6 s, then broke the micro at once: the 9 Nov sweep.)
# Measured v the main bot s39205 (9 Nov, hosta, 4 games each, spawns 0/1 x seeds 2001/2002), s: drop, the bot's oil money by 4:00, its
# wins: 0: 1:10, $450, 0/4 | 1: 1:09, $1050, 1/4 | 2: 1:19, $1350, 1/4 | 3: 1:23, $2150, 1/4 | 4: 1:28, $1150, 0/4 | 5: 1:36, $3000,
# 1/4 | 6: 1:45, $4500, 2/4 | 7: 1:52, $4050, 2/4 | 8: 2:01, $5600, 3/4 | 9: 2:12, $6900, 4/4 | 11: the plan stalled in 1 of 4 (no
# load), so the slowest level is 9. L1..L8 = s 9, 8, 7, 6, 5, 3, 1, 0 (L8 = the full script).
SLOW = {1: 9.0, 2: 8.0, 3: 7.0, 4: 6.0, 5: 5.0, 6: 3.0, 7: 1.0, 8: 0.0}
TOP = max(SLOW)
DECIDE_FRAMES = 8           # the full script's decision interval, frames (60 a second)
LOCK_START, LOCK_HOLD = 190.0, 1.6       # laser lock ordered within 190 (the ability starts within 200); no other order for 1.6 s after it
                                         # (the laser runs ~1.2 s after the order when it starts at all: replays of 8 Nov)
DEFENCES = ("FireBase", "PatriotBattery")
# (botfix-1011, the rule for every family: "when you clearly have [won], but you're not attacking, you're just standing there")
AHEAD_MIN_N, AHEAD_MIN_V, AHEAD_FOE_FRAC, AHEAD_WIN_S, AHEAD_QUIET_S, AHEAD_MIN_T = 6, 2400.0, 0.30, 25.0, 15.0, 120.0
AHEAD_SKIP = ("Dozer", "Chinook", "Drone", "Truck", "Ambulance")
JITTER = 0.30 if os.environ.get("WARROOM_SCRIPT_VARY30") == "1" else 0.25          # (botfix-1011, the outside review: "vary the scripts") each key timing of a game is drawn +-25% from the game seed
TAKEN_R = 0.08          # (the player on bat 5) a building of the bot this near a side corner's Barracks spot (160 world units): the corner is taken


def ang_wrap(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


class Mirror:
    """The player's frame (spawn 1) -> this game's spawn: identity, or the map's swap (x, y) -> (y, x) with a -> 90 - a."""

    def __init__(self, spawn: int):
        self.swap = spawn == 0

    def p(self, q):
        return (float(q[1]), float(q[0])) if self.swap else (float(q[0]), float(q[1]))

    def a(self, deg: float) -> float:
        return ang_wrap(90.0 - deg) if self.swap else ang_wrap(deg)


def dist(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def unit(v):
    n = math.hypot(v[0], v[1]) or 1.0
    return (v[0] / n, v[1] / n)


def clip01(q, m=0.02):
    return (min(max(float(q[0]), m), 1 - m), min(max(float(q[1]), m), 1 - m))


def short(t: int) -> str:
    n = NAMES[int(t)] if 0 <= int(t) < len(NAMES) else "?"
    for p in ("America", "Tech"):
        if n.startswith(p) and len(n) > len(p):
            n = n[len(p):]
    for p in ("Vehicle", "Infantry"):
        if n.startswith(p):
            n = n[len(p):]
    return n


def load_click(spawn: int):
    """The player's click (placements.json, FRAME.md frame) in this game's frame: (barracks xy, angle deg, drop xy, source). A spawn
    the file lacks is the other one mirrored."""
    try:
        with open(os.environ.get("WARROOM_PLACEMENTS", PLACEMENTS), encoding="utf-8") as f:
            pl = json.load(f)
    except OSError:         # a host without the file: the player's click as saved there on 8 Nov
        pl = {"spawn1": {"barracks": [0.0626, 0.6424], "barracks_angle_deg": 91.8, "drop": [0.0548, 0.6987]}}
    me, other = f"spawn{spawn}", f"spawn{1 - spawn}"
    if me in pl:
        c = pl[me]
        return tuple(c["barracks"]), float(c["barracks_angle_deg"]), tuple(c["drop"]), f"placements.json {me}"
    c = pl[other]
    m = Mirror(0)        # the swap is its own inverse
    return m.p(c["barracks"]), m.a(float(c["barracks_angle_deg"])), m.p(c["drop"]), f"placements.json {other}, mirrored"


# ---------------------------------------------------------------- one observation, read once
class World:
    def __init__(self, obs, home, enemy_start):
        ent = obs.entities
        self.obs = obs
        self.n = n = len(ent)
        self.t = obs.header["frame"] / 60.0
        self.W = float(obs.header.get("map_w") or 0.0) or 2000.0
        self.ids = [int(v) for v in obs.ids]
        self.row = {k: r for r, k in enumerate(self.ids)}
        f = lambda k: ent[:, E(k)]
        self.tm, self.rel = f("template").astype(int), f("relation").astype(int)
        self.x, self.y = f("x").astype(float), f("y").astype(float)
        self.inside, self.ghost = f("inside") > 0, f("ghost") > 0
        self.built, self.idle, self.busy = f("built") >= 0.999, f("idle") > 0, f("building") > 0
        self.wslot = np.rint(f("weapon_slot")).astype(int)          # an MD at 1: its laser lock is running (the SECONDARY weapon)
        self.hp, self.contained, self.has_builder = f("hp"), f("contained"), f("has_builder") > 0
        self.struct, self.inf, self.veh, self.air = f("structure") > 0, f("infantry") > 0, f("vehicle") > 0, f("aircraft") > 0
        self.money = float(obs.scalars[S.SCALAR.index("money")])
        self.home, self.es = home, enemy_start
        own = self.rel == 0

        def mine(t, outside=True):
            m = own & (self.tm == t)
            if outside:
                m &= ~self.inside
            return np.flatnonzero(m).tolist()
        self.cc, self.raxes, self.scs, self.wfs, self.pps = mine(CC), mine(RAX), mine(SC), mine(WF), mine(PP)
        self.dozers, self.mds, self.rangers, self.humvees = mine(DOZER), mine(MD), mine(RANGER), mine(HUMVEE)
        self.mds_all, self.rangers_all, self.dozers_all = mine(MD, False), mine(RANGER, False), mine(DOZER, False)
        ch = mine(CHINOOK, False)
        self.chinook = ch[0] if ch else None
        self.derricks = np.flatnonzero(self.tm == DERRICK).tolist()
        enemy = self.rel == 2
        self.enemy = np.flatnonzero(enemy & ~self.ghost).tolist()                     # seen now
        self.enemy_known = np.flatnonzero(enemy).tolist()                             # seen now or remembered (ghosts)
        self.einf = [r for r in self.enemy if self.inf[r]]
        self.emd = [r for r in self.einf if self.tm[r] == MD]
        self.eveh = [r for r in self.enemy if (self.veh[r] or self.air[r]) and not self.struct[r]]
        self.edrone = [r for r in self.eveh if "Drone" in NAMES[self.tm[r]]]
        self.estruct = [r for r in self.enemy_known if self.struct[r] and self.tm[r] != DERRICK]
        self.fbs = [r for r in self.estruct if "FireBase" in NAMES[self.tm[r]]]
        self.pats = [r for r in self.estruct if "Patriot" in NAMES[self.tm[r]]]

    def react_filter(self, seen: dict, react: float):
        """(the difficulty ladder) a thing of the bot exists for the script only `react` s after it came into view; out of view over 2 s
        and back = a new sighting. seen: id -> [first, last] (kept by the bot across decisions)."""
        t = self.t
        for r in self.enemy_known:
            s = seen.get(self.ids[r])
            if s is None or t - s[1] > 2.0:
                seen[self.ids[r]] = [t, t]
            else:
                s[1] = t
        ok = lambda r: t - seen[self.ids[r]][0] >= react
        for k in ("enemy", "enemy_known", "einf", "emd", "eveh", "edrone", "estruct", "fbs", "pats"):
            setattr(self, k, [r for r in getattr(self, k) if ok(r)])

    def p(self, r):
        return (float(self.x[r]), float(self.y[r]))

    def d(self, r, q):
        return math.hypot(float(self.x[r]) - q[0], float(self.y[r]) - q[1])

    def near(self, rows, q, r=None):
        rows = [k for k in rows if r is None or self.d(k, q) < r]
        return min(rows, key=lambda k: self.d(k, q)) if rows else None

    def wu(self, units: float) -> float:
        """world units -> map fraction"""
        return units / self.W

    def enemy_half(self, r) -> bool:
        return self.d(r, self.es) < self.d(r, self.home)

    def queue_at(self, prod_row):
        """[(kind 1 unit / 2 upgrade, vocabulary index)] of one producer, in queue order"""
        q = self.obs.queue
        if q is None:
            return []
        return [(int(e[0]), int(e[1])) for e in q if int(e[0]) in (1, 2) and int(e[2]) == prod_row]

    def upgrade(self, k) -> int:
        u = self.obs.upgrades
        return 0 if u is None else int(u[k])

    def power(self, p) -> float:
        return -1.0 if self.obs.powers is None else float(self.obs.powers[p])

    def can_power(self, r) -> bool:
        return self.obs.can(r, B.ORDER["power_at_object"])

    def ok(self, typ: str, r: int, tgt: int, power: int = -1) -> bool:
        """The engine's own answer (the pair block, WARROOM_LEGAL=1): may unit r give this order on row tgt? Asked before every
        targeted order, so the game never refuses one (illegal moves should not be possible). True when the block is
        absent or does not list the unit (it lists the first 96)."""
        o = self.obs
        if getattr(o, "pair_bits", None) is None:
            return True
        k = o.pair_kind(B.ORDER[typ], power)
        if k is None:
            return True
        a = np.flatnonzero(o.pair_rows.astype(np.int64) == int(r))
        if not len(a) or int(tgt) >= 64 * o.pair_bits.shape[2]:
            return True
        return bool((int(o.pair_bits[k][a[0]][int(tgt) >> 6]) >> (int(tgt) & 63)) & 1)

    def capturable(self, s) -> bool:
        return self.tm[s] in (CC, RAX, WF, SC, PP)


# (10 Nov: "the whole toolkit ... your main toolkit will be just making it a bit slower") the slowness as a toolkit of EVERY scripted
# family: a bot with slow > 0 (seconds, a float) sends an order only once it has wanted it for `slow` s on end, sees a new thing of the
# bot `slow`/2 late and decides every (1 + slow/2) x 8 frames. OpusBot.decide has it inline; a family with its own decide() calls
# slow_layer(w) right after it resets its candidate orders.
class Latent(list):
    """the candidate orders of one decision: sort() (called once, right before they are sent) drops the ones not yet wanted for the bot's
    latency on end (a want that goes away first is never sent)"""

    def __init__(self, bot, w):
        super().__init__()
        self.bot, self.w = bot, w

    def sort(self, key=None, reverse=False):
        super().sort(key=key, reverse=reverse)
        b, w, t = self.bot, self.w, self.w.t
        now, keep = {}, []
        for c in self:
            k = b.ident(c, w)
            first = b.wanted.get(k, (t, t))[0]
            now[k] = (first, t)
            if t - first >= b.latency - 1e-6:
                keep.append(c)
        for k, v in b.wanted.items():              # a want missing from a decision or two keeps its wait
            if k not in now and t - v[1] <= b.forget:
                now[k] = v
        for c in keep[:2]:                         # the two that go out now wait afresh next time
            now.pop(b.ident(c, w), None)
        b.wanted = now
        self[:] = keep


# ---------------------------------------------------------------- the bot
class OpusBot:
    def __init__(self, spawn: int = 1, takeover_model: str | None = None, takeover_at: float | None = None, seed: int = 0,
                 level: int | None = None, slow: float | None = None):
        from bot.place_rules import Legal
        self.spawn = spawn
        self.level = TOP if level is None else int(level)       # the difficulty ladder (SLOW; the top level = the full script)
        self.slow = float(SLOW[self.level] if slow is None else slow)       # slow: a slowness of its own (the ladder's measurement)
        self.latency = self.slow                                             # an order goes out once wanted this long on end, s
        self.react = self.slow / 2.0                                         # a new thing of the bot is seen this late, s
        self.delay = max(1, min(600, round(DECIDE_FRAMES * (1.0 + self.slow / 2.0))))     # its decision interval, frames (engine: 1..600)
        self.forget = max(1.0, 3.0 * self.delay / 60.0)                      # a want missing this long starts its wait again, s
        self.wanted = {}                        # want identity -> (first wanted, last wanted) (the latency)
        self.seen = {}                          # the bot's things: id -> [first sighting, last sighting] (reaction delay)
        # (the player, 8 Nov) "the take over is if it gets cleared from the enemy base, it loses all units there, not including spy drone":
        # then the WarRoom bot (the run's latest gated checkpoint) plays our seat for the rest of the game, from the live game
        self.tk_model, self.tk_at, self.tk_seed = takeover_model, takeover_at, seed
        self.tk_pol, self.tk_since = None, None
        self.M = Mirror(spawn)
        self.legal = Legal(map_name=MAP_NAME)
        self.t = 0.0
        self.log, self.ev = [], {}            # (t, phase, text); event -> first game time
        self.last, self.done, self.job = {}, {}, {}
        self.locks = {}            # MD id -> (target id, game time of its last laser lock order)
        self.phase = "opening"
        self.home = self.es = None
        self.corners, self.corner, self.spots_failed, self.fwd_try = None, None, set(), None
        self.taken = {}            # side corner (0 = A, 1 = B) -> the bot's building seen on or near its Barracks spot: never dropped at again
        self.oil_centre = None
        self.fwd_rax_id = None
        self.der_of = {}           # derrick id -> Ranger id: one Ranger per derrick
        self.cap_sent = {}         # Ranger id -> (target id, t) of its last capture order
        self.push_ids = set()      # MDs made at home after the drop: they ride in the Humvees (never the 2 forward MDs)
        self.guard_ids = set()     # MDs that are (or were) in the enemy base for the forward Barracks
        self.drone_seen_ids = set()
        self.chase = {}            # vehicle id -> (target id, kind, target xy, target name, a capture stopped?)
        self.chase_t = {}          # (vehicle id, target id) -> when that chase began
        self.seen_pts = {}         # sweep grid point -> last time one of our units stood near it (the hunt for the last buildings)
        self.sweep_taken = set()
        self.bld_seen, self.captured = set(), set()      # ids of the bot's buildings seen; those that became ours (captured)
        self.stale = {}            # remembered building id -> until when it is ignored (found not there)
        self.kills = {"crush": 0, "humvee": 0, "deny": 0}
        self.loaders = []
        self.prev_illegal, self.sent_last = 0, []
        self.cands, self.claimed = [], set()
        # (botfix-1011) the per-game variation: a seeded stream (game seed + spawn), one +-25% draw per named timing, the drawn values logged
        self.rng = random.Random(f"botfix-1011:{int(seed)}:{int(spawn)}")
        self.jit_vals = {}
        self.ahead_now, self.ahead_hist, self.ahead_foes_seen, self.ahead_big_t = False, [], False, 0.0      # the "clearly ahead" rule (update_ahead)

    # ---------------------------------------------------------------- bookkeeping
    def note(self, text):
        self.log.append((round(self.t, 1), self.phase, text))

    def event(self, k, text=None):
        if k not in self.ev:
            self.ev[k] = round(self.t, 1)
            if text:
                self.note(text)

    def set_phase(self, p):
        if p != self.phase:
            self.phase = p
            self.note("phase " + p)

    def jit(self, name, base):
        """base +-JITTER, drawn once a game from the game seed (reproducible), logged in the notes and the result (jit_vals)"""
        if name not in self.jit_vals:
            v = float(base) * self.rng.uniform(1.0 - JITTER, 1.0 + JITTER)
            self.jit_vals[name] = round(v, 2)
            self.log.append((0.0, "jitter", f"jitter {name}: {base} -> {v:.2f}"))
        return self.jit_vals[name]

    def pace(self):
        """the opening's pace factor of this game (0.75..1.25): the 39-50 s steps of the drop's opening scale with it"""
        return self.jit("opening_pace", 1.0)

    def due(self, key, gap) -> bool:
        return self.t - self.last.get(key, -1e9) >= gap

    def want(self, prio, order, note=None, key=None, gap=0.0, jobs=None, then=None):
        """A candidate order. key/gap: not again within gap s of the last time it was sent; jobs: {unit id: job} recorded when sent;
        then(): called when sent (may return a function called if the engine refuses it). The 2 most urgent candidates are sent."""
        if key is not None and not self.due(key, gap):
            return False
        self.cands.append((prio, len(self.cands), order, note, key, jobs, then))
        return True

    def unit_job(self, prio, uid, job, order, idle, gap=3.0, refresh=None, note=None, then=None):
        """Give unit uid an order for `job` when its job changed, or it stands idle gap s after the last send, or refresh s passed
        (a moving target). The first behaviour of a decision that gives a unit a job owns it for that decision."""
        if uid in self.claimed:
            return False
        self.claimed.add(uid)
        cur = self.job.get(uid)
        if cur is not None and cur[0] == job:
            if not ((refresh is not None and self.t - cur[1] >= refresh) or (idle and self.t - cur[1] >= gap)):
                return False
        return self.want(prio, order, note=note if (cur is None or cur[0] != job) else None, jobs={uid: job}, then=then)

    def ident(self, c, w):
        """(the ladder's latency) what one want is across decisions: its key, else its unit jobs, else the order by ids (rows move)"""
        _, _, o, _, key, jobs, _ = c
        if key is not None:
            return ("k", key)
        if jobs:
            return ("j", tuple(sorted((u, repr(j)) for u, j in jobs.items())))
        f = lambda r: w.ids[r] if 0 <= r < len(w.ids) else r
        return ("o", o.type, tuple(f(u) for u in o.units), f(o.target_row) if o.target_row >= 0 else -1, o.tmpl, o.power,
                round(o.x, 2), round(o.y, 2))

    def slow_layer(self, w):
        """for a family with its own decide(): the slowness (self.slow s) on this decision's candidate orders and on what it sees of the bot;
        call right after self.cands is reset. slow 0 = nothing."""
        if self.slow > 0:
            w.react_filter(self.seen, self.react)
            c = Latent(self, w)
            c.extend(self.cands)
            self.cands = c

    # ---------------------------------------------------------------- one decision
    def __call__(self, obs) -> list:
        if self.tk_pol is not None:          # taken over: the WarRoom bot plays this seat from the live game (bot/takeover.py's way)
            return self.tk_pol.act(obs)
        try:
            out = self.decide(obs)
        except Exception as e:        # a script bug must not end the game: logged, the game goes on
            self.t = obs.header["frame"] / 60.0
            if self.due("err", 5.0):
                self.last["err"] = self.t
                import traceback
                tb = traceback.extract_tb(e.__traceback__)[-1]
                self.note(f"ERROR {e!r} at line {tb.lineno} ({tb.name})"[:220])
            out = []
        if not out:
            return [B.Order(delay_frames=self.delay)]
        out[0].delay_frames = self.delay
        return out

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
            ccs = np.flatnonzero((ent[:, E("relation")] == 0) & (ent[:, E("template")] == CC))
            if not len(ccs):
                return []
            self.home = (float(ent[ccs[0], E("x")]), float(ent[ccs[0], E("y")]))
            self.es = (self.home[1], self.home[0])          # the map's swap: the bot starts at our start mirrored
            self.note(f"start ({self.home[0]:.2f},{self.home[1]:.2f}), spawn {self.spawn}; the bot starts at ({self.es[0]:.2f},{self.es[1]:.2f}); "
                      f"map {float(obs.header.get('map_w', 0)):.0f} x {float(obs.header.get('map_h', 0)):.0f} world units")
        w = World(obs, self.home, self.es)
        if self.react > 0:
            w.react_filter(self.seen, self.react)
        if self.corners is None:
            self.make_corners(w)
        self.cands, self.claimed, self.sweep_taken = [], set(), set()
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
        self.classify(w)
        self.track(w)
        self.load_fly(w)
        self.drone(w)
        self.opening(w)
        if self.phase == "forward":
            self.forward_barracks(w)
            self.md_guard(w)
            self.denial(w)
            self.dozer(w)
            self.chinook_after(w)
        self.humvees(w)
        self.rangers(w)
        self.production(w)
        self.home_mds(w)
        self.ahead_go(w)
        if self.due("money", 15.0):
            self.last["money"] = t
            self.note(f"money {w.money:.0f}; oils {sum(1 for d in w.derricks if w.rel[d] == 0)}; MDs in the enemy base "
                      f"{len(self.fwd_mds(w))}; Rangers {len(w.rangers_all)}; Humvees {len(w.humvees)}")
        self.cands.sort(key=lambda c: (c[0], c[1]))
        cands = self.cands
        if self.latency > 0:          # (the ladder) an order goes out only once the script has wanted it for `latency` s on end
            now, cands = {}, []
            for c in self.cands:
                k = self.ident(c, w)
                first = self.wanted.get(k, (t, t))[0]
                now[k] = (first, t)
                if t - first >= self.latency - 1e-6:
                    cands.append(c)
            for k, v in self.wanted.items():       # a want missing from a decision or two keeps its wait (not lost to a flicker)
                if k not in now and t - v[1] <= self.forget:
                    now[k] = v
            self.wanted = now
        out = []
        for c in cands[:2]:
            prio, _, order, note, key, jobs, then = c
            if self.latency > 0:
                self.wanted.pop(self.ident(c, w), None)         # sent: the same want again waits afresh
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


    # ---------------------------------------------------------------- clearly ahead: attack the base (botfix-1011)
    def ahead_fighters(self, w, rel):
        """units of a side that fight (no Dozers, Chinooks, drones, trucks), outside containers"""
        out = []
        for r in np.flatnonzero((w.rel == rel) & ~w.struct & ~w.inside):
            if not (w.veh[r] or w.inf[r] or w.air[r]) or w.ghost[r]:
                continue
            if any(k in NAMES[w.tm[r]] for k in AHEAD_SKIP):
                continue
            out.append(int(r))
        return out

    def update_ahead(self, w):
        """Clearly ahead = we have AHEAD_MIN_N+ fighters worth AHEAD_MIN_V+ and the most of the bot's army seen in the last AHEAD_WIN_S s is
        at most AHEAD_FOE_FRAC of ours for AHEAD_QUIET_S s (its army destroyed or far smaller; it must have been seen once, so an unscouted
        start is not 'ahead'). Held until its army in view tops 60% of ours."""
        t = w.t
        tpl = B.templates()
        cost = lambda r: float(tpl[int(w.tm[r])][1])
        mine, foes = self.ahead_fighters(w, 0), self.ahead_fighters(w, 2)
        mv, fv = sum(cost(r) for r in mine), sum(cost(r) for r in foes)
        if foes:
            self.ahead_foes_seen = True
        if fv > AHEAD_FOE_FRAC * mv:
            self.ahead_big_t = t                       # its army in view is not small: the clock restarts
        self.ahead_hist = [x for x in self.ahead_hist if t - x[0] < AHEAD_WIN_S] + [(t, fv)]
        peak = max(v for _, v in self.ahead_hist)
        was = self.ahead_now
        if was:
            self.ahead_now = len(mine) >= 3 and fv <= 0.6 * mv
        else:
            self.ahead_now = (self.ahead_foes_seen and t >= AHEAD_MIN_T and len(mine) >= AHEAD_MIN_N and mv >= AHEAD_MIN_V and t - self.ahead_big_t >= AHEAD_QUIET_S)
        if self.ahead_now != was:
            self.event("ahead_on" if self.ahead_now else "ahead_off")
            self.note(f"{'CLEARLY AHEAD: attack the bot base' if self.ahead_now else 'no longer clearly ahead'} (ours {len(mine)} units ${mv:.0f}; "
                      f"its army in view ${fv:.0f}, peak ${peak:.0f})")

    def push_now(self, w) -> bool:
        """send the free fighters at the bot's base now? (a family may add its own reasons to the clearly-ahead rule)"""
        return self.ahead_now

    def ahead_go(self, w, skip=()):
        """clearly ahead: every fighter of ours nothing else holds goes to the bot's nearest building (attack-move; at it, a force-fire),
        none known: along the sweep. Groups of up to 32 an order."""
        if not self.push_now(w):
            return
        rows = [r for r in self.ahead_fighters(w, 0) if w.ids[r] not in self.claimed and w.ids[r] not in skip]
        if not rows:
            return
        c = (float(np.mean([w.x[r] for r in rows])), float(np.mean([w.y[r] for r in rows])))
        cand = [s_ for s_ in w.estruct if w.tm[s_] != DERRICK and self.stale.get(w.ids[s_], -1.0) < w.t]
        safe = [s_ for s_ in cand if not self.unsafe(w, w.p(s_)) and not any(k in NAMES[w.tm[s_]] for k in DEFENCES)]
        b = w.near(safe or cand, c)
        hit, go = {}, {}
        for r in rows:
            uid, me = w.ids[r], w.p(r)
            if b is not None:
                bq = w.p(b)
                if w.ghost[b] and w.idle[r] and w.d(r, bq) < 0.05:
                    self.stale[w.ids[b]] = w.t + 60.0
                if not w.ghost[b] and w.d(r, bq) < 0.10:
                    typ = "force_attack_object" if w.ok("force_attack_object", r, b) else "attack_object"
                    if w.ok(typ, r, b):
                        hit.setdefault(typ, []).append(r)
                        continue
                q = bq
            else:
                q = self.sweep_point(w, r) or self.es
            if w.d(r, q) > 0.015:
                go.setdefault((round(q[0] / 0.02) * 0.02, round(q[1] / 0.02) * 0.02), []).append(r)
            else:
                self.claimed.add(uid)

        def send(part, job, order, note):
            todo = []
            for r in part:
                uid = w.ids[r]
                self.claimed.add(uid)
                cur = self.job.get(uid)
                if cur is None or cur[0] != job or (w.idle[r] and self.t - cur[1] >= 3.0):
                    todo.append(r)
            for i in range(0, len(todo), 32):
                chunk = todo[i:i + 32]
                self.want(7, order(chunk), note if i == 0 else None, jobs={w.ids[r]: job for r in chunk})
        for typ, part in hit.items():
            send(part, ("ahead_hit", w.ids[b], typ), lambda ch, typ=typ: B.Order(typ, ch, target_kind="entity", target_row=b),
                 f"AHEAD: {len(part)} units hit the bot's {short(w.tm[b])} @({w.x[b]:.2f},{w.y[b]:.2f})")
        for q, part in go.items():
            send(part, ("ahead_go", q), lambda ch, q=q: B.Order("attack_move", ch, target_kind="point", x=q[0], y=q[1]),
                 f"AHEAD: {len(part)} units attack-move to ({q[0]:.2f},{q[1]:.2f}) (the bot's base)")

    # ---------------------------------------------------------------- the take-over (the player, 8 Nov)
    def in_enemy_base(self, w) -> list:
        """ours in the bot's half on the ground: units and buildings (inside ones ride with their container); derricks, the SpyDrone and
        the Chinook do not count"""
        return [r for r in np.flatnonzero(w.rel == 0) if w.tm[r] != DERRICK and not w.air[r] and "Drone" not in NAMES[w.tm[r]]
                and w.enemy_half(r)]

    def check_takeover(self, w) -> bool:
        """After the drop: nothing of ours left in the enemy base for 2 s (or the Chinook died before it) -> the WarRoom bot takes over.
        takeover_at (a test flag, for the demo game): the hand-over is forced at that game time, and logged as forced."""
        if self.tk_at is not None and w.t >= self.tk_at:
            return self.handover(w, f"forced at {w.t:.0f} s by the test flag --test-takeover-at (the demo of the hand-over)")
        if self.phase != "forward":
            return False
        if self.in_enemy_base(w):
            self.tk_since = None
            return False
        if self.tk_since is None:
            self.tk_since = w.t
            self.note("nothing of ours left in the enemy base")
        if w.t - self.tk_since >= 2.0:
            return self.handover(w, "cleared from the enemy base: every unit and building there lost (the SpyDrone not counted)")
        return False

    def handover(self, w, why) -> bool:
        from bot.imitate import Policy
        from bot.policy_flags import roll_flags
        try:
            self.tk_pol = Policy(self.tk_model, device="cpu", seed=self.tk_seed, temperature=0.8, map_name=MAP_NAME, plan=None,
                                 **roll_flags(True), units_decode="any", move_bias=1.39)
        except Exception as e:         # no hand-over possible: the script plays on (logged)
            self.tk_model = None
            self.note(f"TAKEOVER FAILED ({e!r}): the script plays on"[:220])
            return False
        self.event("takeover", f"TAKEOVER: {why}; the WarRoom bot {os.path.basename(self.tk_model)} plays our seat from now on")
        self.set_phase("takeover")
        return True

    def classify(self, w):
        """MDs: the 2 of the forward rule are the ones in the enemy base; MDs born at home after the drop ride with the Humvees."""
        for r in w.mds_all:
            uid = w.ids[r]
            if uid in self.push_ids or uid in self.guard_ids:
                continue
            if self.phase == "forward" and uid not in self.loaders:
                if w.enemy_half(r):
                    self.guard_ids.add(uid)
                elif not w.inside[r]:
                    self.push_ids.add(uid)
            elif self.phase == "forward" and uid in self.loaders:
                self.guard_ids.add(uid)

    # ---------------------------------------------------------------- events and kills for the summary
    def track(self, w):
        own_der = [d for d in w.derricks if w.rel[d] == 0]
        for d in own_der:
            side = "enemy" if w.enemy_half(d) else "own"
            self.event(f"{side}_oil1", f"first {side}-side derrick ours @({w.x[d]:.2f},{w.y[d]:.2f})")
        for k in (3, 6):
            if len(own_der) >= k:
                self.event(f"oils{k}", f"holding {len(own_der)} derricks")
        if w.upgrade(CAPTURE_UPG) == 2:
            self.event("capture_upgrade", "capture upgrade done")
        self.bld_seen.update(w.ids[r] for r in w.estruct)
        for r in np.flatnonzero((w.rel == 0) & w.struct):
            uid = w.ids[r]
            if uid in self.bld_seen and uid not in self.captured:
                self.captured.add(uid)
                self.event("captured1")
                self.note(f"captured the bot's {short(w.tm[r])} @({w.x[r]:.2f},{w.y[r]:.2f})")
        seen = {w.ids[r] for r in w.enemy}
        for vid, (tid, kind, txy, tname, deny) in list(self.chase.items()):
            if tid in seen:
                continue
            vr = w.row.get(vid)
            if vr is not None and w.d(vr, txy) < 0.05:
                self.kills[kind] += 1
                self.kills["deny"] += bool(deny)
                self.note(f"{'run over' if kind == 'crush' else 'Humvee kill'}: the {tname} is gone" + (" (a capture stopped)" if deny else ""))
            del self.chase[vid]

    # ---------------------------------------------------------------- the forward corners
    def make_corners(self, w):
        """A: the player's click (placements.json); B: A reflected across the bot base's diagonal through its oil corner (the other side
        corner, facing the oils too); then the player's own forward Barracks spots of his games; C: the entrance corner."""
        bar, ang, drop, src = load_click(self.spawn)
        es = self.es
        oils = [w.p(d) for d in w.derricks if w.enemy_half(d)]
        oc = tuple(float(v) for v in np.mean(oils, 0)) if oils else es
        K = (float(round(oc[0])), float(round(oc[1])))          # the map corner of the bot's oils: (0, 1) in the player's frame
        # B: his own other side corner, from his two newest games (h2112 Barracks (0.365,0.940) 177 deg, drop (0.28,0.93); h2117
        # (0.370,0.937) 176 deg, drop (0.32,0.95)); it is A reflected across the base diagonal x + y = 1 to within 0.01
        cs = [{"name": f"A (the player's click, {src})", "rax": bar, "ang": ang, "drop": drop},
              {"name": "B (his other side corner, h2112 + h2117)", "rax": self.M.p(B_CORNER[0]), "ang": self.M.a(B_CORNER[1]),
               "drop": self.M.p(B_CORNER[2])}]
        for g, x, y, a in HIS_FWD:
            q, aa = self.M.p((x, y)), self.M.a(a)
            u = (math.cos(math.radians(aa)), math.sin(math.radians(aa)))
            cs.append({"name": f"the player's {g} spot", "rax": q, "ang": aa, "drop": (q[0] + 0.055 * u[0], q[1] + 0.055 * u[1]), "fallback": True})
        ent_c = clip01((es[0] + (es[0] - K[0]) * 0.5, es[1] + (es[1] - K[1]) * 0.5), 0.05)
        u = unit((oc[0] - ent_c[0], oc[1] - ent_c[1]))
        cs.append({"name": "C (the entrance corner)", "rax": ent_c, "ang": math.degrees(math.atan2(u[1], u[0])),
                   "drop": (ent_c[0] + 0.055 * u[0], ent_c[1] + 0.055 * u[1]), "fallback": True})
        for c in cs:
            u = (math.cos(math.radians(c["ang"])), math.sin(math.radians(c["ang"])))
            to_es = unit((es[0] - c["drop"][0], es[1] - c["drop"][1]))
            perp = (-to_es[1], to_es[0])
            g0 = (c["drop"][0] + 0.022 * to_es[0], c["drop"][1] + 0.022 * to_es[1])
            c["guard"] = [clip01((g0[0] + s * 0.013 * perp[0], g0[1] + s * 0.013 * perp[1])) for s in (1, -1)]
            c["park"] = clip01((c["rax"][0] - 0.075 * u[0], c["rax"][1] - 0.075 * u[1]))
        k0 = self.rng.choice((0, 1))                 # (botfix-1011) the opening variant: his corner A or B first (both are his own games')
        self.jit_vals["corner0"] = "AB"[k0]
        self.corners, self.corner, self.oil_centre = cs, cs[k0], oc
        self.log.append((0.0, "jitter", f"variant: first drop corner {'AB'[k0]}"))
        self.note(f"forward Barracks {cs[0]['name']}: ({bar[0]:.4f},{bar[1]:.4f}) at {ang:.1f} deg, drop ({drop[0]:.4f},{drop[1]:.4f}); "
                  f"B ({cs[1]['rax'][0]:.4f},{cs[1]['rax'][1]:.4f}) at {cs[1]['ang']:.1f} deg, drop ({cs[1]['drop'][0]:.4f},{cs[1]['drop'][1]:.4f}); "
                  f"the bot's oils around ({oc[0]:.2f},{oc[1]:.2f})")

    def corner_busy(self, w, c):
        """How taken a corner is ("did not find a corner that's free ... It's gonna get countered very easily"): what would
        counter a drop there, seen now or remembered: a defence in reach 10, an armed unit near 2, a building near 1 (its units come);
        Dozers, Chinooks and drones 0."""
        sc, what = 0.0, []
        for r in w.enemy_known:
            if w.tm[r] == DERRICK:
                continue
            dd = min(w.d(r, c["rax"]), w.d(r, c["drop"]))
            nm = NAMES[w.tm[r]]
            if w.struct[r] and w.d(r, c["rax"]) < 0.05:
                sc += 20            # built on: the Barracks cannot stand there (game 5 of the measurement: 7:09 after dropping at one)
                what.append(short(w.tm[r]) + " on the spot")
            elif any(k in nm for k in DEFENCES):
                if dd < w.wu(FB_RANGE + 60):
                    sc += 10
                    what.append(short(w.tm[r]))
            elif dd < 0.10:
                if w.struct[r]:
                    wgt = 2.0 if w.tm[r] in (WF, RAX) else 0.5         # a War Factory or Barracks next door sends its units at once
                elif w.tm[r] in (DOZER, CHINOOK) or "Drone" in nm:
                    wgt = 0.0
                else:
                    wgt = 1.0 if w.inf[r] else 2.0      # the drop's Dozer runs infantry over: a pair of Rangers passing by is no counter
                if wgt:
                    sc += wgt
                    what.append(short(w.tm[r]))
        return sc, what

    def corner_taken(self, w, c):
        """(the player on bat 5, 8 Nov) "if this one, it sees there is a war factory there where it normally wants to build ... it should
        have built into the other corner instead": a building of the bot (any kind, seen now or remembered) on or near the corner's
        Barracks spot (within TAKEN_R) or at its drop point. Returns what stands there, or None."""
        for r in w.estruct:
            if w.ids[r] in self.stale and self.stale[w.ids[r]] > w.t:
                continue
            if w.d(r, c["rax"]) < TAKEN_R or w.d(r, c["drop"]) < TAKEN_R - 0.02:
                return f"{short(w.tm[r])} @({w.x[r]:.2f},{w.y[r]:.2f})"
        return None

    def pick_corner(self, w, when):
        """The two side corners are the drop options ("there are two positions where it can drop"). A corner the bot has
        built on or near is taken for good: the drop goes to the other one and never flips back. Between two free corners: the player's
        own (A) unless what would counter the drop is there (defences, an army) and B is freer; once switched on the approach, only
        back for a clear difference."""
        main = self.corners[:2]
        for i, c in enumerate(main):
            if i not in self.taken:
                what = self.corner_taken(w, c)
                if what:
                    self.taken[i] = what
                    self.note(f"corner {c['name']} is taken: the bot's {what} stands on or near its Barracks spot; never dropping there")
        scores = [self.corner_busy(w, c) for c in main]
        cur = 1 if self.corner is main[1] else 0
        free = [i for i in (0, 1) if i not in self.taken]
        if len(free) == 1:
            k = free[0]
        elif not free:          # both taken (not in the rule): the one with less around it, the Barracks at the nearest legal spot
            k = 0 if scores[0][0] <= scores[1][0] else 1
        elif cur == 0:
            k = 1 if scores[0][0] >= 4 and scores[1][0] < scores[0][0] else 0
        else:
            k = 0 if scores[1][0] >= scores[0][0] + 4 else 1
        if main[k] is not self.corner or when == "take-off":
            self.note(f"drop corner ({when}): {main[k]['name']}; seen at A: {scores[0][1] or 'nothing'} ({scores[0][0]:.0f})"
                      f"{' TAKEN' if 0 in self.taken else ''}; at B: {scores[1][1] or 'nothing'} ({scores[1][0]:.0f}){' TAKEN' if 1 in self.taken else ''}")
        self.corner = main[k]

    # ---------------------------------------------------------------- opening (h1907) and the drone
    def opening(self, w):
        t, M = w.t, self.M
        cc = w.cc[0] if w.cc else None
        if cc is not None and "dozer2" not in self.done:
            self.want(1, B.Order("queue_unit", [cc], tmpl=DOZER), "queue the 2nd Dozer", key="dozer2", gap=1.0,
                      then=lambda: self.done.setdefault("dozer2", t))

        # a Dozer stays with the building it was sent to until that building stands (his two Dozers: PP + SC, Barracks + WF)
        building_of = {"pp": w.pps, "rax": [r for r in w.raxes if not w.enemy_half(r)], "sc": w.scs, "wf": w.wfs}
        tied = {self.done.get("builder_" + k) for k, rows in building_of.items()
                if k in self.done and not any(w.built[r] for r in rows) and t - self.done[k] < 60.0}

        def build(key, tmpl, gate):
            if key in self.done or not gate:
                return
            free = [r for r in w.dozers if not w.busy[r] and w.ids[r] not in self.claimed and w.ids[r] not in tied]
            if not free:
                return
            x, y, a = OPENING[key]
            ang = M.a(a)
            q = self.place(w, tmpl, M.p((x, y)), ang, key)
            dz = min(free, key=lambda r: w.d(r, q))
            uid = w.ids[dz]
            self.claimed.add(uid)

            def sent():
                self.done[key] = self.t
                self.done["builder_" + key] = uid
                self.ev.setdefault("build_" + key, round(self.t, 1))

                def refused():
                    self.done.pop(key, None)
                    self.spots_failed.add((key, round(q[0], 3), round(q[1], 3)))
                    self.note(f"{short(tmpl)}: the game refused ({q[0]:.3f},{q[1]:.3f}); next the nearest legal spot with the same facing")
                return refused
            self.want(1, B.Order("construct", [dz], target_kind="point", x=q[0], y=q[1], tmpl=tmpl, angle=math.radians(ang)),
                      f"{short(tmpl)} @({q[0]:.3f},{q[1]:.3f}) {ang:.0f} deg", key=("build", key), gap=1.5, then=sent)

        build("pp", PP, True)
        if "sci" not in self.done and t >= T_SCI and w.obs.sciences is not None and w.obs.sciences[SCI_DRONE]:
            self.want(1, B.Order("buy_science", [], power=SCI_DRONE), "buy the SpyDrone science", key="sci", gap=2.0,
                      then=lambda: self.done.setdefault("sci", t))
        if cc is not None and "drone_out" not in self.done and t >= T_DRONE and w.power(P_DRONE) >= 0.999:
            q = M.p(DRONE_AT)
            self.want(1, B.Order("power_at_location", [cc], target_kind="point", x=q[0], y=q[1], power=P_DRONE),
                      f"our SpyDrone into the bot's base @({q[0]:.2f},{q[1]:.2f})", key="drone_out", gap=2.0,
                      then=lambda: self.done.setdefault("drone_out", t))
        build("rax", RAX, "pp" in self.done)
        build("sc", SC, any(w.built[r] for r in w.pps))
        build("wf", WF, any(w.built[r] for r in w.scs))
        # the Spy Satellite over our base once the MDs are out (his 0:38-0:41): it shows the bot's stealthed drone to them
        home_mds = [r for r in w.mds if not w.enemy_half(r)]
        if cc is not None and "scan" not in self.done and w.power(P_SAT) >= 0.999 and (len(home_mds) >= 2 or (home_mds and t >= 39.5 * self.pace())):
            q = M.p(SCAN_AT)
            self.want(1, B.Order("power_at_location", [cc], target_kind="point", x=q[0], y=q[1], power=P_SAT),
                      f"Spy Satellite over our base @({q[0]:.2f},{q[1]:.2f}): it shows the bot's drone", key="scan", gap=2.0,
                      then=lambda: (self.done.setdefault("scan", t), self.event("scan")))
        if self.phase == "opening":
            g = M.p(MD_HOME)
            for r in home_mds:          # waiting for the drone where he kept his MDs (guard_position 0:42)
                self.unit_job(3, w.ids[r], ("wait", g), B.Order("guard_position", [r], target_kind="point", x=g[0], y=g[1]), w.idle[r], gap=6.0)
            q = M.p(LOAD_AT)
            if w.chinook is not None and t >= 43.0 * self.pace():         # the Chinook (free with the Supply Center) waits at his load point
                if w.d(w.chinook, q) > 0.02:
                    self.unit_job(2, w.ids[w.chinook], ("to_load", q), B.Order("move", [w.chinook], target_kind="point", x=q[0], y=q[1]),
                                  w.idle[w.chinook], gap=4.0, note="the Chinook to the load point")
            # the Dozer that will fly and the Chinook's Ranger walk to the load point beforehand (his 0:43 and 0:47 moves)
            if any(w.built[r] for r in w.scs) and t >= 39.0 * self.pace():
                builder = self.done.get("builder_wf") if not any(w.built[r] for r in w.wfs) else None
                dz = [r for r in w.dozers if not w.busy[r] and w.ids[r] != builder and w.ids[r] not in tied and w.ids[r] not in self.claimed]
                if dz:
                    d0 = min(dz, key=lambda r: w.d(r, q))
                    if w.d(d0, q) > 0.03:
                        self.unit_job(3, w.ids[d0], ("to_load", q), B.Order("move", [d0], target_kind="point", x=q[0], y=q[1]), w.idle[d0], gap=4.0)
            rgs = [r for r in w.rangers if not w.enemy_half(r) and w.ids[r] not in self.claimed]
            if rgs:
                r1 = min(rgs, key=lambda r: w.d(r, q))
                if w.d(r1, q) > 0.03:
                    self.unit_job(3, w.ids[r1], ("to_load", q), B.Order("move", [r1], target_kind="point", x=q[0], y=q[1]), w.idle[r1], gap=4.0)

    def place(self, w, tmpl, q, ang, key):
        """The player's spot; once the game refused it, the nearest spot the placement test passes with the same facing."""
        if (key, round(q[0], 3), round(q[1], 3)) not in self.spots_failed:
            return q
        r = self.nearest_legal(w, tmpl, q, ang, 0.06, exclude=[(s[1], s[2]) for s in self.spots_failed if s[0] == key])
        return r if r is not None else q

    def nearest_legal(self, w, tmpl, q, ang, rad, step=0.004, exclude=None, excl_r=0.003):
        g = np.arange(-rad, rad + 1e-9, step)
        xs, ys = np.meshgrid(q[0] + g, q[1] + g)
        xs, ys = xs.ravel(), ys.ravel()
        o = np.argsort(np.hypot(xs - q[0], ys - q[1]), kind="stable")
        xs, ys = np.clip(xs[o], 0.01, 0.99), np.clip(ys[o], 0.01, 0.99)
        ok = np.asarray(self.legal(w.obs, tmpl, math.radians(ang), xs, ys), bool)
        for i in np.flatnonzero(ok):
            p = (float(xs[i]), float(ys[i]))
            if not exclude or all(dist(p, e) > excl_r for e in exclude):
                return p
        return None

    def drone(self, w):
        """The bot's SpyDrone over our base: every MD laser-locks it, then shoots it until it is gone ("kill the drone in the
        base and then drop"; "If you can't see the drone anymore, it just leaves")."""
        if self.phase not in ("opening", "load"):
            return
        drones = [r for r in w.edrone if w.d(r, self.home) < 0.35]
        for r in drones:
            if w.ids[r] not in self.drone_seen_ids:
                self.drone_seen_ids.add(w.ids[r])
                self.event("drone_seen")
                self.note(f"the bot's {short(w.tm[r])} seen over our base @({w.x[r]:.2f},{w.y[r]:.2f}), hp {w.hp[r]:.2f}: the MDs lock it")
        if self.drone_seen_ids and not drones:
            self.event("drone_gone", "the drone is gone from view (dead, or hidden again): the Chinook may load")
        if not drones:
            return
        dr = min(drones, key=lambda r: w.hp[r])
        for r in w.mds:
            if w.enemy_half(r):
                continue
            self.lock(0, w, r, dr, ("drone", w.ids[dr]), 1.0, f"laser lock on the {short(w.tm[dr])}")

    def lock(self, prio, w, r, tgt, job, gap, note=None, chase=True) -> bool:
        """An MD on a vehicle: the laser lock first ("laser lock"), then its missiles; only orders the engine allows.
        (8 Nov, the player after bat 6: "it's not laser locking anymore".) Bat 6's replay: of 16 lock orders, the lock ran (the MD's
        laser-guided SECONDARY weapon in use, obs weapon_slot 1) after 3. Causes: (1) locks ordered from up to 300 units, past the
        ability's start range 200 (the MD's SpecialAbilityUpdate: start 200, abort 250, 1 s preparation): the MD walked after a moving
        vehicle and the ability gave up; (2) the obs shows the MD idle during that preparation and between laser shots, so the next
        decision's attack_object (same job, "idle") replaced a running lock with plain missiles, and a lock that had ended was never
        ordered again (same job). Now: the lock only from within LOCK_START (farther: attack, which closes in to 175); no other order
        while the laser weapon is in use or for LOCK_HOLD s after the lock order; a new lock order whenever the last one has ended
        (a lock order on one target that never got the laser going, as some do even within 100 units: plain missiles at it for 6 s,
        then the lock again)."""
        uid, tid = w.ids[r], w.ids[tgt]
        if uid in self.claimed:
            return False
        lk = self.locks.get(uid)                 # (target id, game time of the last lock order, lock orders since the laser last ran)
        if w.wslot[r] == 1:                      # the lock is running: leave the MD alone
            if lk is not None:
                self.locks[uid] = (lk[0], lk[1], 0)
            self.claimed.add(uid)
            return True
        same = lk is not None and lk[0] == tid
        if same and w.t - lk[1] < LOCK_HOLD:     # just ordered: walking in / preparing (the obs shows it idle then)
            self.claimed.add(uid)
            return True
        tries = lk[2] if same else 0
        if (tries < 1 or w.t - lk[1] >= 6.0) and w.can_power(r) and w.d(r, w.p(tgt)) <= w.wu(LOCK_START) \
                and w.ok("power_at_object", r, tgt, P_LASER):
            self.claimed.add(uid)
            n = tries + 1 if tries < 1 else 1
            return self.want(prio, B.Order("power_at_object", [r], target_kind="entity", target_row=tgt, power=P_LASER),
                             note=note if not same else None, jobs={uid: job},
                             then=lambda: self.locks.__setitem__(uid, (tid, self.t, n)))
        # chase=False: an MD that holds a zone never walks after a vehicle past its missiles' reach (9 Nov 16:20 game)
        if w.ok("attack_object", r, tgt) and (chase or w.d(r, w.p(tgt)) <= w.wu(MD_RANGE)):
            return self.unit_job(prio, uid, job, B.Order("attack_object", [r], target_kind="entity", target_row=tgt), w.idle[r], gap=gap)
        return False

    def drone_clear(self, w) -> bool:
        """The load may start: no drone in view over our base, and the Spy Satellite looked (or could not)."""
        if [r for r in w.edrone if w.d(r, self.home) < 0.35]:
            return False
        if "scan" in self.done:
            return w.t - self.done["scan"] >= 2.5
        return w.t >= 47.0 * self.pace() or not w.cc

    # ---------------------------------------------------------------- load, sells, flight, drop
    def load_fly(self, w):
        t, M = w.t, self.M
        ch = w.chinook
        if self.phase in ("load", "fly"):
            for k in self.loaders:
                self.claimed.add(k)
        if ch is None:
            if self.phase in ("load", "fly"):
                self.note("the Chinook is lost")
                self.event("drop")
                self.set_phase("forward")
            return
        chid = w.ids[ch]
        inside_n = int(w.contained[ch])
        if self.phase == "opening":
            mds = [r for r in w.mds if not w.enemy_half(r)]
            rgs = [r for r in w.rangers if not w.enemy_half(r)]
            builder = self.done.get("builder_wf") if not any(w.built[r] for r in w.wfs) else None
            dz = [r for r in w.dozers if not w.busy[r] and w.ids[r] != builder]
            if len(mds) >= 2 and rgs and dz and self.drone_clear(w):
                q = M.p(LOAD_AT)
                grp = [min(dz, key=lambda r: w.d(r, q))] + sorted(mds, key=lambda r: w.d(r, q))[:2] + [min(rgs, key=lambda r: w.d(r, q))]
                loaders = [w.ids[r] for r in grp]
                for k in loaders:
                    self.claimed.add(k)

                def sent():
                    self.loaders = loaders
                    self.set_phase("load")
                    self.event("load_start")
                self.want(0, B.Order("enter", grp, target_kind="entity", target_row=ch), "Dozer + 2 MDs + 1 Ranger board the Chinook",
                          key="enter", gap=3.0, jobs={k: ("board", chid) for k in loaders}, then=sent)
            return
        if self.phase == "load":
            self.claimed.add(chid)
            outside = [w.row[k] for k in self.loaders if k in w.row and not w.inside[w.row[k]]]
            if outside:
                self.want(0, B.Order("enter", outside, target_kind="entity", target_row=ch), None, key="enter", gap=3.0)
            self.sells(w)
            alive = [k for k in self.loaders if k in w.row]
            if inside_n >= max(1, len(alive)):
                self.event("loaded", f"loaded {inside_n}: the Chinook leaves")
                self.pick_corner(w, "take-off")
                self.set_phase("fly")
            return
        if self.phase == "fly":
            self.claimed.add(chid)
            self.sells(w)
            c = self.corner
            if "evac" not in self.done and w.d(ch, c["drop"]) < 0.30 and self.due("corner_recheck", 1.0):
                self.last["corner_recheck"] = t
                self.pick_corner(w, "on approach")
                c = self.corner
            tgt = c["drop"]
            arrived = w.d(ch, tgt) <= 0.018 or (w.idle[ch] and w.d(ch, tgt) <= 0.04)
            if "evac" not in self.done and not arrived:
                self.claimed.discard(chid)
                self.unit_job(0, chid, ("fly", tgt), B.Order("move", [ch], target_kind="point", x=tgt[0], y=tgt[1]), w.idle[ch], gap=2.0,
                              note=f"the Chinook flies to the drop @({tgt[0]:.4f},{tgt[1]:.4f})")
            elif inside_n > 0:
                self.want(0, B.Order("evacuate", [ch]), f"evacuate @({w.x[ch]:.3f},{w.y[ch]:.3f})" if "evac" not in self.done else None,
                          key="evac", gap=1.0, then=lambda: self.done.setdefault("evac", t))
            else:
                self.event("drop", f"dropped @({w.x[ch]:.3f},{w.y[ch]:.3f}), in front of the forward Barracks site")
                self.loaders_dropped = list(self.loaders)
                self.set_phase("forward")

    def sells(self, w):
        """his sells (0:50-0:56, right after the load order): the Supply Center and the Command Center, once the scan is done"""
        if "scan" not in self.done and w.t < 50.0 * self.pace():
            return
        for key, rows in (("sell_sc", w.scs), ("sell_cc", w.cc)):
            if rows and key not in self.done:
                self.want(1, B.Order("sell", [rows[0]]), f"sell the {short(w.tm[rows[0]])}", key=key, gap=2.0,
                          then=lambda k=key: self.done.setdefault(k, self.t))
                return

    def chinook_after(self, w):
        ch = w.chinook
        if ch is None:
            return
        q = self.corner["park"]
        threat = [r for r in w.eveh + w.emd if w.d(r, w.p(ch)) < w.wu(LASER_RANGE + 40) and w.tm[r] != DOZER]
        if threat:
            far = unit((w.x[ch] - w.x[threat[0]], w.y[ch] - w.y[threat[0]]))
            q = clip01((w.x[ch] + 0.12 * far[0], w.y[ch] + 0.12 * far[1]))
        if w.d(ch, q) > 0.03:
            self.unit_job(6, w.ids[ch], ("park", (round(q[0], 2), round(q[1], 2))), B.Order("move", [ch], target_kind="point", x=q[0], y=q[1]),
                          w.idle[ch], gap=5.0)

    # ---------------------------------------------------------------- the forward Barracks
    def fwd_rax(self, w):
        if self.fwd_rax_id is not None and self.fwd_rax_id in w.row:
            return w.row[self.fwd_rax_id]
        cand = [r for r in w.raxes if w.enemy_half(r)]
        if not cand:
            self.fwd_rax_id = None
            return None
        r = min(cand, key=lambda k: w.d(k, self.corner["rax"]))
        self.fwd_rax_id = w.ids[r]
        return r

    def fwd_dozer(self, w):
        dz = [r for r in w.dozers if w.enemy_half(r)]
        return min(dz, key=lambda r: w.d(r, self.corner["rax"])) if dz else None

    def next_spot(self, w):
        """The player's fallback chain: his exact spot; the nearest legal spot keeping his facing; the other side corner (exact, then
        nearest legal); his own spots of his games; the entrance corner."""
        excl = [(s[1], s[2]) for s in self.spots_failed if s[0] == "fwd"]
        dz = self.fwd_dozer(w)
        taken = [self.corners[i] for i in self.taken]
        rest = [c for c in self.corners if c is not self.corner and not any(c is k for k in taken)]   # never a corner the bot built on
        if dz is not None:          # the next corner is the one nearest the Dozer, never a walk across the bot's base
            rest.sort(key=lambda c: w.d(dz, c["rax"]))
        for c in [self.corner] + rest:
            exact = (round(c["rax"][0], 4), round(c["rax"][1], 4))
            if ("fwd", exact[0], exact[1]) not in self.spots_failed:
                return c, exact, "exact"
            q = self.nearest_legal(w, RAX, c["rax"], c["ang"], 0.06, exclude=excl)
            if q is not None:
                return c, (round(q[0], 4), round(q[1], 4)), "nearest legal spot, same facing"
        return None

    def forward_barracks(self, w):
        t = w.t
        fr = self.fwd_rax(w)
        dz = self.fwd_dozer(w)
        if fr is not None:
            if w.built[fr]:
                self.event("fwd_rax_done", f"forward Barracks finished @({w.x[fr]:.4f},{w.y[fr]:.4f})")
                return
            self.event("fwd_rax_placed", f"forward Barracks placed @({w.x[fr]:.4f},{w.y[fr]:.4f})")
            # (the player, h1901) an unfinished Barracks a vehicle is killing: cancel it (money back), build again once it is clear
            if w.hp[fr] < 0.35 and [r for r in w.eveh if w.d(r, w.p(fr)) < 0.08 and w.tm[r] != DOZER]:
                self.want(1, B.Order("cancel_construct", [], target_kind="entity", target_row=fr),
                          "the unfinished forward Barracks is being killed by a vehicle: cancel it (money back), rebuild when clear",
                          key="fwd_cancel", gap=5.0, then=lambda: self.done.pop("fwd_sent", None))
                return
            th = self.dozer_threats(w, dz) if dz is not None else []
            if dz is not None and w.busy[dz] and not th:
                self.claimed.add(w.ids[dz])         # building it: it stays on it (his Barracks stands ~15 s after the drop)
            elif dz is not None and not w.busy[dz] and not w.has_builder[fr] and not th and w.ok("resume_construction", dz, fr):
                self.unit_job(2, w.ids[dz], ("resume", w.ids[fr]), B.Order("resume_construction", [dz], target_kind="entity", target_row=fr),
                              w.idle[dz], gap=2.0, note="the Dozer goes back to building the forward Barracks")
            return
        if dz is None or w.busy[dz] or w.ids[dz] in self.claimed:
            return
        if self.dozer_threats(w, dz):
            return          # the Dozer first runs over what threatens the dropped MDs (the player in h1855), then builds
        if "fwd_sent" in self.done:
            if t - self.done["fwd_sent"] < 3.0:
                return
            c, q, how = self.fwd_try           # sent 3 s ago, the Dozer stands, no Barracks: the game refused the spot
            self.spots_failed.add(("fwd", q[0], q[1]))
            self.note(f"forward Barracks: nothing at ({q[0]:.4f},{q[1]:.4f}) ({how}) 3 s after the order: next spot")
            self.done.pop("fwd_sent", None)
        nx = self.next_spot(w)
        if nx is None:
            if self.due("fwd_none", 20.0):
                self.last["fwd_none"] = t
                self.note("forward Barracks: no legal spot in any corner")
            return
        c, q, how = nx
        if c is not self.corner:
            self.note(f"forward Barracks: {self.corner['name']} has no spot left: {c['name']}")
            self.corner = c
        a = c["ang"]
        self.claimed.add(w.ids[dz])

        def sent():
            self.done["fwd_sent"] = self.t
            self.fwd_try = (c, q, how)
            self.event("fwd_rax_order")

            def refused():
                self.spots_failed.add(("fwd", q[0], q[1]))
                self.done.pop("fwd_sent", None)
                self.note(f"forward Barracks: the game refused ({q[0]:.4f},{q[1]:.4f}) ({how}): next spot")
            return refused
        self.want(2, B.Order("construct", [dz], target_kind="point", x=q[0], y=q[1], tmpl=RAX, angle=math.radians(a)),
                  f"forward Barracks @({q[0]:.4f},{q[1]:.4f}) at {a:.1f} deg ({c['name']}, {how})", key="fwd_build", gap=1.0, then=sent)

    # ---------------------------------------------------------------- the 2 MDs in the enemy base
    def fwd_mds(self, w):
        """The 2 MDs of the rule ("It's the one in the enemy base. There should always be 2 MDs in the enemy base from the
        barracks"): MDs in the enemy base, never the Humvees' MDs."""
        return [r for r in w.mds_all if w.ids[r] not in self.push_ids and w.enemy_half(r) and (self.phase == "forward" or not w.inside[r])]

    def md_guard(self, w):
        """The 2 MDs stand in front of the Barracks toward the bot's base (never boxed in behind it) and laser-lock any vehicle that comes
        at the Barracks ("if any vehicle approaches the barracks is useless"); with nothing to lock they shoot the bot's buildings in reach."""
        fr = self.fwd_rax(w)
        bar = w.p(fr) if fr is not None else self.corner["rax"]
        mds = sorted([r for r in self.fwd_mds(w) if not w.inside[r]], key=lambda k: w.ids[k])
        spots = self.corner["guard"]
        for i, r in enumerate(mds):
            uid = w.ids[r]
            if uid in self.claimed:
                continue
            if w.wslot[r] == 1:          # its laser lock is running (see lock()): no other order may cut it
                self.claimed.add(uid)
                continue
            me = w.p(r)
            guard = i < 2 and not self.ahead_now           # the 2 oldest guard the Barracks; the rest (made once the oils are ours) attack, as his x10 MDs did
            veh = [v for v in w.eveh if (w.d(v, bar) < 0.20 or w.d(v, me) < w.wu(LASER_RANGE)) and "Drone" not in NAMES[w.tm[v]]
                   and w.ok("attack_object", r, v)]
            tgt = w.near(veh, me)
            if tgt is not None:
                self.lock(1, w, r, tgt, ("lock", w.ids[tgt]), 1.5, f"MD laser lock on the {short(w.tm[tgt])} @({w.x[tgt]:.2f},{w.y[tgt]:.2f})")
                continue
            foe = w.near([f for f in w.einf if w.ok("attack_object", r, f)], me, w.wu(MD_RANGE))
            if foe is not None:         # infantry on them and no vehicle to lock: they shoot back where they stand
                self.unit_job(4, uid, ("fight", w.ids[foe]), B.Order("attack_object", [r], target_kind="entity", target_row=foe), w.idle[r], gap=2.0)
                continue
            if not guard and self.hit_building(6, w, r, "MDs"):
                continue
            g = spots[i % len(spots)]
            if w.d(r, g) > 0.03:
                self.unit_job(5, uid, ("guard", g), B.Order("move", [r], target_kind="point", x=g[0], y=g[1]), w.idle[r], gap=4.0)
                continue
            b = w.near([s for s in w.estruct if not w.ghost[s] and w.ok("attack_object", r, s)], me, w.wu(MD_RANGE))
            if b is not None:
                self.unit_job(7, uid, ("hit", w.ids[b]), B.Order("attack_object", [r], target_kind="entity", target_row=b), w.idle[r], gap=3.0)
            else:
                self.claimed.add(uid)

    def hit_building(self, prio, w, r, who) -> bool:
        """The nearest bot building we know of (seen now or remembered; never one a Patriot or a Fire Base covers): attack it when in
        view, else drive / walk to where it was. With none known, sweep the map for the last ones (the game ends only when every
        building of the bot is gone)."""
        uid, me = w.ids[r], w.p(r)
        if uid in self.claimed:
            return True
        cand = [s for s in w.estruct if not self.unsafe(w, w.p(s)) and not any(k in NAMES[w.tm[s]] for k in DEFENCES)
                and self.stale.get(w.ids[s], -1.0) < w.t]
        b = w.near(cand, me)
        if b is not None:
            bq = w.p(b)
            if w.ghost[b] and w.idle[r] and w.d(r, bq) < 0.05:
                # standing at a remembered building that is not there to see (gone unseen): forget it for a minute, take the next
                self.stale[w.ids[b]] = w.t + 60.0
                return self.hit_building(prio, w, r, who)
            if not w.ghost[b] and w.ok("attack_object", r, b):
                self.unit_job(prio, uid, ("hitb", w.ids[b]), B.Order("attack_object", [r], target_kind="entity", target_row=b), w.idle[r],
                              gap=2.0, note=f"{short(w.tm[r])}: hits the bot's {short(w.tm[b])} @({bq[0]:.2f},{bq[1]:.2f}) ({who})")
            else:
                self.unit_job(prio, uid, ("tob", w.ids[b]), B.Order("attack_move", [r], target_kind="point", x=bq[0], y=bq[1]), w.idle[r], gap=3.0)
            return True
        q = self.sweep_point(w, r)
        if q is None:
            return False
        self.unit_job(prio + 1, uid, ("sweep", q), B.Order("attack_move", [r], target_kind="point", x=q[0], y=q[1]), w.idle[r], gap=3.0,
                      note=f"{short(w.tm[r])}: no bot building known, sweeps to ({q[0]:.2f},{q[1]:.2f})")
        return True

    SWEEP = [(0.1 + 0.16 * i, 0.1 + 0.16 * j) for i in range(6) for j in range(6)]

    def sweep_point(self, w, r):
        """The nearest grid point none of our units has stood near for 60 s (one per searcher per decision)."""
        t = w.t
        free = [q for q in self.SWEEP if t - self.seen_pts.get(q, -1e9) > 60.0 and q not in self.sweep_taken]
        if not free:
            return None
        q = min(free, key=lambda q: w.d(r, q))
        self.sweep_taken.add(q)
        return q

    # ---------------------------------------------------------------- oil denial, the Dozer, the Humvees
    def thieves(self, w):
        """enemy infantry at a derrick we hold, take, or that is still neutral (a capture takes 25 s: 3 s unpack + 20 + 2, Object INI)"""
        ours = set(self.der_of)
        g = [d for d in w.derricks if w.rel[d] != 2 or w.ids[d] in ours]
        return [r for r in w.einf if any(w.d(r, w.p(d)) < 0.05 for d in g)]

    def unsafe(self, w, q):
        """a point a Patriot reaches, or in a Fire Base's range but outside its minimum range"""
        if any(w.d(r, q) < w.wu(PATRIOT_RANGE + 60) for r in w.pats):
            return True
        return any(w.wu(FB_MIN) < w.d(r, q) < w.wu(FB_RANGE + 30) for r in w.fbs)

    def crush(self, prio, w, v, tgt, why, deny=False):
        """Run infantry over (Dozer and Humvee: CrusherLevel 2, infantry CrushableLevel 0): drive onto it, again every 0.4 s as it moves."""
        uid = w.ids[v]
        if uid in self.claimed:
            return False
        txy = w.p(tgt)
        self.chase[uid] = (w.ids[tgt], "crush" if w.tm[v] == DOZER else "humvee", txy, short(w.tm[tgt]), deny)
        self.chase_t.setdefault((uid, w.ids[tgt]), self.t)
        if w.idle[v] and w.d(v, txy) < 0.012 and w.ok("attack_object", v, tgt):
            # on top of it and it is not crushed (measurement: Humvees stood 2-5 s on a Ranger they could not run over): shoot it
            return self.unit_job(prio, uid, ("shoot", w.ids[tgt]), B.Order("attack_object", [v], target_kind="entity", target_row=tgt), w.idle[v],
                                 gap=1.0)
        return self.unit_job(prio, uid, ("crush", w.ids[tgt]), B.Order("move", [v], target_kind="point", x=txy[0], y=txy[1]), w.idle[v],
                             gap=0.4, refresh=0.4, note=f"{short(w.tm[v])} runs over the {short(w.tm[tgt])} @({txy[0]:.2f},{txy[1]:.2f}) ({why})")

    def denial(self, w):
        """("It's not killing the rangers that are capturing the oils, even if it had a Humvee. So that should not be allowed.")
        Each enemy infantry at a derrick we hold, take, or that is still neutral gets the nearest vehicle at once (an MD next to it first:
        it would kill the vehicle)."""
        th = self.thieves(w)
        if not th:
            return
        fr = self.fwd_rax(w)
        tied = self.fwd_dozer(w) if (fr is None or not w.built[fr]) else None      # the Dozer stays with the forward Barracks until it stands
        vehicles = [r for r in w.humvees + w.dozers if w.ids[r] not in self.claimed and (w.enemy_half(r) or not w.busy[r])
                    and not (w.tm[r] == HUMVEE and self.humvee_waiting(w, r)) and r != tied]
        for tgt in sorted(th, key=lambda r: min(w.d(r, w.p(d)) for d in w.derricks)):
            if not vehicles:
                break
            v = min(vehicles, key=lambda r: w.d(r, w.p(tgt)))
            if w.d(v, w.p(tgt)) > 0.45 or self.unsafe(w, w.p(tgt)):
                continue
            mdn = w.near([m for m in w.emd if m != tgt], w.p(tgt), 0.06)
            if self.crush(2, w, v, mdn if mdn is not None else tgt,
                          "the MD covering a capture: MDs first" if mdn is not None else "it is taking an oil", deny=True):
                self.event("first_denial")
            vehicles.remove(v)

    def dozer_threats(self, w, dz):
        """Before the forward Barracks stands: enemy infantry right on the Dozer or our dropped MDs (MDs first), a detour of a second or
        two, then back to building (game 1: chasing Rangers 0.1 away cost the Barracks 40 s); a chase that has not crushed in 6 s ends."""
        pts = [w.p(dz)] + [w.p(r) for r in self.fwd_mds(w) if not w.inside[r]]
        did = w.ids[dz]
        th = [r for r in w.einf if min(w.d(r, q) for q in pts) < 0.045 and not self.unsafe(w, w.p(r))
              and self.t - self.chase_t.get((did, w.ids[r]), self.t) < 6.0]
        return sorted(th, key=lambda r: (w.tm[r] != MD, min(w.d(r, q) for q in pts)))

    def dozer(self, w):
        """ "the dozer should try to run over any rangers and any missile defenders it sees. Priority should be to run over
        missile defenders mostly ... and then ... any rangers". Before the Barracks stands it leaves the site only for infantry that
        threatens the dropped MDs."""
        dz = self.fwd_dozer(w)
        if dz is None or w.ids[dz] in self.claimed:
            return
        uid = w.ids[dz]
        fr = self.fwd_rax(w)
        th = self.dozer_threats(w, dz)
        if fr is None or not w.built[fr]:
            if th:
                self.crush(2, w, dz, th[0], "it threatens our MDs: MDs first, then Rangers")
            return
        centre = w.p(fr)
        me = w.p(dz)
        reach = [r for r in w.einf if (w.d(r, centre) < 0.30 or w.d(r, self.oil_centre) < 0.15 or w.d(r, me) < 0.15) and not self.unsafe(w, w.p(r))]
        tgt = w.near([r for r in reach if w.tm[r] == MD], me) or w.near([r for r in reach if w.tm[r] == RANGER], me) or w.near(reach, me)
        if tgt is not None:
            self.crush(3, w, dz, tgt, "MDs first, then Rangers")
            return
        g = (centre[0] + 0.25 * (self.oil_centre[0] - centre[0]), centre[1] + 0.25 * (self.oil_centre[1] - centre[1]))
        if w.d(dz, g) > 0.04:     # nothing to run over: wait by the MDs, on the oils' side of the Barracks
            self.unit_job(8, uid, ("wait", (round(g[0], 2), round(g[1], 2))), B.Order("move", [dz], target_kind="point", x=g[0], y=g[1]),
                          w.idle[dz], gap=6.0)
        else:
            self.claimed.add(uid)

    def humvee_waiting(self, w, h) -> bool:
        """a Humvee at home waiting for its 2 MDs (the first one goes at once, as his ~1:00 Humvee did)"""
        uid = w.ids[h]
        if w.enemy_half(h) or int(w.contained[h]) >= 2 or self.done.get(("hum_go", uid)):
            return False
        first = self.done.setdefault("first_humvee", uid)
        born = self.done.setdefault(("hum_born", uid), w.t)
        if uid == first or w.t - born > 25.0:
            self.done[("hum_go", uid)] = True
            return False
        return True

    def humvees(self, w):
        """ "The Humvee should go and kill any missile defenders, also priority again, missile defenders, and rangers ... if
        there is a defense, it parks next to the defense ... the firebase ... If it's any other defense like a Patriot, you just go back.
        When you instantly see it in your view, you just drive back." Never idle ("the Humvee is not doing anything" is the worst)."""
        pmd = [r for r in w.mds if w.ids[r] in self.push_ids and not w.enemy_half(r) and w.ids[r] not in self.claimed]
        for h in w.humvees:
            uid = w.ids[h]
            if uid in self.claimed:
                continue
            me = w.p(h)
            if self.humvee_waiting(w, h):       # "Humvees loaded up with missile defenders": 2 push MDs board at home
                if pmd:
                    grp = pmd[:2 - int(w.contained[h])]
                    pmd = [r for r in pmd if r not in grp]
                    for r in grp:
                        self.claimed.add(w.ids[r])
                    self.want(4, B.Order("enter", grp, target_kind="entity", target_row=h), f"{len(grp)} MD board a Humvee", key=("hload", uid), gap=3.0)
                self.claimed.add(uid)
                continue
            pat = w.near(w.pats, me, w.wu(PATRIOT_RANGE + 140))
            if pat is not None:
                far = unit((me[0] - w.x[pat], me[1] - w.y[pat]))
                q = clip01((w.x[pat] + far[0] * w.wu(PATRIOT_RANGE + 200), w.y[pat] + far[1] * w.wu(PATRIOT_RANGE + 200)))
                self.unit_job(1, uid, ("back", w.ids[pat]), B.Order("move", [h], target_kind="point", x=q[0], y=q[1]), w.idle[h], gap=1.0,
                              note=f"Humvee sees a Patriot @({w.x[pat]:.2f},{w.y[pat]:.2f}): drives back out of its reach")
                continue
            hunt = [r for r in w.einf if w.d(r, me) < 0.35 and not self.unsafe(w, w.p(r))]
            tgt = w.near([r for r in hunt if w.tm[r] == MD], me) or w.near([r for r in hunt if w.tm[r] == RANGER], me) or w.near(hunt, me)
            if tgt is not None:
                self.crush(2, w, h, tgt, "MDs first, then Rangers")
                continue
            fb = w.near(w.fbs, me, 0.40)
            if fb is not None:
                fq = w.p(fb)
                if w.d(h, fq) > w.wu(FB_MIN - 12) or w.ghost[fb] or not w.ok("attack_object", h, fb):
                    v = unit((me[0] - fq[0], me[1] - fq[1]))
                    q = (fq[0] + v[0] * w.wu(FB_MIN - 22), fq[1] + v[1] * w.wu(FB_MIN - 22))
                    self.unit_job(2, uid, ("park", w.ids[fb]), B.Order("move", [h], target_kind="point", x=q[0], y=q[1]), w.idle[h], gap=1.0,
                                  refresh=2.0, note=f"Humvee parks next to the Fire Base @({fq[0]:.2f},{fq[1]:.2f}), inside its minimum range")
                else:
                    self.unit_job(2, uid, ("fb", w.ids[fb]), B.Order("attack_object", [h], target_kind="entity", target_row=fb), w.idle[h],
                                  gap=1.5, note="Humvee next to the Fire Base: attacks it")
                continue
            veh = [r for r in w.eveh if w.d(r, me) < 0.35 and not w.air[r] and not self.unsafe(w, w.p(r)) and w.ok("attack_object", h, r)]
            tgt = w.near([r for r in veh if w.tm[r] == DOZER], me) or w.near([r for r in veh if w.tm[r] == HUMVEE], me) or w.near(veh, me)
            if tgt is not None:
                self.chase[uid] = (w.ids[tgt], "humvee", w.p(tgt), short(w.tm[tgt]), False)
                self.unit_job(3, uid, ("atk", w.ids[tgt]), B.Order("attack_object", [h], target_kind="entity", target_row=tgt), w.idle[h], gap=1.5,
                              note=f"Humvee attacks the {short(w.tm[tgt])} @({w.x[tgt]:.2f},{w.y[tgt]:.2f})")
                continue
            # nothing to hunt: the bot's buildings (game 1: the old "only near its oils" rule sent them back and forth for 6 minutes)
            if self.hit_building(6, w, h, "nothing to hunt"):
                continue
            goal = self.oil_centre
            self.unit_job(8, uid, ("roam", (round(goal[0], 2), round(goal[1], 2))),
                          B.Order("attack_move", [h], target_kind="point", x=goal[0], y=goal[1]), w.idle[h], gap=2.0)

    def home_mds(self, w):
        """the Humvees' MDs wait by the War Factory for their Humvee"""
        if self.phase != "forward":
            return
        wf = [r for r in w.wfs if w.built[r]]
        if not wf:
            return
        g = (w.x[wf[0]] + 0.5 * (self.home[0] - w.x[wf[0]]), w.y[wf[0]] + 0.5 * (self.home[1] - w.y[wf[0]]))
        for r in w.mds:
            uid = w.ids[r]
            if uid in self.push_ids and not w.enemy_half(r) and w.d(r, g) > 0.04:
                self.unit_job(8, uid, ("pmd", (round(g[0], 2), round(g[1], 2))), B.Order("move", [r], target_kind="point", x=g[0], y=g[1]),
                              w.idle[r], gap=6.0)

    # ---------------------------------------------------------------- Rangers: one per derrick, then the buildings
    def rangers(self, w):
        t = w.t
        alive = {w.ids[r] for r in w.rangers_all}
        cap_ready = w.upgrade(CAPTURE_UPG) == 2
        reserve = None
        if self.phase == "opening":             # the Ranger nearest the load point is the Chinook's
            home = [r for r in w.rangers if not w.enemy_half(r)]
            if home:
                reserve = w.ids[min(home, key=lambda r: w.d(r, self.M.p(LOAD_AT)))]
        free_rg = [r for r in w.rangers if w.ids[r] not in self.claimed and w.ids[r] != reserve]
        for did, rid in list(self.der_of.items()):
            dr = w.row.get(did)
            if rid not in alive or dr is None or w.rel[dr] == 0:
                del self.der_of[did]
        taken = set(self.der_of.values())
        todo = [d for d in w.derricks if w.rel[d] != 0 and w.ids[d] not in self.der_of and not self.unsafe(w, w.p(d))]
        # the nearest free Ranger to each derrick, closest pairs first: one Ranger per derrick, spread over the oils
        pairs = sorted(((w.d(r, w.p(d)), d, r) for d in todo for r in free_rg
                        if w.enemy_half(r) == w.enemy_half(d) or w.d(r, w.p(d)) < 0.30), key=lambda p: p[0])
        for _, d, r in pairs:
            if w.ids[d] in self.der_of or w.ids[r] in taken:
                continue
            self.der_of[w.ids[d]] = w.ids[r]
            taken.add(w.ids[r])
            self.note(f"a Ranger takes the derrick @({w.x[d]:.2f},{w.y[d]:.2f}) ({'enemy' if w.enemy_half(d) else 'own'} side): one Ranger per derrick")
        rg_der = {v: k for k, v in self.der_of.items()}
        all_oils = not [d for d in w.derricks if w.rel[d] != 0 and w.ids[d] not in self.der_of]
        ebuild = [s for s in w.estruct if w.capturable(s) and not self.unsafe(w, w.p(s))]
        on_bld = {}
        for r in free_rg:
            uid = w.ids[r]
            me = w.p(r)
            cap = self.cap_sent.get(uid)
            if cap is not None and cap[0] in w.row and w.rel[w.row[cap[0]]] != 0:
                # capturing: unpack 3 s + 20 s + pack 2 s (Object INI); the engine shows the Ranger idle while it works (game 1: every
                # re-order broke a capture, no building was ever taken). Left alone 30 s once there; re-sent if it never got there.
                tq = w.p(w.row[cap[0]])
                there = w.d(r, tq) < (0.04 if w.tm[w.row[cap[0]]] == DERRICK else 0.075)
                age = t - cap[1]
                if age < 30.0 and (there or not w.idle[r] or age < 4.0):
                    self.claimed.add(uid)
                    on_bld[cap[0]] = on_bld.get(cap[0], 0) + 1
                    continue
            did = rg_der.get(uid)
            rad = 0.05 if did is not None else 0.09
            foe = w.near([f for f in w.einf if w.d(f, me) < rad and w.ok("attack_object", r, f)], me)
            if foe is not None:
                self.unit_job(4, uid, ("fight", w.ids[foe]), B.Order("attack_object", [r], target_kind="entity", target_row=foe), w.idle[r], gap=1.5)
                continue
            if did is not None:
                d = w.row[did]
                dq = w.p(d)
                rival = w.near([f for f in w.einf if w.d(f, dq) < 0.05 and w.ok("attack_object", r, f)], dq)
                if rival is not None:
                    self.unit_job(4, uid, ("fight", w.ids[rival]), B.Order("attack_object", [r], target_kind="entity", target_row=rival),
                                  w.idle[r], gap=1.5)
                elif cap_ready and w.can_power(r) and w.d(r, dq) < 0.10 and w.ok("power_at_object", r, d, P_CAPTURE):
                    self.unit_job(4, uid, ("cap", did), B.Order("power_at_object", [r], target_kind="entity", target_row=d, power=P_CAPTURE),
                                  w.idle[r], gap=3.0, note=f"capture the derrick @({dq[0]:.2f},{dq[1]:.2f})",
                                  then=lambda u=uid, k=did: self.cap_sent.__setitem__(u, (k, self.t)))
                elif w.d(r, dq) > 0.035:
                    tow = unit((w.x[r] - dq[0], w.y[r] - dq[1]))
                    q = (dq[0] + 0.022 * tow[0], dq[1] + 0.022 * tow[1])
                    self.unit_job(6, uid, ("go", did), B.Order("attack_move", [r], target_kind="point", x=q[0], y=q[1]), w.idle[r], gap=4.0)
                else:
                    self.claimed.add(uid)
                continue
            if all_oils and cap_ready and ebuild:         # spare Rangers: the bot's buildings, at most 2 on each (his 2:20-3:17 captures)
                b = next((s for s in sorted(ebuild, key=lambda s: w.d(s, me)) if on_bld.get(w.ids[s], 0) < 2), None)
                if b is not None:
                    on_bld[w.ids[b]] = on_bld.get(w.ids[b], 0) + 1
                    bq = w.p(b)
                    if not w.ghost[b] and w.can_power(r) and w.d(r, bq) < 0.25 and w.ok("power_at_object", r, b, P_CAPTURE):
                        self.unit_job(5, uid, ("capb", w.ids[b]), B.Order("power_at_object", [r], target_kind="entity", target_row=b, power=P_CAPTURE),
                                      w.idle[r], gap=3.0, note=f"capture the bot's {short(w.tm[b])} @({bq[0]:.2f},{bq[1]:.2f})",
                                      then=lambda u=uid, k=w.ids[b]: self.cap_sent.__setitem__(u, (k, self.t)))
                    elif w.d(r, bq) > 0.075:
                        self.unit_job(7, uid, ("gob", w.ids[b]), B.Order("attack_move", [r], target_kind="point", x=bq[0], y=bq[1]), w.idle[r], gap=5.0)
                    else:
                        self.claimed.add(uid)       # at it, its capture power recharging (15 s): it waits there
                    continue
            # nothing to take: stand guard by the bot's oils (between them and its base); at home only until our 3 oils are ours
            home_oils_ours = all(w.rel[d] == 0 for d in w.derricks if not w.enemy_half(d))
            if self.ahead_now:
                continue                                  # clearly ahead: not standing guard; ahead_go sends it at the bot's base
            if w.enemy_half(r) or (home_oils_ours and self.phase == "forward"):
                oc = self.oil_centre
                q = (oc[0] + 0.30 * (self.es[0] - oc[0]), oc[1] + 0.30 * (self.es[1] - oc[1]))
            else:
                mine = [w.p(d) for d in w.derricks if not w.enemy_half(d)]
                q = tuple(float(v) for v in np.mean(mine, 0)) if mine else self.home
            if w.d(r, q) > 0.05:
                self.unit_job(8, uid, ("stand", (round(q[0], 2), round(q[1], 2))), B.Order("attack_move", [r], target_kind="point", x=q[0], y=q[1]),
                              w.idle[r], gap=6.0)

    # ---------------------------------------------------------------- production
    def production(self, w):
        t, money = w.t, w.money
        home_rax = [r for r in w.raxes if w.built[r] and not w.enemy_half(r)]
        fr = self.fwd_rax(w)
        fwd_up = fr is not None and w.built[fr]
        # home Barracks, the opening: MD, MD, the Chinook's Ranger, the capture upgrade, then a Ranger for each of our 3 oils
        if home_rax:
            hr = home_rax[0]
            for k, what in (("md1", MD), ("md2", MD), ("r1", RANGER), ("upg", "upg"), ("r2", RANGER), ("r3", RANGER), ("r4", RANGER)):
                if k in self.done:
                    continue
                if what == "upg":
                    if w.upgrade(CAPTURE_UPG) > 0:
                        self.done[k] = t
                        continue
                    order, cost, note = B.Order("queue_upgrade", [hr], tmpl=CAPTURE_UPG), COST["upg"], "queue the capture upgrade"
                else:
                    order, cost, note = B.Order("queue_unit", [hr], tmpl=what), COST[what], f"queue {short(what)} ({k})"
                if money >= cost:
                    def sent(kk=k):
                        self.done[kk] = self.t

                        def refused():
                            self.done.pop(kk, None)
                        return refused
                    self.want(3, order, note, key=("q", k), gap=0.5, then=sent)
                break
        # forward Barracks: always 2 MDs in the enemy base (cancel what is being built, build an MD), else Rangers
        if fwd_up:
            q = w.queue_at(fr)
            n_md = len(self.fwd_mds(w)) + sum(1 for k, i in q if k == 1 and i == MD)
            if "fwd_rally" not in self.done:
                oc = self.oil_centre
                self.want(3, B.Order("rally_point", [fr], target_kind="point", x=oc[0], y=oc[1]), "forward Barracks rally: the bot's oils",
                          key="fwd_rally", gap=2.0, then=lambda: self.done.setdefault("fwd_rally", t))
            if n_md < 2:
                others = [i for k, i in q if k == 1 and i != MD]
                if others:
                    self.want(1, B.Order("cancel_unit", [fr], tmpl=others[-1]),
                              f"{n_md} MD in the enemy base: cancel the {short(others[-1])} in the forward Barracks", key="md_cancel", gap=0.4)
                elif money >= COST[MD]:
                    self.want(1, B.Order("queue_unit", [fr], tmpl=MD), f"{n_md} MD in the enemy base: queue an MD", key="md_queue", gap=1.0)
            elif len(q) < 2:
                # Rangers while an oil has no Ranger yet or the bot's buildings lack their 2 capturers; then MDs (his 2:42 on: MDs
                # from the forward and the captured Barracks, x10 on the last buildings)
                todo = [d for d in w.derricks if w.rel[d] != 0 and w.ids[d] not in self.der_of]
                on_oil = set(self.der_of.values())
                spare = [r for r in w.rangers_all if w.ids[r] not in on_oil and w.enemy_half(r)]
                need = min(6, 2 * len([s for s in w.estruct if w.capturable(s)]))
                if (todo or len(spare) < need) and money >= COST[RANGER]:
                    self.want(5, B.Order("queue_unit", [fr], tmpl=RANGER), None, key="fwd_pump", gap=0.5)
                elif not todo and len(spare) >= need and money >= COST[MD] + COST[RANGER]:
                    self.want(5, B.Order("queue_unit", [fr], tmpl=MD), None, key="fwd_md", gap=0.5,
                              then=lambda: self.event("army_md", "the oils have their Rangers: the forward Barracks makes MDs now"))
        # every Barracks we captured: MDs (his 3:02, the bot's Barracks making MDs for him)
        for xr in [r for r in w.raxes if w.built[r] and r != fr and (not home_rax or r != home_rax[0])]:
            if not w.queue_at(xr) and money >= COST[MD] + COST[RANGER]:
                self.want(6, B.Order("queue_unit", [xr], tmpl=MD), None, key=("xr_md", w.ids[xr]), gap=2.0)
        # War Factories (ours and captured): one Humvee at once (his 0:58-1:04), more once the oils pay (his 5 + 3 at 2:34-2:58)
        wfd = [r for r in w.wfs if w.built[r]]
        qh = sum(1 for wf in wfd for k, i in w.queue_at(wf) if k == 1 and i == HUMVEE)
        if wfd:
            if "wf_rally" not in self.done:
                g = self.M.p(WF_RALLY)
                self.want(3, B.Order("rally_point", [wfd[0]], target_kind="point", x=g[0], y=g[1]), None, key="wf_rally", gap=2.0,
                          then=lambda: self.done.setdefault("wf_rally", t))
            n_oil = sum(1 for d in w.derricks if w.rel[d] == 0)
            want_h = 1 if n_oil < 2 else 3 if n_oil < 4 else min(10, 6 + int(max(0.0, money - 2000.0) // 1500))
            first = not w.humvees and qh == 0 and "hum1" not in self.done
            for wf in wfd:
                qw = sum(1 for k, i in w.queue_at(wf) if k == 1 and i == HUMVEE)
                if len(w.humvees) + qh < want_h and qw < (2 if money > 2000 else 1) and money >= COST[HUMVEE] + (0 if first else COST[RANGER]):
                    self.want(4, B.Order("queue_unit", [wf], tmpl=HUMVEE), f"queue a Humvee ({n_oil} oils, {len(w.humvees)} out)",
                              key=("hum_q", w.ids[wf]), gap=2.0, then=lambda: self.done.setdefault("hum1", t))
                    break
        # no forward Barracks 30 s after the drop (the Dozer died, nowhere to build): the home Barracks makes the Rangers, they walk over
        if home_rax and "r4" in self.done and self.phase == "forward" and fr is None and t - self.ev.get("drop", t) > 30.0:
            if not w.queue_at(home_rax[0]) and money >= COST[RANGER]:
                self.want(5, B.Order("queue_unit", [home_rax[0]], tmpl=RANGER), "no forward Barracks: Rangers from home", key="home_pump", gap=2.0)
        # home Barracks after the opening: 2 MDs for each Humvee waiting at home or being made (they ride in it)
        if home_rax and "r4" in self.done and self.phase == "forward":
            hr = home_rax[0]
            qm = sum(1 for k, i in w.queue_at(hr) if k == 1 and i == MD)
            waiting = sum(2 - int(w.contained[h]) for h in w.humvees if self.humvee_waiting(w, h)) + 2 * qh * (len(w.humvees) > 0)
            have = len([r for r in w.mds if w.ids[r] in self.push_ids and not w.enemy_half(r)])
            if waiting - have - qm > 0 and qm < 2 and money >= COST[MD] + (COST[RANGER] if fwd_up else 0):
                self.want(5, B.Order("queue_unit", [hr], tmpl=MD), "queue an MD for a Humvee (home Barracks)", key="pmd_q", gap=1.5)


# ---------------------------------------------------------------- the check: a finished game against the player's 10 points
def check(rep: str, spawn: int, tag: str, force: bool = False) -> dict:
    """Re-simulate the replay once (tools/clone/common.extract: the pipeline of the player's games; both seats' dense views every 0.5 s,
    the opponent's own list = the truth of what died) and measure the player's points from it."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools", "clone"))
    import common as C
    from warroom.replay import read_replay
    rp = read_replay(rep)
    play = [s for s in rp.slots if s.kind not in ("closed", "open") and s.start_pos >= 0]
    me = next(s for s in play if s.start_pos == spawn)
    opp = next(s for s in play if s is not me)
    G = C.Game(C.extract(rep, me.index, opp.index, tag, force=force), tag)
    v, o = G.view, G.opp
    home = (0.84, 0.21) if spawn == 1 else (0.21, 0.84)
    es = (home[1], home[0])
    half = lambda x, y: math.hypot(x - es[0], y - es[1]) < math.hypot(x - home[0], y - home[1])
    out = {"replay": rep, "spawn": spawn, "sim": G.sim, "duration": round(G.duration, 1)}
    # orders of our seat
    rows = G.r
    off = np.concatenate([[0], np.cumsum(rows["ent_n"])])

    def row_ent(i):
        a, b = off[i], off[i + 1]
        return rows["ent"][a:b], rows["ent_tmpl"][a:b], rows["ids"][a:b]
    # 1-2. the drone and the Chinook
    t_leave = t_drop = None
    for i in range(len(v)):
        ent, tm, ids = v.at(i)
        own = ent[:, E("relation")] == 0
        ch = np.flatnonzero(own & (tm == CHINOOK))
        if len(ch):
            c = ch[0]
            x, y = float(ent[c, E("x")]), float(ent[c, E("y")])
            if t_leave is None and ent[c, E("contained")] >= 3 and math.hypot(x - home[0], y - home[1]) > 0.08:
                t_leave = round(float(v.t[i]), 1)
        dz = np.flatnonzero(own & (tm == DOZER) & (ent[:, E("inside")] == 0))
        if t_drop is None and any(half(float(ent[r, E("x")]), float(ent[r, E("y")])) for r in dz):
            t_drop = round(float(v.t[i]), 1)
    out["chinook_leaves"], out["dozer_dropped"] = t_leave, t_drop
    drones = []
    life = G.lifetimes()
    for k, L in life.items():
        if L["side"] == "enemy" and "Drone" in NAMES[L["tmpl"]]:
            tr = L["track"]
            over = [p for p in tr if math.hypot(p[1] - home[0], p[2] - home[1]) < 0.35]
            if not over or (t_leave is not None and over[0][0] > t_leave):
                continue
            vis = []
            for i in range(len(v)):
                ent, tm, ids = v.at(i)
                m = (ids == k) & (ent[:, E("ghost")] == 0)
                if m.any():
                    vis.append(float(v.t[i]))
            dead_t = L["last"] if L.get("gone") else None
            drones.append({"first_over_base": round(over[0][0], 1), "died": None if dead_t is None else round(dead_t, 1),
                           "last_seen_by_us": None if not vis else round(vis[-1], 1),
                           "dead_before_leave": bool(dead_t is not None and t_leave is not None and dead_t <= t_leave),
                           "out_of_view_at_leave": bool(not vis or (t_leave is not None and vis[-1] < t_leave - 0.4))})
    out["drones"] = drones
    # 3. the forward Barracks: where, which way it faces, against the player's click
    bar, ang, drop, src = load_click(spawn)
    fb = None
    for k, L in life.items():
        if L["side"] == "own" and L["tmpl"] == RAX and half(L["track"][0][1], L["track"][0][2]):
            fb = (k, L)
            break
    if fb:
        i = v.index_at(fb[1]["first"] + 1.0)
        ent, tm, ids = v.at(i)
        m = np.flatnonzero(ids == fb[0])
        if len(m):
            r = m[0]
            face = math.degrees(math.atan2(float(ent[r, E("sin")]), float(ent[r, E("cos")])))
            p = (float(ent[r, E("x")]), float(ent[r, E("y")]))
            out["fwd_barracks"] = {"placed": round(fb[1]["first"], 1), "at": [round(p[0], 4), round(p[1], 4)], "facing_deg": round(face, 1),
                                   "user_click": [round(bar[0], 4), round(bar[1], 4)], "user_angle": round(ang, 1),
                                   "off_by": round(dist(p, bar), 4), "angle_err": round(abs(ang_wrap(face - ang)), 1),
                                   "died": round(fb[1]["last"], 1) if fb[1].get("gone") else None}
    # where the drop happened: the Chinook's evacuate orders
    ev = [i for i in range(len(rows["type"])) if S.ORDERS[int(rows["type"][i])] == "evacuate"]
    if ev:
        i = ev[0]
        ent, tm, ids = row_ent(i)
        u = [int(k) for k in rows["units"][i] if k >= 0]
        if u:
            out["evacuate"] = {"t": round(float(rows["frame"][i]) / 60, 1), "at": [round(float(ent[u[0], E("x")]), 4), round(float(ent[u[0], E("y")]), 4)],
                               "user_drop": [round(drop[0], 4), round(drop[1], 4)]}
    # 5. MDs in the enemy base after the forward Barracks stands (ours, outside or inside the Barracks / a transport)
    t_fb = None
    if fb:
        done = [p[0] for p in fb[1]["track"] if p[4] >= 0.999]
        t_fb = done[0] if done else None
    cnt = []
    if t_fb is not None:
        for i in range(len(v)):
            if v.t[i] < t_fb:
                continue
            ent, tm, ids = v.at(i)
            m = (ent[:, E("relation")] == 0) & (tm == MD)
            n = sum(1 for r in np.flatnonzero(m) if half(float(ent[r, E("x")]), float(ent[r, E("y")])))
            cnt.append(n)
    out["md_enemy_base"] = {"from": None if t_fb is None else round(t_fb, 1), "share_ge2": round(float(np.mean([c >= 2 for c in cnt])), 3) if cnt else None,
                            "min": min(cnt) if cnt else None}
    # 6. Ranger captures: distinct derricks in flight at once, Rangers per derrick
    caps = []
    for i in range(len(rows["type"])):
        if S.ORDERS[int(rows["type"][i])] == "power_at_object" and int(rows["power"][i]) == P_CAPTURE:
            ent, tm, ids = row_ent(i)
            tg = int(rows["target"][i])
            if 0 <= tg < len(tm):
                caps.append((float(rows["frame"][i]) / 60, int(ids[tg]), short(int(tm[tg])), [int(ids[k]) for k in rows["units"][i] if k >= 0]))
    der_caps = [c for c in caps if c[2] == "OilDerrick"]
    worst = 0
    for t0, k, _, _ in der_caps:
        on = {}
        for t1, k1, _, us in der_caps:
            if t0 - 25 <= t1 <= t0:
                for u in us:
                    on.setdefault(k1, set()).add(u)
        worst = max([worst] + [len(s) for s in on.values()])
    out["captures"] = {"derrick_orders": len(der_caps), "derricks": len({c[1] for c in der_caps}), "max_rangers_on_one_derrick_25s": worst,
                       "buildings": sorted({c[2] for c in caps if c[2] != "OilDerrick"})}
    # the bot's buildings that became ours (same object id, now our structure)
    seen_e, capd = set(), {}
    for i in range(0, len(v), 2):
        ent, tm, ids = v.at(i)
        rel, st = ent[:, E("relation")], ent[:, E("structure")] > 0
        seen_e.update(int(k) for k in ids[st & (rel == 2)])
        for r in np.flatnonzero(st & (rel == 0)):
            k = int(ids[r])
            if k in seen_e and k not in capd and int(tm[r]) != DERRICK:
                capd[k] = (round(float(v.t[i]), 1), short(int(tm[r])))
    out["captured_buildings"] = sorted(capd.values())
    # 7. enemy capturers: the bot's infantry that stood at a derrick it did not own, and what became of them; the bot's oils
    bot_oils = []
    for i in range(0, len(o), 4):
        ent, tm, ids = o.at(i)
        bot_oils.append((round(float(o.t[i]), 1), int(((tm == DERRICK) & (ent[:, E("relation")] == 0)).sum())))
    out["bot_oils_max"] = max([b for _, b in bot_oils] + [0])
    out["bot_oils_end"] = bot_oils[-1][1] if bot_oils else None
    der_xy = []
    ent0, tm0, _ = v.at(0)
    for r in np.flatnonzero(tm0 == DERRICK):
        der_xy.append((float(ent0[r, E("x")]), float(ent0[r, E("y")])))
    capturers = {}
    for k, L in life.items():
        if L["side"] != "enemy" or L["tmpl"] not in (RANGER, MD):
            continue
        for p in L["track"]:
            if min(math.hypot(p[1] - q[0], p[2] - q[1]) for q in der_xy) < 0.04:
                capturers[k] = {"at_derrick": round(p[0], 1), "died": round(L["last"], 1) if L.get("gone") else None}
                break
    out["enemy_at_derricks"] = {"n": len(capturers), "killed": sum(1 for c in capturers.values() if c["died"] is not None),
                                "list": sorted(capturers.values(), key=lambda c: c["at_derrick"])}
    # 8-9. what our Dozer and Humvees drove onto / attacked, and whether an enemy MD was in view at the time
    picks = {"Dozer": {}, "Humvee": {}}
    md_first_viol = 0
    for i in range(len(rows["type"])):
        typ = S.ORDERS[int(rows["type"][i])]
        if typ not in ("move", "attack_object"):
            continue
        ent, tm, ids = row_ent(i)
        us = [int(k) for k in rows["units"][i] if k >= 0]
        if len(us) != 1 or us[0] >= len(tm) or short(int(tm[us[0]])) not in picks:
            continue
        who = short(int(tm[us[0]]))
        rel = ent[:, E("relation")]
        if typ == "attack_object":
            tg = int(rows["target"][i])
            if not (0 <= tg < len(tm)) or rel[tg] != 2:
                continue
        else:
            px, py = float(rows["x"][i]), float(rows["y"][i])
            einf = [r for r in range(len(tm)) if rel[r] == 2 and ent[r, E("infantry")] > 0 and ent[r, E("ghost")] == 0]
            near = [r for r in einf if math.hypot(float(ent[r, E("x")]) - px, float(ent[r, E("y")]) - py) < 0.012]
            if not near:
                continue
            tg = near[0]
        nm = short(int(tm[tg]))
        picks[who][nm] = picks[who].get(nm, 0) + 1
        mds_in_view = [r for r in range(len(tm)) if rel[r] == 2 and tm[r] == MD and ent[r, E("ghost")] == 0
                       and math.hypot(float(ent[r, E("x")] - ent[us[0], E("x")]), float(ent[r, E("y")] - ent[us[0], E("y")])) < 0.2]
        if nm != "MissileDefender" and mds_in_view and ent[tg, E("infantry")] > 0:
            md_first_viol += 1
    out["vehicle_picks"] = picks
    out["md_first_exceptions"] = md_first_viol
    # Humvee idle share (outside our base)
    idle, tot = 0, 0
    for i in range(len(v)):
        ent, tm, ids = v.at(i)
        for r in np.flatnonzero((ent[:, E("relation")] == 0) & (tm == HUMVEE) & (ent[:, E("inside")] == 0)):
            if math.hypot(float(ent[r, E("x")]) - home[0], float(ent[r, E("y")]) - home[1]) > 0.15:
                tot += 1
                idle += int(ent[r, E("idle")] > 0)
    out["humvee_idle_share"] = round(idle / tot, 3) if tot else None
    # oils
    first = {}
    for i in range(len(v)):
        ent, tm, ids = v.at(i)
        own_d = [(float(ent[r, E("x")]), float(ent[r, E("y")])) for r in np.flatnonzero((tm == DERRICK) & (ent[:, E("relation")] == 0))]
        for p in own_d:
            first.setdefault("enemy_oil1" if half(*p) else "own_oil1", round(float(v.t[i]), 1))
        for kk in (3, 6):
            if len(own_d) >= kk:
                first.setdefault(f"oils{kk}", round(float(v.t[i]), 1))
    out["oils"] = first
    return out


# ---------------------------------------------------------------- one game
def _no_window():
    """ CREATE_NO_WINDOW on every subprocess this process starts (the trainer is started inside bot.bridge)."""
    if getattr(subprocess.Popen, "_opus_no_window", False):
        return
    base = subprocess.Popen

    class NoWindowPopen(base):
        _opus_no_window = True

        def __init__(self, *a, **k):
            if os.name == "nt":
                k["creationflags"] = int(k.get("creationflags", 0) or 0) | CREATE_NO_WINDOW
            super().__init__(*a, **k)
    subprocess.Popen = NoWindowPopen


def commit_pct() -> float:
    """Windows commit charge in % of the commit limit (the PC rule: below 85%). 0 on a Linux host (its capacity is the dispatcher's)."""
    if os.name != "nt":
        return 0.0
    import ctypes

    class PI(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_uint32), ("CommitTotal", ctypes.c_size_t), ("CommitLimit", ctypes.c_size_t), ("CommitPeak", ctypes.c_size_t),
                    ("PhysicalTotal", ctypes.c_size_t), ("PhysicalAvailable", ctypes.c_size_t), ("SystemCache", ctypes.c_size_t),
                    ("KernelTotal", ctypes.c_size_t), ("KernelPaged", ctypes.c_size_t), ("KernelNonpaged", ctypes.c_size_t),
                    ("PageSize", ctypes.c_size_t), ("HandleCount", ctypes.c_uint32), ("ProcessCount", ctypes.c_uint32), ("ThreadCount", ctypes.c_uint32)]
    pi = PI()
    pi.cb = ctypes.sizeof(PI)
    ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(pi), pi.cb)
    return 100.0 * pi.CommitTotal / max(1, pi.CommitLimit)


def other_games() -> list:
    """Games running on this PC now (one game at a time; the player's own play comes first): trainer processes and play_vs_bot. A Linux
    host runs many games side by side (its slots are counted by whoever starts them): none reported there."""
    if os.name != "nt":
        return []
    ps = ("Get-CimInstance Win32_Process | Where-Object { $_.Name -like 'WarRoomTrainer*' -or ($_.Name -like 'python*' -and "
          "$_.CommandLine -like '*play_vs_bot*') } | ForEach-Object { \"$($_.ProcessId) $($_.Name) $($_.CommandLine)\" }")
    r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps], capture_output=True, text=True, timeout=60,
                       creationflags=CREATE_NO_WINDOW)
    return [l.strip()[:200] for l in r.stdout.splitlines() if l.strip() and "-headless" not in l]


LINEAGE = r"C:\WarRoomBot\rl\rlnp0\LINEAGE.json"


def takeover_model(arg: str, opponent: str) -> str | None:
    """The take-over model: given, or the run's latest gated main-line checkpoint (LINEAGE.json: steps = gated main-line checkpoints),
    else rlnp0_s25200. It must see the game as the trainer shows it (the trainer's view is set for the opponent's model): a model that
    needs another view falls back to the opponent's own checkpoint."""
    if arg.lower() == "none":
        return None
    m = arg
    if not m:
        try:
            with open(LINEAGE, encoding="utf-8") as f:
                m = json.load(f)["steps"][-1]["policy"]
        except Exception:
            m = POLICY
    if not os.path.isfile(m):
        m = POLICY
    from bot.imitate import obs_env
    if obs_env(m) != obs_env(opponent):
        m = opponent
    return m


class FoeOil:
    """(the ladder's measurement) wraps the bot's act: from the bot's own view at each of its decisions, the derricks it owns and its
    money. Oil money = CivilianBuilding.ini TechOilDerrick AutoDepositUpdate: InitialCaptureBonus 1000 once per derrick, then
    DepositAmount 200 every DepositTiming 12 s while it owns it (the Supply Lines upgrade's +20% is not counted)."""
    BONUS, DEPOSIT, EVERY = 1000.0, 200.0, 12.0

    def __init__(self, act):
        self.act, self.own, self.spans, self.caps, self.money, self.t, self.last_m = act, {}, [], [], [], 0.0, -1e9

    def __call__(self, obs):
        self.t = t = obs.header["frame"] / 60.0
        ent = obs.entities
        if len(ent):
            ids = [int(v) for v in obs.ids]
            mine = {ids[r] for r in np.flatnonzero((ent[:, E("template")].astype(int) == DERRICK) & (ent[:, E("relation")].astype(int) == 0))}
            for k in mine - set(self.own):
                self.own[k] = t
                self.caps.append([round(t, 1), k])
            for k in set(self.own) - mine:
                self.spans.append((k, self.own.pop(k), t))
            if t - self.last_m >= 5.0:
                self.last_m = t
                self.money.append([round(t, 1), float(obs.scalars[S.SCALAR.index("money")])])
        return self.act(obs)

    def summary(self, horizon: float = 240.0) -> dict:
        spans = sorted(self.spans + [(k, t0, self.t) for k, t0 in self.own.items()], key=lambda s: s[1])
        paid, money = set(), 0.0
        for k, t0, t1 in spans:
            if t0 >= horizon:
                continue
            if k not in paid:
                paid.add(k)
                money += self.BONUS
            money += self.DEPOSIT * int((min(t1, horizon) - t0) // self.EVERY)
        return {"first_oil": round(spans[0][1], 1) if spans else None, f"oil_money_{int(horizon)}": money,
                f"derricks_at_{int(horizon)}": len([s for s in spans if s[1] <= horizon < s[2]]),
                "spans": [[k, round(t0, 1), round(t1, 1)] for k, t0, t1 in spans], "money": self.money}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m bot.scripted_opus")
    ap.add_argument("--spawn", type=int, default=1, help="1 = the player's seat in his games (top right); 0 = its mirror")
    ap.add_argument("--level", type=int, default=None, choices=sorted(SLOW), help="the difficulty ladder (SLOW); default: the top level, the full script")
    ap.add_argument("--slow", type=float, default=None, help="a slowness of its own (s) instead of a level (the ladder's measurement)")
    ap.add_argument("--bot-name", default="Bot s25200", help="the bot's name in the game title (the exe holds the in-game names)")
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--minutes", type=float, default=10)
    ap.add_argument("--policy", default=POLICY)
    ap.add_argument("--exe", default=EXE)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--max-commit", type=float, default=78.0, help="start only below this Windows commit %% (a game adds ~2 GB of 34; the rule is < 85%%)")
    ap.add_argument("--check", default="", help="a finished game's .rep: re-simulate it and measure the player's points (needs --spawn)")
    ap.add_argument("--takeover-model", default="", help="the WarRoom bot that takes our seat if we are cleared from the enemy base "
                    "(default: the latest gated main-line checkpoint in LINEAGE.json, else rlnp0_s25200); 'none' = no take-over")
    ap.add_argument("--test-takeover-at", type=float, default=None, help="(demo only) force the hand-over at this game second")
    a = ap.parse_args(argv)
    _no_window()
    pct = commit_pct()
    if a.check:
        if pct >= a.max_commit + 4:
            print(f"Windows commit {pct:.1f}%: not starting the re-simulation")
            return 2
        tag = "opus_check_" + os.path.basename(os.path.dirname(os.path.abspath(a.check)))
        res = check(a.check, a.spawn, tag)
        with open(os.path.join(os.path.dirname(os.path.abspath(a.check)), "check.json"), "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
        print(json.dumps(res, indent=1))
        return 0
    if pct >= a.max_commit:
        print(f"Windows commit {pct:.1f}% >= {a.max_commit}%: not starting a game")
        return 2
    busy = other_games()
    if busy:
        print("another game is running on this PC (one game at a time; the player's play comes first): not starting\n  " + "\n  ".join(busy))
        return 3
    import torch
    torch.set_num_threads(int(os.environ.get("WARROOM_TORCH_THREADS", "2" if os.name == "nt" else "1")))
    os.environ["WARROOM_TRAINER_EXE"] = a.exe
    from bot.eval_games import one
    from bot.online import game_env
    from bot.imitate import Policy
    from bot.policy_flags import roll_flags
    from bot import ladder
    tag = f"opus_s{a.spawn}_{a.seed}" + (f"_slow{a.slow:g}" if a.slow is not None else f"_L{a.level}" if a.level not in (None, TOP) else "")
    work = os.path.join(a.out, time.strftime("%Y-%m-%d_%H%M") + "_" + tag)
    os.makedirs(work, exist_ok=True)
    drill = {"title": f"Your Script v {a.bot_name}", "map": MAP, "faction": "FactionAmerica", "observer": True, "end_on_win": True,
             "cash": 10000, "max_s": a.minutes * 60, "seed": a.seed, "you_slot": 0, "holograms": False, "steps": [],
             "session": os.path.join(work, f"{tag}.session.json"),
             "bots": [{"slot": 1, "faction": "FactionAmerica", "start": a.spawn, "color": 1},
                      {"slot": 2, "faction": "FactionAmerica", "start": 1 - a.spawn, "color": 2}]}
    tk = takeover_model(a.takeover_model, a.policy)
    bot = OpusBot(spawn=a.spawn, takeover_model=tk, takeover_at=a.test_takeover_at, seed=a.seed + 1, level=a.level, slow=a.slow)
    bot.note(f"take-over model: {tk or 'none'}" + (f"; forced hand-over at {a.test_takeover_at:.0f} s (test flag)" if a.test_takeover_at is not None else ""))
    bot.note(f"level {bot.level}, slowness {bot.slow:g} s: an order goes out {bot.latency:g} s after it is first wanted, a new thing of the bot "
             f"is seen {bot.react:.2f} s late, decides every {bot.delay} frames ({bot.delay / 60:.2f} s)")
    pol = Policy(a.policy, device="cpu", seed=a.seed, temperature=0.8, map_name=MAP_NAME, plan=None,
                 **roll_flags(True), units_decode="any", move_bias=1.39)
    foe = FoeOil(pol.act)
    t0 = time.time()
    r = one(drill, work, tag, bot, bot_name=BOT_NAME, extra_env=game_env(a.policy), policy2=foe)
    sess = ladder.result(drill["session"], keep_you=True) or {}
    sides = sess.get("sides", [])
    win = sess.get("winner")
    reps = sorted([os.path.join(work, f) for f in os.listdir(work) if f.endswith(".rep")], key=os.path.getmtime)
    res = {"won": r.get("won"), "length_s": r.get("length_s"), "wall_s": round(time.time() - t0),
           "winner": None if win is None else sides[win].get("name"), "sides": [{k: s.get(k) for k in ("name", "defeated")} for s in sides],
           "seed": a.seed, "spawn": a.spawn, "level": bot.level, "slow": bot.slow, "decide_frames": bot.delay, "react_s": round(bot.react, 3),
           "policy": a.policy, "bot_name": a.bot_name, "exe": a.exe, "takeover_model": tk, "test_takeover_at": a.test_takeover_at,
           "foe_oil": foe.summary(), "events": bot.ev, "kills_seen": bot.kills, "built": r.get("built"),
           "units_lost": r.get("units_lost"), "units_destroyed": r.get("units_destroyed"),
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
