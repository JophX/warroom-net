"""The evaluation ladder (plan section 4.12) and the M0 audit of the stock computer players.

A ladder game is a drill file with no steps. Its sides are stock computer players at a level ("ais"), ghosts
(a top player's real orders) and, later, the bot; you are an observer. The trainer plays it hidden and as fast as
it goes (-wrfast), ends it when one side is left (or at max_s), and writes a session file with each side's numbers,
its build in order and a sample every 30 s.

    python -m bot.ladder audit --games 100 --levels easy,medium,hard --parallel 6
    python -m bot.ladder summary D:\\WarRoomEngine\\bot\\ladder\\audit_<stamp>
"""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

TRAINER = os.environ.get("WARROOM_TRAINER", r"C:\WarRoomBot\Trainer")     # (hosta: /scratch/user)
EXE = os.path.join(TRAINER, "WarRoomTrainer.exe")
# (30 Oct) every working folder hangs off ROOT: C:\WarRoomBot on the PC, the trainer's folder on hosta (a Windows path
# on Linux had the drills written to "./C:\WarRoomBot\..." and the Wine trainer quit at "cannot open drill file")
ROOT = os.environ.get("WARROOM_ROOT", r"C:\WarRoomBot" if os.name == "nt" else TRAINER)
OUT = os.path.join(ROOT, "ladder")
LOG = os.path.join(TRAINER, "UserData", "WarRoom", "trainer.log")

FACTIONS = ["FactionAmerica", "FactionAmericaAirForceGeneral", "FactionAmericaLaserGeneral",
            "FactionAmericaSuperWeaponGeneral", "FactionChina", "FactionChinaTankGeneral",
            "FactionChinaInfantryGeneral", "FactionChinaNukeGeneral", "FactionGLA", "FactionGLAToxinGeneral",
            "FactionGLADemolitionGeneral", "FactionGLAStealthGeneral"]
RANKED = ["[RANK] AKAs Magic ZH v1", "[RANK] Arctic Arena ZH v1", "[RANK] Blue Hole ZH v1",
          "[RANK] Drallim Desert ZH v2", "[RANK] Imminent Victory ZH v2", "[RANK] Mountain Mayhem v2",
          "[RANK] Natural Threats ZH v4", "[RANK] Sand Scorpion", "[RANK] Snowy Drought ZH v5",
          "[RANK] TD NoBugsCars ZH v1", "[RANK] Vendetta ZH v1"]
# the official 1v1 map the stock AI was made for, then GeneralsOnline's ranked 1v1 maps (in the trainer's Maps folder)
MAPS = [r"Maps\Tournament Desert\Tournament Desert.map"] + [f"UserData\\Maps\\{m}\\{m}.map" for m in RANKED]
GAME_EXES = {"generalsonlinezh.exe", "generals.exe", "game.dat"}   # GeneralsOnline itself: batches pause for it
LEVELS = {"easy": 0, "medium": 1, "hard": 2}   # the session's "ai" is the game's difficulty number

# a side has a full base once it has stood up every one of its side's core buildings (template names without the
# general's prefix: AirF_AmericaWarFactory counts as AmericaWarFactory)
CORE = {
    "America": ["PowerPlant", "Barracks", "SupplyCenter", "WarFactory", "Airfield", "StrategyCenter"],
    "China": ["PowerPlant", "Barracks", "SupplyCenter", "WarFactory", "Airfield", "PropagandaCenter"],
    "GLA": ["Barracks", "SupplyStash", "ArmsDealer", "Palace", "BlackMarket"],
}


def family(faction: str) -> str:
    for f in ("America", "China", "GLA"):
        if faction.startswith("Faction" + f):
            return f
    return ""


def kind(template: str, fam: str) -> str:
    """AirF_AmericaWarFactory -> WarFactory (for the side's family)."""
    base = template.split("_", 1)[1] if "_" in template else template
    return base[len(fam):] if fam and base.startswith(fam) else base


def drill(path: str, session: str, *, ais: list[dict], map_path: str, seed: int, max_s: float,
          ghosts: list[dict] | None = None) -> str:
    from bot.extract import wpath
    d = {"title": "Ladder game", "map": map_path, "faction": "FactionAmerica", "observer": True,
         "end_on_win": True, "max_s": max_s, "seed": seed, "you_slot": 0, "holograms": False, "steps": [],
         "session": wpath(session), "ais": ais, "ghosts": ghosts or []}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1)
    return path


def user_playing() -> bool:
    """GeneralsOnline is open: a player may be in a match, so batch games stand still."""
    if os.name != "nt":                 # (hosta: no interactive game runs there)
        return False
    import psutil
    for p in psutil.process_iter(["name"]):
        # (30 Oct) by prefix: the real process is GeneralsOnlineZH_60.exe, which the exact name never matched
        name = (p.info.get("name") or "").lower()
        if name in GAME_EXES or name.startswith("generalsonlinezh"):
            return True
    return False


class Pauser:
    """Suspends every batch game while GeneralsOnline is open and resumes them after; their game clocks stop too."""

    def __init__(self):
        self.procs: set = set()
        self.paused = False
        self.lock = threading.Lock()
        self.stop = threading.Event()
        if os.name == "nt":             # (hosta: no interactive game runs there)
            threading.Thread(target=self._run, daemon=True).start()

    def add(self, proc):
        with self.lock:
            self.procs.add(proc.pid)
            if self.paused:
                import psutil
                psutil.Process(proc.pid).suspend()

    def remove(self, proc):
        with self.lock:
            self.procs.discard(proc.pid)

    def wait_free(self):
        while self.paused or user_playing():
            time.sleep(5)

    def _run(self):
        import psutil
        while not self.stop.wait(5):
            playing = user_playing()
            if playing == self.paused:
                continue
            with self.lock:
                for pid in list(self.procs):
                    try:
                        (psutil.Process(pid).suspend if playing else psutil.Process(pid).resume)()
                    except psutil.Error:
                        pass
                self.paused = playing
            print("GeneralsOnline is open: batch paused" if playing else "GeneralsOnline closed: batch resumed",
                  flush=True)


def play(drill_path: str, timeout_s: float = 900, idle: bool = True, pauser: Pauser | None = None) -> int:
    """Run one drill hidden and as fast as it goes; returns the trainer's exit code (-1 on timeout).

    The timeout counts only time the game was allowed to run (not while paused for GeneralsOnline)."""
    if pauser:
        pauser.wait_free()
    from bot.extract import WINE, wpath
    args = [EXE, "-wrdrill", wpath(drill_path), "-nologo", "-win", "-xres", "800", "-yres", "600",
            "-wrhidden", "-noaudio", "-wrfast"]
    if WINE:
        from bot.bridge import wine_env
        args = ["nice", "-n", "19", "wine", os.path.basename(EXE)] + args[1:]
        proc = subprocess.Popen(args, cwd=TRAINER, env=wine_env(os.environ), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        prio = getattr(subprocess, "IDLE_PRIORITY_CLASS" if idle else "BELOW_NORMAL_PRIORITY_CLASS", 0)
        proc = subprocess.Popen(args, cwd=TRAINER, creationflags=prio | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
    if pauser:
        pauser.add(proc)
    ran = 0.0
    try:
        while True:
            try:
                return proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                if not (pauser and pauser.paused):
                    ran += 5
                if ran >= timeout_s:
                    proc.kill()
                    return -1
    finally:
        if pauser:
            pauser.remove(proc)


def map_stem(m: str) -> str:
    """The map's file name without .map, from a Windows path: also on hosta, where os.path would not split it (30 Oct)."""
    return m.replace("\\", "/").rsplit("/", 1)[-1][:-4]


def result(session_path: str, keep_you: bool = False) -> dict | None:
    """One game as the ladder sees it: who won (None for no result), its length, and each side."""
    try:
        with open(session_path, encoding="utf-8") as f:
            s = json.load(f)
    except (OSError, ValueError):
        return None
    sides = [x for x in s.get("sides", []) if keep_you or not x.get("you") or not s.get("observer", True)]      # keep_you: a take-over game, where the bot is the local player
    alive = [i for i, x in enumerate(sides) if not x.get("defeated")]
    winner = alive[0] if s.get("end_s") and len(alive) == 1 else None
    m = (s.get("map") or "").replace("\\", "/").rsplit("/", 1)[-1]     # (30 Oct) both separators: the game's paths are Windows paths, also on hosta
    return {"length_s": s.get("length_s"), "end_s": s.get("end_s"), "winner": winner, "sides": sides,
            "map": m[:-4] if m.lower().endswith(".map") else m}


# the gate's intent (amendment AM-9): a computer player that works gets its economy and vehicle production running
# and climbs its tech tree. Which tier-2 buildings it makes is its scripts' choice (AutomaticallyBuild = No in
# AIData.ini: Tank General may skip the Airfield, Superweapon General at Medium the Barracks), so those don't count.
ECONOMY_PRODUCTION = {"America": ("SupplyCenter", "WarFactory"), "China": ("SupplyCenter", "WarFactory"),
                      "GLA": ("SupplyStash", "ArmsDealer")}
TIER2 = {"America": ("StrategyCenter", "Airfield"), "China": ("PropagandaCenter", "Airfield"),
         "GLA": ("Palace", "BlackMarket")}


def producing(side: dict, by_s: float) -> bool:
    """Economy and vehicle production standing by by_s: the opposite of a stalled computer player."""
    fam = family(side.get("faction", ""))
    have = {kind(b[0], fam) for b in side.get("built", []) if b[1] <= by_s}
    return bool(fam) and all(k in have for k in ECONOMY_PRODUCTION[fam])


def teched(side: dict, by_s: float) -> bool:
    fam = family(side.get("faction", ""))
    have = {kind(b[0], fam) for b in side.get("built", []) if b[1] <= by_s}
    return bool(fam) and any(k in have for k in TIER2[fam])


def full_base(side: dict, by_s: float | None = None) -> bool:
    fam = family(side.get("faction", ""))
    need = set(CORE.get(fam, []))
    have = {kind(b[0], fam) for b in side.get("built", []) if by_s is None or b[1] <= by_s}
    return bool(need) and need <= have


def alive_at(side: dict, t: float) -> bool:
    """The game reached t and the side still had buildings then (samples come every 30 s until the game ends)."""
    samples = side.get("samples", [])
    if not samples or samples[-1][0] < t - 30:
        return False
    last = None
    for s in samples:
        if s[0] <= t:
            last = s
    return bool(last and last[1] > 0)


def audit(args) -> str:
    """M0: stock computer players against each other at each level; does each one build its whole base?"""
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = os.path.join(OUT, f"audit_{stamp}")
    os.makedirs(out, exist_ok=True)
    rng = random.Random(args.seed)
    games = []
    for level in args.levels.split(","):
        for g in range(args.games):
            fa, fb = rng.choice(FACTIONS), rng.choice(FACTIONS)
            starts = [0, 1] if rng.random() < 0.5 else [1, 0]
            m = MAPS[g % len(MAPS)] if not args.map else args.map
            gid = f"{level}_{g:03d}"
            ais = [{"slot": 1, "level": level, "faction": fa, "start": starts[0], "color": 0},
                   {"slot": 2, "level": level, "faction": fb, "start": starts[1], "color": 1}]
            games.append((gid, ais, m, rng.randrange(1, 2**31 - 1)))
    with open(os.path.join(out, "plan.json"), "w", encoding="utf-8") as f:
        json.dump({"games": games, "max_s": args.max_s, "args": vars(args)}, f, indent=1)
    lock = threading.Lock()
    done = [0]
    t0 = time.time()
    pauser = Pauser()

    def one(game):
        gid, ais, m, seed = game
        dp = os.path.join(out, gid + ".drill.json")
        sp = os.path.join(out, gid + ".session.json")
        drill(dp, sp, ais=ais, map_path=m, seed=seed, max_s=args.max_s)
        w0 = time.time()
        code = play(dp, timeout_s=args.timeout, pauser=pauser)
        r = result(sp)
        with lock:
            done[0] += 1
            tag = "no session" if r is None else ("timeout" if code == -1 else
                  f"winner {r['sides'][r['winner']]['faction'] if r['winner'] is not None else 'none'}")
            print(f"[{done[0]}/{len(games)}] {gid} {map_stem(m)}: {tag}, game "
                  f"{r['length_s'] if r else 0:.0f} s in {time.time() - w0:.0f} s", flush=True)

    with ThreadPoolExecutor(max_workers=args.parallel) as ex:
        list(ex.map(one, games))
    pauser.stop.set()
    print(f"{len(games)} games in {time.time() - t0:.0f} s -> {out}")
    print(summary(out))
    return out


def side_id(side: dict) -> str:
    """Who a side is on the ladder: a stock level, a ghost, or (later) a bot checkpoint."""
    if side.get("ai") is not None:
        return {v: k for k, v in LEVELS.items()}.get(side["ai"], f"ai{side['ai']}")
    if side.get("ghost"):
        return "ghost"            # one rung: top players' real games, open-loop
    return side.get("name") or "?"


def ratings(folders: list[str], anchor: str = "medium", anchor_elo: float = 1000) -> dict:
    """Elo from every ladder game in the folders (Bradley-Terry fit; a game with no winner counts half to each).

    Returns {id: {"elo", "games", "score"}}; the anchor keeps its rating so numbers stay comparable over time."""
    import math
    score = defaultdict(float)
    n = defaultdict(float)                    # games between each pair
    games = Counter()
    for folder in folders:
        for name in os.listdir(folder):
            if not name.endswith(".session.json"):
                continue
            r = result(os.path.join(folder, name))
            if not r or len(r["sides"]) != 2:
                continue
            a, b = (side_id(s) for s in r["sides"])
            if a == b:
                continue
            n[(a, b)] += 1
            n[(b, a)] += 1
            games[a] += 1
            games[b] += 1
            if r["winner"] is None:
                score[a] += 0.5
                score[b] += 0.5
            else:
                score[(a, b)[r["winner"]]] += 1
    ids = sorted(games)
    if not ids:
        return {}
    strength = {i: 1.0 for i in ids}
    for _ in range(500):                      # minorization-maximization (Hunter 2004)
        new = {}
        for i in ids:
            den = sum(n[(i, j)] / (strength[i] + strength[j]) for j in ids if j != i and n[(i, j)])
            new[i] = max(score[i], 0.01) / den if den else strength[i]
        ref = new.get(anchor) or next(iter(new.values()))
        strength = {i: v / ref for i, v in new.items()}
    return {i: {"elo": round(anchor_elo + 400 * math.log10(strength[i]), 0), "games": games[i],
                "score": score[i]} for i in ids}


def cross(args) -> str:
    """The ladder's stock rungs against each other: every pair of levels plays N games, then the Elo table."""
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = os.path.join(OUT, f"cross_{stamp}")
    os.makedirs(out, exist_ok=True)
    rng = random.Random(args.seed)
    levels = args.levels.split(",")
    games = []
    for i, a in enumerate(levels):
        for b in levels[i if args.same else i + 1:]:      # --same: easy vs easy too (how long an even game lasts)
            for g in range(args.games):
                starts = [0, 1] if rng.random() < 0.5 else [1, 0]
                m = MAPS[g % len(MAPS)] if not args.map else args.map
                ais = [{"slot": 1, "level": a, "faction": rng.choice(FACTIONS), "start": starts[0], "color": 0},
                       {"slot": 2, "level": b, "faction": rng.choice(FACTIONS), "start": starts[1], "color": 1}]
                games.append((f"x_{a}_{b}_{g:03d}", ais, m, rng.randrange(1, 2**31 - 1)))
    _run_games(out, games, args)
    table = ratings([out])
    text = "\n".join(f"{k}: Elo {v['elo']:.0f} over {v['games']} games (score {v['score']:.1f})"
                     for k, v in sorted(table.items(), key=lambda kv: -kv[1]["elo"]))
    print(text)
    return out


def _run_games(out: str, games: list, args):
    with open(os.path.join(out, "plan.json"), "w", encoding="utf-8") as f:
        json.dump({"games": games, "max_s": args.max_s, "args": vars(args)}, f, indent=1)
    lock = threading.Lock()
    done = [0]
    t0 = time.time()
    pauser = Pauser()

    def one(game):
        gid, ais, m, seed = game
        dp = os.path.join(out, gid + ".drill.json")
        sp = os.path.join(out, gid + ".session.json")
        drill(dp, sp, ais=ais, map_path=m, seed=seed, max_s=args.max_s)
        w0 = time.time()
        code = play(dp, timeout_s=args.timeout, pauser=pauser)
        r = result(sp)
        with lock:
            done[0] += 1
            tag = "no session" if r is None else ("timeout" if code == -1 else
                  f"winner {side_id(r['sides'][r['winner']])} {r['sides'][r['winner']]['faction']}"
                  if r["winner"] is not None else "no winner")
            print(f"[{done[0]}/{len(games)}] {gid} {map_stem(m)}: {tag}, game "
                  f"{r['length_s'] if r else 0:.0f} s in {time.time() - w0:.0f} s", flush=True)

    with ThreadPoolExecutor(max_workers=args.parallel) as ex:
        list(ex.map(one, games))
    pauser.stop.set()
    print(f"{len(games)} games in {time.time() - t0:.0f} s -> {out}")


def summary(out: str) -> str:
    """Per level: results, length, and how often each side built its whole base (by 12:00 when still standing)."""
    rows = defaultdict(list)
    for name in sorted(os.listdir(out)):
        if name.endswith(".session.json"):
            r = result(os.path.join(out, name))
            if r:
                rows[name.split("_")[0]].append(r)
    lines = []
    for level, games in rows.items():
        sides = [s for g in games for s in g["sides"]]
        decided = [g for g in games if g["winner"] is not None]
        lengths = sorted(g["length_s"] or 0 for g in games)
        full = sum(full_base(s) for s in sides)
        alive12 = [s for s in sides if alive_at(s, 720)]
        full12 = sum(full_base(s, 720) for s in alive12)
        lines.append(f"{level}: {len(games)} games, {len(decided)} decided, median length "
                     f"{lengths[len(lengths) // 2] / 60 if lengths else 0:.1f} min")
        lines.append(f"  whole base ever: {full}/{len(sides)} sides; by 12:00 among sides standing at 12:00: "
                     f"{full12}/{len(alive12)}")
        a10 = [s for s in sides if alive_at(s, 600)]
        a15 = [s for s in sides if alive_at(s, 900)]
        a25 = [s for s in sides if alive_at(s, 1500)]
        lines.append(f"  economy + production (gate, AM-9): by 10:00 {sum(producing(s, 600) for s in a10)}/{len(a10)}, "
                     f"by 15:00 {sum(producing(s, 900) for s in a15)}/{len(a15)}; tier-2 tech by 25:00 "
                     f"{sum(teched(s, 1500) for s in a25)}/{len(a25)} (sides still playing then)")
        by_fam = defaultdict(list)
        for s in sides:
            by_fam[family(s.get("faction", ""))].append(s)
        for fam, ss in sorted(by_fam.items()):
            miss = Counter()
            for s in ss:
                have = {kind(b[0], fam) for b in s.get("built", [])}
                for k in CORE.get(fam, []):
                    if k not in have:
                        miss[k] += 1
            built = sorted(s.get("buildings_built", 0) for s in ss)
            lines.append(f"  {fam}: {len(ss)} sides, buildings built median {built[len(built) // 2] if built else 0}"
                         f", never built: {dict(miss) if miss else 'nothing missing'}")
        wins = Counter(family(g["sides"][g["winner"]].get("faction", "")) for g in decided)
        lines.append(f"  wins by side: {dict(wins)}")
        by_map = defaultdict(list)
        for g in games:
            by_map[g.get("map", "")].append(g)
        for m, gs in sorted(by_map.items()):
            ss = [s for g in gs for s in g["sides"]]
            lens = sorted(g["length_s"] or 0 for g in gs)
            lines.append(f"    {m}: whole base {sum(full_base(s) for s in ss)}/{len(ss)} sides, "
                         f"decided {sum(g['winner'] is not None for g in gs)}/{len(gs)}, "
                         f"median {lens[len(lens) // 2] / 60:.1f} min")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m bot.ladder")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("audit", help="M0: stock computer players against each other at each level")
    a.add_argument("--games", type=int, default=100)
    a.add_argument("--levels", default="easy,medium,hard")
    a.add_argument("--parallel", type=int, default=6)
    a.add_argument("--max-s", dest="max_s", type=float, default=2400)
    a.add_argument("--timeout", type=float, default=1200, help="wall-clock seconds per game")
    a.add_argument("--map", default="")
    a.add_argument("--seed", type=int, default=1)
    x = sub.add_parser("cross", help="the stock levels against each other, then the Elo table")
    x.add_argument("--games", type=int, default=30, help="games per pair of levels")
    x.add_argument("--levels", default="easy,medium,hard")
    x.add_argument("--parallel", type=int, default=6)
    x.add_argument("--max-s", dest="max_s", type=float, default=2400)
    x.add_argument("--timeout", type=float, default=900)
    x.add_argument("--same", action="store_true", help="also each level against itself")
    x.add_argument("--map", default="")
    x.add_argument("--seed", type=int, default=1)
    r = sub.add_parser("ratings", help="Elo over the games in one or more ladder folders")
    r.add_argument("folders", nargs="+")
    s = sub.add_parser("summary", help="summarize an audit folder")
    s.add_argument("folder")
    args = p.parse_args(argv)
    if args.cmd == "audit":
        audit(args)
    elif args.cmd == "cross":
        cross(args)
    elif args.cmd == "ratings":
        for k, v in sorted(ratings(args.folders).items(), key=lambda kv: -kv[1]["elo"]):
            print(f"{k}: Elo {v['elo']:.0f} over {v['games']} games (score {v['score']:.1f})")
    else:
        print(summary(args.folder))


if __name__ == "__main__":
    sys.exit(main())
