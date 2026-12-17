"""War Room Trainer: our own offline build of the GeneralsOnline client, with hologram drills.

War Room writes a drill file from one top player's game: the map, their general and start, each step of their
opening (buildings with their place and angle, first units, promotions, upgrades), and their workers made and money
spent over time. The trainer starts that skirmish with no menus, shows their next buildings as holograms where they
placed them, keeps a panel of you against them, and writes a session file that War Room reads back.

The trainer is a separate program (by default C:\\WarRoomBot\\Trainer) with its own UserData folder. It never goes
online and never touches your GeneralsOnline install or its Documents folder; War Room only copies the map it needs
into the trainer's own Maps folder.
"""
from __future__ import annotations

import glob
import json
import math
import os
import shutil
import subprocess
import time
from collections import Counter, defaultdict

from . import gamedata as gdm, maps, paths, settings as settings_mod

DEFAULT_DIR = os.environ.get("WARROOM_TRAINER", r"C:\WarRoomBot\Trainer")     # (hosta: the trainer under Wine)
EXE = "WarRoomTrainer.exe"
OPENING_S = 360          # a drill follows the first six minutes of the top player's game
PLAIN = {"USA": "FactionAmerica", "China": "FactionChina", "GLA": "FactionGLA"}
MARKS = (60, 120, 180, 240, 300)


def root() -> str:
    return (settings_mod.load().get("trainer") or {}).get("dir") or DEFAULT_DIR


def exe() -> str:
    return os.path.join(root(), EXE)


def available() -> bool:
    return os.path.isfile(exe())


def _dir(*parts: str) -> str:
    d = os.path.join(root(), "UserData", *parts)
    os.makedirs(d, exist_ok=True)
    return d


def faction(general: str | None, side: str) -> str | None:
    """The game's player template for a general as the library names it ("Nuke General", side China)."""
    plain = PLAIN.get(side)
    if not general or general == side:
        return plain
    for name, g in gdm.GENERAL_NAMES.items():
        if g == general and plain and name.startswith(plain) and name != plain:
            return name
    return None


def ensure_map(game: dict) -> tuple[str, str, bool]:
    """Copy the game's map from your Maps folder into the trainer's own Maps folder (once).

    Returns (the portable path the trainer starts, the folder name, whether it is the exact map version
    the top player played on)."""
    src_root = os.path.join(paths.zh_user_dir(), "Maps")
    want = os.path.basename((game.get("map_path") or "").replace("/", "\\")).lower()
    names = {n.lower(): n for n in os.listdir(src_root)}
    folder, exact = names.get(want), True
    if not folder:
        from .scenario import find_map
        folder, exact = find_map(game.get("fam") or ""), False
    if not folder:
        raise FileNotFoundError(f"{game.get('map')} isn't in your Maps folder")
    dst = os.path.join(_dir("Maps"), folder)
    if not os.path.isfile(os.path.join(dst, folder + ".map")):
        shutil.copytree(os.path.join(src_root, folder), dst, dirs_exist_ok=True)
    return f"UserData\\Maps\\{folder}\\{folder}.map", folder, exact


def start_index(map_file: str, base) -> int:
    """The start position (0-based, as the game's slots count them) nearest to where the player's base was."""
    with open(map_file, "rb") as f:
        lm = maps.landmarks(maps.parse_map(f.read()))
    starts = {int(k): v for k, v in lm["starts"].items()}
    if not starts or not base:
        return 0
    return min(starts, key=lambda k: math.dist(starts[k], base)) - 1


def _tree(gd, fac: str):
    pt = next((t for t in gd.player_templates if t.name == fac), None)
    if not pt:
        return None, {}, {}, {}
    tree = gd.tech_tree(pt)
    by_display: dict[str, list[str]] = defaultdict(list)
    for name in tree["objects"]:
        o = gd.by_name.get(name)
        if o and o.display:
            by_display[o.display].append(name)
    owned = gd.sciences_for_template(pt)
    sciences = {v["display"]: k for k, v in gd.sciences.items() if v.get("display") and k in owned}
    upgrades = {gd.upgrades[u]["display"]: u for u in tree["upgrades"] if u in gd.upgrades and gd.upgrades[u].get("display")}
    return tree, by_display, sciences, upgrades


def steps_of(events: list, gd, fac: str) -> tuple[list, list]:
    """The drill's steps (buildings, first units, promotions, upgrades) and the worker templates."""
    tree, by_display, sciences, upgrades = _tree(gd, fac)
    workers = sorted(n for n in (tree or {}).get("objects", {})
                     if (o := gd.by_name.get(n)) and o.is_unit and ({"HARVESTER", "DOZER"} & set(o.kindof)))
    out, made, first_units = [], Counter(), set()
    for e in events:
        if e["t"] > OPENING_S:
            break
        k = e["k"]
        if k == "build" and e.get("obj") and e.get("x") is not None:
            match = set([e["obj"]] + by_display.get(e["what"], []))
            for name in list(match):               # a GLA decoy and its real building count as each other
                twin = name.replace("Fake", "", 1) if "Fake" in name else name.replace("GLA", "FakeGLA", 1)
                if twin != name and twin in gd.by_name:
                    match.add(twin)
            match = sorted(match)
            key = tuple(match)
            made[key] += 1
            out.append({"k": "build", "name": e["what"], "match": match, "nth": made[key], "t": e["t"],
                        "x": e["x"], "y": e["y"], "a": e.get("a") or 0.0})
        elif k == "unit" and not e.get("worker") and not e.get("cancelled"):
            if e["what"] in first_units or not by_display.get(e["what"]):
                continue
            first_units.add(e["what"])
            out.append({"k": "unit", "name": e["what"], "match": sorted(by_display[e["what"]]), "nth": 1, "t": e["t"]})
        elif k == "promo" and e["what"] in sciences:
            out.append({"k": "promo", "name": e["what"], "id": sciences[e["what"]], "t": e["t"]})
        elif k == "upgrade" and e["what"] in upgrades:
            out.append({"k": "upgrade", "name": e["what"], "id": upgrades[e["what"]], "t": e["t"]})
    return out, workers


def curves(events: list) -> tuple[list, list]:
    """Their workers made (not counting the ones they started with) and money spent, over the opening."""
    workers, spent, n = [[0.0, 0]], [[0.0, 0]], 0
    for e in events:
        if e["t"] > OPENING_S:
            break
        if e["k"] == "unit" and e.get("worker") and not e.get("cancelled"):
            n += e.get("n") or 1
            workers.append([e["t"], n])
        if e.get("spent") is not None and e["spent"] != spent[-1][1]:
            spent.append([e["t"], e["spent"]])
    return workers, spent


def make_drill(app, gid, slot: int | None = None, holograms: bool = True) -> dict:
    """Write a drill file from one top player's game in the library; returns the drill."""
    game = app.buildlib.game(gid)
    if not game:
        raise ValueError("That game isn't in the library")
    players = game.get("players") or []
    p = next((q for q in players if slot is None or q.get("slot") == slot), None)
    if not p or not (p.get("build") or {}).get("events"):
        raise ValueError("That game has no build order to follow")
    fac = faction(p.get("general"), p.get("side"))
    if not fac:
        raise ValueError(f"Unknown general: {p.get('general')}")
    gd = app.gamedata
    if gd is None:
        raise RuntimeError("War Room hasn't read the game data yet")
    portable, folder, exact = ensure_map(game)
    b = p["build"]
    steps, workers = steps_of(b["events"], gd, fac)
    their_workers, their_spent = curves(b["events"])
    map_file = os.path.join(_dir("Maps"), folder, folder + ".map")
    did = f"{gid}_{p.get('slot', 0)}"
    drill = {
        "v": 1,
        "id": did,
        "title": f"{p.get('name')} · {gdm.SHORT_GENERAL.get(fac, p.get('side'))} on {game.get('map')}",
        "map": portable,
        "map_exact": exact,
        "faction": fac,
        "start": start_index(map_file, b.get("base")),
        "color": 0,
        "cash": game.get("cash") or 10000,
        "show_next": 2,
        "holograms": holograms,
        "steps": steps,
        "worker_templates": workers,
        "their_workers": their_workers,
        "their_spent": their_spent,
        "session": os.path.join(_dir("WarRoom", "sessions"), f"{did}_{int(time.time())}.json"),
        "source": {"gid": gid, "slot": p.get("slot"), "player": p.get("name"), "rating": p.get("rating"),
                   "won": p.get("won"), "map": game.get("map"), "fam": game.get("fam"), "side": p.get("side"),
                   "general": p.get("general"), "version": game.get("version")},
    }
    path = os.path.join(_dir("WarRoom", "drills"), did + ".json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(drill, f, indent=1)
    drill["path"] = path
    return drill


def your_general(app, side: str, fam: str | None = None) -> str | None:
    """The general you play most often for a side (on that map when you have games there)."""
    from .insights import game_rows
    rows = [r for r in game_rows(app.library, app.online, "1v1") if r.get("side") == side and r.get("general")]
    on_map = [r for r in rows if fam and r.get("family") == fam]
    c = Counter(r["general"] for r in (on_map if len(on_map) >= 5 else rows))
    return c.most_common(1)[0][0] if c else None


def pick_for_lesson(app, lesson: dict) -> tuple[int, int] | None:
    """The top player's game to drill for a lesson: a game they won on the lesson's own map, with your general
    when top players' games have it, closest to top players' typical number for the lesson (workers or money)."""
    side = lesson.get("side")
    metric = lesson.get("metric") or "work300"
    target = (lesson.get("recent") or {}).get("pro_p50")
    fam = (lesson.get("practice") or {}).get("fam")
    if not side or not fam:
        return None
    cands = [(gid, g, p) for gid, g in app.buildlib.games.items() if g.get("fam") == fam
             for p in g.get("players") or [] if p.get("side") == side and p.get("top") and p.get("won")]
    if not any((p.get("eco") or {}).get(metric) is not None for _, _, p in cands):
        # a production lesson (empty factories) is still drilled through the opening: take a top game with
        # typical spending by 3:00 on that map
        metric = "spent180"
        vals = sorted(v for _, _, p in cands if (v := (p.get("eco") or {}).get(metric)) is not None)
        target = vals[len(vals) // 2] if vals else None
    mine = your_general(app, side, fam)
    best = None
    for gid, g, p in cands:
        v = (p.get("eco") or {}).get(metric)
        if v is None:
            continue
        key = (0 if p.get("general") == mine else 1, abs(v - target) if target is not None else 0,
               -(p.get("rating") or 0), -(time.mktime(time.strptime(g["date"][:10], "%Y-%m-%d")) if g.get("date") else 0))
        if best is None or key < best[0]:
            best = (key, int(gid), p.get("slot"))
    return (best[1], best[2]) if best else None


REPLAYS_EXACT_SINCE = "2026-10-01"   # library replays from then on play back exactly in the current build (27 Oct sweep)


def ghost_candidates(app, fam: str, your_side: str, limit: int = 6) -> list[tuple[int, int]]:
    """Top players' won games on a map against your side: ones that play back exactly first, then the ones whose
    first push into the other half came earliest (that's the pressure to practise holding), then rating."""
    out = []
    for gid, g in app.buildlib.games.items():
        if g.get("fam") != fam:
            continue
        ps = g.get("players") or []
        if len(ps) != 2:
            continue
        for p in ps:
            other = next(q for q in ps if q is not p)
            if not (p.get("top") and p.get("won") and other.get("side") == your_side):
                continue
            # a player's cog holds the pushes made into their half: the attacker's push is in the defender's
            push = (((other.get("cog") or {}).get("first_push")) or {}).get("t")
            fresh = (g.get("date") or "") >= REPLAYS_EXACT_SINCE
            out.append(((0 if fresh else 1, push if push is not None else 9999, -(p.get("rating") or 0)), int(gid), p.get("slot")))
    out.sort()
    return [(gid, slot) for _, gid, slot in out[:limit]]


def ghost_for_lesson(app, lesson: dict) -> dict:
    """A drill against a top player's real game on the lesson's map, you playing the lesson's side."""
    fam = (lesson.get("practice") or {}).get("fam")
    side = lesson.get("side")
    try:
        mine = faction(your_general(app, side, fam), side)
    except Exception:
        mine = None
    errors = []
    for gid, slot in ghost_candidates(app, fam, side):
        try:
            return make_ghost_drill(app, gid, slot, you_faction=mine)
        except ValueError as e:              # this one can't be replayed exactly: try the next
            errors.append(str(e))
    raise ValueError(errors[-1] if errors else f"No top player's won game against {side} on that map yet")


def _screen_size() -> tuple[int, int]:
    """The resolution in the trainer's Options.ini (a copy of yours), else 1920x1080."""
    try:
        with open(os.path.join(root(), "UserData", "Options.ini"), encoding="latin-1") as f:
            for line in f:
                k, _, v = line.partition("=")
                if k.strip().lower() == "resolution":
                    w, h = v.split()
                    return int(w), int(h)
    except Exception:
        pass
    return 1920, 1080


def launch(drill: dict, windowed: bool = False, size: tuple[int, int] | None = None, hidden: bool = False) -> int:
    """Start the trainer straight into the drill; returns the process id.

    By default it opens as a screen-sized window with its title bar off the screen, like your GeneralsOnline
    borderless shortcut, so switching between it, War Room and GeneralsOnline is one Alt+Tab."""
    if not available():
        raise FileNotFoundError(f"The trainer isn't built yet ({exe()})")
    args = [exe(), "-wrdrill", drill["path"], "-nologo"]
    w, h = size or ((1600, 900) if windowed or hidden else _screen_size())
    args += ["-win", "-xres", str(w), "-yres", str(h)]
    if hidden:                               # War Room's own checks: no window, no sound, never your keyboard
        start = ((drill.get("takeover") or {}).get("frame") or 0) / 60
        args += ["-wrhidden", "-noaudio", "-wrquitafter", str(int(start + 30))]
    proc = subprocess.Popen(args, cwd=root(), creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
    return proc.pid


STATE_EVERY = 15             # frames between recorded positions in a replay (4 a second at 60 Hz)


def _stage_replay(rep_path: str, name: str):
    """Copy a replay into the trainer's own Replays\\warroom folder (the game only plays replays from there) and its
    map into the trainer's Maps folder. Returns the copy's path and the replay as read."""
    dst = os.path.join(_dir("Replays", "warroom"), name)
    if rep_path.endswith(".gz"):
        import gzip
        with gzip.open(rep_path, "rb") as fi, open(dst, "wb") as fo:
            shutil.copyfileobj(fi, fo)
    else:
        shutil.copyfile(rep_path, dst)
    # the trainer only knows the maps in its own Maps folder: copy this game's map in from yours first
    from .replay import read_replay
    rep = read_replay(dst)
    map_path = (rep.map_path or "").replace("/", "\\")
    if map_path.lower().startswith("userdata\\maps\\"):
        folder = map_path.split("\\")[2]
        if folder.lower() in {n.lower() for n in os.listdir(_dir("Maps"))}:
            return dst, rep             # already in the trainer's own Maps (hosta has no Documents folder of maps)
        src_root = os.path.join(paths.zh_user_dir(), "Maps")
        names = {n.lower(): n for n in os.listdir(src_root)} if os.path.isdir(src_root) else {}
        real = names.get(folder.lower())
        if not real:
            os.remove(dst)
            raise FileNotFoundError(f"This game's map ({folder}) isn't in your Maps folder, so War Room can't replay it")
        target = os.path.join(_dir("Maps"), real)
        if not os.path.isfile(os.path.join(target, real + ".map")):
            shutil.copytree(os.path.join(src_root, real), target, dirs_exist_ok=True)
    return dst, rep


def _read_state(path: str) -> dict:
    """A state file the trainer wrote (-wrstate, or a take-over's "state"): positions every few frames."""
    header, samples, objects, end, mismatch = None, [], {}, None, False
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                break                           # a game that was still writing when it closed
            if header is None:
                header = row
                continue
            if "end" in row:
                end, mismatch = row["end"], bool(row.get("mismatch"))
                continue
            fr = row["f"]
            for oid, tmpl, pl in row.get("new") or []:
                objects[oid] = [tmpl, pl, fr, None]
            for oid in row.get("gone") or []:
                if oid in objects:
                    objects[oid][3] = fr
            samples.append([fr, row["o"]])
    if end is None and samples:
        end = samples[-1][0]
    return {"header": header, "samples": samples, "objects": objects, "end": end, "mismatch": mismatch}


def replay_state(rep_path: str, key: str, timeout_s: float = 600, creations: bool = False, stop_s: float | None = None,
                 every: int = STATE_EVERY, idle: bool = False) -> dict:
    """Play a replay in the trainer with no window and read back every unit's and building's position and health.

    The replay is copied into the trainer's own Replays folder (the game only plays replays from there). Returns
    {"header", "samples": [[frame, [[id, x, y, hp, flags], ...]], ...], "objects": {id: [template, player, first, last]},
     "end", "mismatch"}; "mismatch" means our build didn't replay the game exactly (another GeneralsOnline version)."""
    if not available():
        raise FileNotFoundError(f"The trainer isn't built yet ({exe()})")
    name = f"{key}.rep"
    dst, rep = _stage_replay(rep_path, name)
    out = os.path.join(_dir("WarRoom", "state"), f"{key}.jsonl")
    if os.path.exists(out):
        os.remove(out)
    args = [exe(), "-headless", "-nologo", "-wrstateevery", str(every), "-wrstate", out, "-replay", f"warroom\\{name}"]
    if stop_s:
        args[1:1] = ["-wrstopat", str(stop_s)]          # only the first minutes are measured
    made = os.path.join(_dir("WarRoom", "state"), f"{key}.creations.jsonl") if creations else None
    if made:
        args[1:1] = ["-wrcreations", made]
    env = None
    if os.name != "nt":      # (30 Oct) hosta: the trainer under Wine, its file arguments as Z:\ paths
        z = lambda a: "Z:" + a.replace("/", "\\") if a.startswith("/") else a
        args = ["nice", "-n", "19", "wine", EXE] + [z(a) for a in args[1:]]
        env = {**os.environ, "WINEDLLOVERRIDES": os.environ.get("WINEDLLOVERRIDES", "ucrtbase=n,b")}
    proc = subprocess.run(args, cwd=root(), capture_output=True, text=True, timeout=timeout_s, env=env,
                          creationflags=getattr(subprocess, "IDLE_PRIORITY_CLASS" if idle else "BELOW_NORMAL_PRIORITY_CLASS", 0))
    try:
        os.remove(dst)
    except OSError:
        pass
    said = (proc.stdout or "") + (proc.stderr or "")
    if "Could not find map" in said:
        raise FileNotFoundError("The trainer couldn't find this game's map")
    if not os.path.isfile(out):
        raise RuntimeError(f"The trainer couldn't play that replay: {said.strip()[-300:]}")
    res = _read_state(out)
    os.remove(out)
    res["log"] = (proc.stdout or "").strip()[-500:]
    if made:
        res["replay"] = rep                     # its orders, for ghosts
        res["creations"] = []                   # [frame, id, template, owner's player index], in the order made
        if os.path.isfile(made):
            with open(made, encoding="utf-8") as f:
                res["creations"] = [json.loads(line) for line in f if line.strip()]
            os.remove(made)
    return res


# ---------------------------------------------------------------- ghosts: a top player's real game against you

GHOST_SKIP = {1088, 1089, 1090, 1091, 1092, 1093, 1095}   # popups, beacons, camera, giving up, sync checks


def ghost_orders(st: dict, ghost_index: int, foe_index: int, gd=None) -> list:
    """The ghost's orders from the original game, each unit argument rewritten so it survives a different game:
    the ghost's own units as (template, nth made), the other side's as (template, nth made, where it stood then),
    map objects (supplies, derricks, civilian buildings) by id, which is the same in every game on that map."""
    import bisect
    from .replay import ARG_BOOL, ARG_LOC, ARG_OBJ, ARG_PIXEL, ARG_REGION
    made, count = {}, Counter()
    for fr, oid, tmpl, owner in st["creations"]:
        count[(owner, tmpl)] += 1
        made[oid] = (fr, tmpl, owner, count[(owner, tmpl)])
    frames = [s[0] for s in st["samples"]]

    def where(oid: int, frame: int) -> list:
        i = bisect.bisect_right(frames, frame) - 1
        for k in (i, i + 1, i - 1):
            if 0 <= k < len(frames):
                for r in st["samples"][k][1]:
                    if r[0] == oid:
                        return [r[1], r[2]]
        return [0, 0]

    orders = []
    for c in st["replay"].commands:
        if c.player != ghost_index or c.type in GHOST_SKIP:
            continue
        args = []
        for t, v in c.args:
            if t == ARG_OBJ:
                m = made.get(v)
                if v == 0:
                    args.append([t, "z"])                # left blank in the original order
                elif m is None:
                    args.append([t, "x"])
                elif m[2] == ghost_index:
                    args.append([t, "o", m[1], m[3]])
                elif m[2] == foe_index:
                    o = gd.by_name.get(m[1]) if gd else None
                    args.append([t, "f", m[1], m[3], *where(v, c.frame), int(bool(o and o.is_structure))])
                elif m[0] == 0:
                    args.append([t, "m", v])
                else:
                    args.append([t, "x"])
            elif t in (ARG_LOC, ARG_PIXEL, ARG_REGION):
                args.append([t, *v])
            elif t == ARG_BOOL:
                args.append([t, int(v)])
            else:
                args.append([t, v])
        orders.append([c.frame, c.type, args])
    return orders


def make_ghost_drill(app, gid, ghost_slot: int, check: bool = False, holograms: bool = True,
                     you_faction: str | None = None) -> dict:
    """You against a top player's real game: their side is a ghost that gives the orders they gave, when they gave
    them; you play their opponent's side from the same start. With check=True both sides are ghosts, on the
    original seed and slots: the game should turn out as the original did (the ghost's own fidelity test)."""
    game = app.buildlib.game(gid)
    if not game:
        raise ValueError("That game isn't in the library")
    players = [p for p in game.get("players") or [] if (p.get("build") or {}).get("events")]
    pg = next((p for p in players if p.get("slot") == ghost_slot), None)
    pf = next((p for p in players if p is not pg), None)
    if not pg or not pf:
        raise ValueError("That game doesn't have both players' orders")
    rep = os.path.join(app.buildlib.rep_dir, f"{gid}.rep.gz")
    if not os.path.isfile(rep):
        raise FileNotFoundError("War Room no longer keeps that game's replay")
    st = replay_state(rep, f"ghost_{gid}", creations=True)
    _replayable(st)
    index = {p["name"]: p["i"] for p in (st["header"] or {}).get("players") or []}
    gi, fi = index.get(pg["name"]), index.get(pf["name"])
    if gi is None or fi is None:
        raise ValueError("War Room couldn't tell the two players apart in that replay")
    portable, folder, exact = ensure_map(game)
    map_file = os.path.join(_dir("Maps"), folder, folder + ".map")
    fac_g, fac_f = faction(pg.get("general"), pg.get("side")), faction(pf.get("general"), pf.get("side"))
    start_g, start_f = start_index(map_file, pg["build"].get("base")), start_index(map_file, pf["build"].get("base"))
    drills = _dir("WarRoom", "drills")

    def start_units(idx) -> list:
        """The player's starting units and where they stood: the game sets them down at random."""
        out, count = [], Counter()
        first = {r[0]: (r[1], r[2]) for r in (st["samples"][0][1] if st["samples"] else [])}
        for fr, oid, tmpl, owner in st["creations"]:
            if fr != 0 or owner != idx:
                continue
            count[tmpl] += 1
            o = app.gamedata.by_name.get(tmpl) if app.gamedata else None
            if o is not None and o.is_unit and oid in first:
                out.append([tmpl, count[tmpl], *first[oid]])
        return out

    def ghost_file(p, idx, other) -> str:
        path = os.path.join(drills, f"orders_{gid}_{p['slot']}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"v": 1, "game": gid, "player": p.get("name"), "start_units": start_units(idx),
                       "orders": ghost_orders(st, idx, other, app.gamedata)}, f, separators=(",", ":"))
        return path

    gd = app.gamedata
    you_fac = fac_f if check or not you_faction else you_faction
    # holograms of the original opponent's build only make sense with their general (the buildings differ)
    steps, workers = steps_of(pf["build"]["events"], gd, fac_f) if holograms and pf.get("top") and you_fac == fac_f else ([], [])
    their_workers, their_spent = curves(pf["build"]["events"])
    you_slot = pf["slot"] if check else 0
    ghosts = [{"slot": pg["slot"] if check else 1, "file": ghost_file(pg, gi, fi), "name": f"{pg['name']} (ghost)",
               "faction": fac_g, "start": start_g, "color": 1}]
    if check:
        ghosts.append({"slot": pf["slot"], "file": ghost_file(pf, fi, gi), "name": "You", "faction": fac_f,
                       "start": start_f, "color": 0})
    did = f"ghost_{gid}_{pg['slot']}{'_check' if check else ''}"
    drill = {
        "v": 1, "id": did,
        "title": f"{pg.get('name')}'s real {gdm.SHORT_GENERAL.get(fac_g, pg.get('side'))} game on {game.get('map')}",
        "map": portable, "map_exact": exact, "faction": you_fac, "start": start_f, "color": 0,
        "cash": game.get("cash") or 10000, "show_next": 2, "holograms": bool(steps), "steps": steps,
        "worker_templates": workers, "their_workers": their_workers if steps else [], "their_spent": their_spent if steps else [],
        "you_slot": you_slot, "ghosts": ghosts, "seed": (st["replay"].seed or 0) if check else 0,
        "session": os.path.join(_dir("WarRoom", "sessions"), f"{did}_{int(time.time())}.json"),
        "source": {"gid": gid, "slot": pg.get("slot"), "player": pg.get("name"), "rating": pg.get("rating"),
                   "won": pg.get("won"), "map": game.get("map"), "fam": game.get("fam"), "side": pg.get("side"),
                   "general": pg.get("general"), "version": game.get("version"), "kind": "ghost",
                   "opponent": pf.get("name"), "opponent_side": pf.get("side"), "opponent_won": pf.get("won"),
                   "length_s": (st["end"] or 0) / 60},
    }
    path = os.path.join(drills, did + ".json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(drill, f, indent=1)
    drill["path"] = path
    drill["original"] = st                     # kept in memory for the fidelity check; not written
    return drill


# ---------------------------------------------------------------- take over any moment of a replay

TAKEOVER_VERSION = 1
GROUP_R = 400                # units this close together count as one group, for where the camera starts
NOT_ARMY = {"STRUCTURE", "DOZER", "HARVESTER"}   # the trainer's own rule: army = not buildings, not workers


def _takeover_cache(key: str) -> str:
    d = os.path.join(paths.DATA_DIR, "cache", "takeover")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"{key}.json.gz")


def _biggest_group(points: list) -> list | None:
    """The middle of the biggest group among (x, y) points, and how many are in it."""
    best, best_n = None, 0
    r2 = GROUP_R * GROUP_R
    for x, y in points:
        near = [(a, b) for a, b in points if (a - x) ** 2 + (b - y) ** 2 <= r2]
        if len(near) > best_n:
            best_n = len(near)
            best = [round(sum(a for a, _ in near) / len(near)), round(sum(b for _, b in near) / len(near))]
    return [*best, best_n] if best else None


def _takeover_data(app, key: str, rep_path: str) -> dict:
    """What a take-over needs from one game, made once (one headless run of the replay) and cached: both players'
    orders as a ghost plays them, every unit and building with its cost and when it was made and lost, and every
    5 seconds where each player's biggest group of units stood."""
    import gzip
    cache = _takeover_cache(key)
    if os.path.isfile(cache):
        try:
            with gzip.open(cache, "rt", encoding="utf-8") as f:
                data = json.load(f)
            if data.get("v") == TAKEOVER_VERSION:
                return data
        except (OSError, ValueError):
            pass
    st = replay_state(rep_path, f"take_{key}", creations=True)
    _replayable(st)
    gd = app.gamedata
    rep = st["replay"]
    hdr = st["header"] or {}
    players, slots = [], rep.player_slots()
    for p in hdr.get("players") or []:
        s = next((s for s in slots if s.name == p["name"] or s.key_name == p["name"]), None)
        players.append({"i": p["i"], "name": p["name"], "side": p.get("side"), "faction": p.get("faction"),
                        "color": p.get("color"), "slot": s.index if s else None})
    if len(players) != 2 or len(slots) != 2:
        raise ValueError("Take-over works on one-against-one games")
    if any(p["slot"] is None for p in players):
        # names that didn't match (how a name was decoded): the game makes its players in slot order
        for p, s in zip(sorted(players, key=lambda p: p["i"]), sorted(slots, key=lambda s: s.index)):
            p["slot"] = s.index
    types, tindex = [], {}

    def tid(name: str) -> int:
        if name not in tindex:
            o = gd.by_name.get(name) if gd else None
            tindex[name] = len(types)
            types.append([name, o.cost if o else 0, int(bool(o and not (o.kindof & NOT_ARMY))),
                          int(bool(o and "COMMANDCENTER" in o.kindof))])
        return tindex[name]

    objs = {oid: [tid(tmpl), pl, first, last] for oid, (tmpl, pl, first, last) in st["objects"].items()}
    groups = []
    for fr, rows in st["samples"]:
        if fr % 300:
            continue
        per = []
        for p in players:
            pts = [(r[1], r[2]) for r in rows if (o := objs.get(r[0])) and o[1] == p["i"] and types[o[0]][2]]
            hq = next(([r[1], r[2]] for r in rows if (o := objs.get(r[0])) and o[1] == p["i"] and types[o[0]][3]), None)
            per.append([p["i"], _biggest_group(pts) or ([*hq, 0] if hq else None)])
        groups.append([fr, per])
    a, b = players[0]["i"], players[1]["i"]
    data = {"v": TAKEOVER_VERSION, "end": st["end"], "mismatch": st["mismatch"], "players": players, "types": types,
            "objs": list(objs.values()), "groups": groups,
            "orders": {str(a): ghost_orders(st, a, b, gd), str(b): ghost_orders(st, b, a, gd)}}
    with gzip.open(cache, "wt", encoding="utf-8") as f:
        json.dump(data, f, separators=(",", ":"))
    return data


def takeover_real(data: dict, frame: int, me: int, them: int, every: int = 60, span: int = 15 * 3600) -> list:
    """How the real game went from the moment: [seconds, my army, theirs, what I lost since, what they lost], every
    second, counted the way the trainer counts it live (army = units that aren't workers, at what they cost)."""
    types, objs = data["types"], data["objs"]
    end = min(data["end"] or 0, frame + span)
    side = {me: 0, them: 1}
    events = []                                # (frame, side, army change, loss)
    for t, pl, first, last in objs:
        if pl not in side:
            continue
        cost, army = types[t][1], types[t][2]
        if army:
            events.append((first, side[pl], cost, 0))
        if last is not None:
            events.append((last, side[pl], -cost if army else 0, cost if last > frame else 0))
    events.sort()
    army, lost = [0, 0], [0, 0]
    out, k = [], 0
    for f in [frame, *range(frame - frame % every + every, end + 1, every)]:
        while k < len(events) and events[k][0] <= f:
            _, s, da, dl = events[k]
            army[s] += da
            lost[s] += dl
            k += 1
        out.append([round(f / 60, 2), army[0], army[1], lost[0], lost[1]])
    return out


def make_takeover(app, src: dict, t: float, you: str, unique: str = "") -> dict:
    """Take over a game at a moment: the trainer plays the real game exactly up to t seconds, then you play `you`'s
    side and the other side plays on with its real orders (a ghost). src is {"gid": library game} or {"game": yours}.
    `unique` makes every file of this drill its own (staged replay, ghost orders, drill json), so parallel drills of
    the same game never overwrite each other; the caller removes them."""
    if src.get("gid"):
        gid = int(src["gid"])
        game = app.buildlib.game(gid)
        if not game:
            raise ValueError("That game isn't in the library")
        rep = os.path.join(app.buildlib.rep_dir, f"{gid}.rep.gz")
        if not os.path.isfile(rep):
            raise FileNotFoundError("War Room no longer keeps that game's replay")
        key, map_name, ref = f"pro_{gid}", game.get("map"), {"gid": gid}
    elif src.get("game"):
        rid = str(src["game"])
        rep = app.library.source(rid)
        if not rep:
            raise FileNotFoundError("That game's replay file isn't on this PC any more")
        meta = app.library.get(rid) or {}
        key, map_name, ref = f"mine_{rid}", meta.get("map"), {"game": rid}
    else:
        raise ValueError("Say which game to take over")
    data = _takeover_data(app, key, rep)
    players = data["players"]
    me = next((p for p in players if p["name"] == you), None)
    if not me:
        raise ValueError(f"{you} didn't play in that game")
    them = next(p for p in players if p is not me)
    end = data["end"] or 0
    frame = int(round(float(t) * 60))
    if end < 20 * 60:
        raise ValueError("That game is too short to take over")
    frame = max(60, min(frame, end - 10 * 60))          # at least ten seconds of the real game left to play against
    sfx = f"_{unique}" if unique else ""
    _, rep_read = _stage_replay(rep, f"takeover_{key}{sfx}.rep")
    drills = _dir("WarRoom", "drills")
    orders = os.path.join(drills, f"orders_take_{key}_{them['slot']}{sfx}.json")
    with open(orders, "w", encoding="utf-8") as f:
        json.dump({"v": 1, "game": key, "player": them["name"], "start_units": [],
                   "orders": data["orders"][str(them["i"])]}, f, separators=(",", ":"))
    group = None
    for fr, per in data["groups"]:
        if fr > frame:
            break
        group = next((g for i, g in per if i == me["i"]), None) or group
    ts = int(time.time())
    did = f"take_{key}_{me['slot']}_{frame}{sfx}"
    clock = f"{frame // 3600}:{frame // 60 % 60:02d}"
    drill = {
        "v": 1, "id": did,
        "title": f"{me['name']} from {clock} on {map_name or 'that map'}",
        "map": rep_read.map_path, "faction": me.get("faction"), "holograms": False, "steps": [],
        "takeover": {"replay": f"warroom\\takeover_{key}{sfx}.rep", "frame": frame, "you_slot": me["slot"],
                     "you_name": me["name"], "them_name": them["name"],
                     **({"camera": group[:2]} if group else {}),
                     "real": takeover_real(data, frame, me["i"], them["i"])},
        "ghosts": [{"slot": them["slot"], "file": orders, "name": them["name"], "faction": them.get("faction")}],
        "state": os.path.join(_dir("WarRoom", "state"), f"{did}_{ts}.jsonl"), "state_every": STATE_EVERY,
        "session": os.path.join(_dir("WarRoom", "sessions"), f"{did}_{ts}.json"),
        "source": {**ref, "kind": "takeover", "t": frame / 60, "you": me["name"], "you_side": me.get("side"),
                   "them": them["name"], "them_side": them.get("side"), "map": map_name, "length_s": end / 60},
    }
    path = os.path.join(drills, did + ".json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(drill, f, indent=1)
    drill["path"] = path
    return drill


WATCH_VERSION = 1
KEYFRAME = 40                # samples between full snapshots in the viewer's data (every 10 s), so it can jump anywhere


def _draw_kind(o) -> str:
    if o is None:
        return "vehicle"
    k = set(o.kindof)
    if "STRUCTURE" in k:
        return "building"
    if k & {"DOZER", "HARVESTER"}:          # a Chinook gathers: a worker, though it flies
        return "worker"
    if "AIRCRAFT" in k:
        return "air"
    if "INFANTRY" in k:
        return "infantry"
    return "vehicle"


def _replayable(state: dict) -> None:
    """A replay our build drifts from in its first minute shows nothing true: say so instead of drawing it."""
    if state.get("mismatch") and (state.get("end") or 0) < 60 * 60:
        raise ValueError("War Room's copy of the game can't replay this one exactly: it was recorded on another "
                         "GeneralsOnline version, or on another version of the map.")


def watch_data(gd, state: dict) -> dict:
    """The recorded replay in the shape the viewer plays: types, objects and per-sample changes."""
    _replayable(state)
    types, tindex = [], {}

    def tid(name: str) -> int:
        if name not in tindex:
            tindex[name] = len(types)
            o = gd.by_name.get(name) if gd else None
            types.append([name, (o.display if o and o.display else gdm.prettify(name)), _draw_kind(o),
                          (o.cost if o else 0)])
        return tindex[name]

    hdr = state["header"] or {}
    order = [p["i"] for p in hdr.get("players") or []]
    objs = {}
    for oid, (tmpl, pl, first, last) in state["objects"].items():
        objs[str(oid)] = [tid(tmpl), order.index(pl) if pl in order else -1, first, last]
    frames, prev = [], {}
    for k, (fr, rows) in enumerate(state["samples"]):
        cur = {r[0]: r for r in rows}
        frames.append(rows if k % KEYFRAME == 0 else [r for r in rows if prev.get(r[0]) != r])
        prev = cur
    first = state["samples"][0][0] if state["samples"] else 0
    # the ground the game was played on: buildings and ground units (aircraft fly in from off the map)
    ground = {oid for oid, o in objs.items() if types[o[0]][2] != "air"}
    xs = [r[1] for _, rows in state["samples"] for r in rows if str(r[0]) in ground]
    ys = [r[2] for _, rows in state["samples"] for r in rows if str(r[0]) in ground]
    bounds = [min(xs), min(ys), max(xs), max(ys)] if xs else [0, 0, 2000, 2000]
    return {"v": WATCH_VERSION, "fps": hdr.get("fps", 60), "every": hdr.get("every", STATE_EVERY), "first": first,
            "bounds": bounds,
            "end": state["end"], "mismatch": state["mismatch"], "keyframe": KEYFRAME,
            "players": hdr.get("players") or [], "types": types, "objs": objs, "frames": frames}


def _watch_cache(key: str) -> str:
    d = os.path.join(paths.DATA_DIR, "cache", "watch")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"{key}.json.gz")


def watch_pro(app, gid) -> dict:
    """A top player's game from the library, ready for War Room's viewer (made once, then cached)."""
    import gzip
    cache = _watch_cache(f"pro_{gid}")
    if os.path.isfile(cache):
        with gzip.open(cache, "rt", encoding="utf-8") as f:
            return json.load(f)
    game = app.buildlib.game(gid)
    if not game:
        raise ValueError("That game isn't in the library")
    rep = os.path.join(app.buildlib.rep_dir, f"{gid}.rep.gz")
    if not os.path.isfile(rep):
        raise FileNotFoundError("War Room no longer keeps that game's replay")
    data = watch_data(app.gamedata, replay_state(rep, f"pro_{gid}"))
    by_name = {p.get("name"): p for p in game.get("players") or []}
    for p in data["players"]:
        g = by_name.get(p.get("name")) or {}
        p.update({"general": g.get("general"), "won": g.get("won"), "rating": g.get("rating"),
                  "events": (g.get("build") or {}).get("events") or []})
    data.update({"game": {"id": game.get("id"), "map": game.get("map"), "fam": game.get("fam"), "date": game.get("date"),
                          "dur": game.get("dur")},
                 "mapinfo": app.map_info(game.get("map_key"))})
    with gzip.open(cache, "wt", encoding="utf-8") as f:
        json.dump(data, f, separators=(",", ":"))
    return data


def watch_mine(app, rid: str) -> dict:
    """One of your games, ready for War Room's viewer (made once, then cached)."""
    import gzip
    cache = _watch_cache(f"mine_{rid}")
    if os.path.isfile(cache):
        with gzip.open(cache, "rt", encoding="utf-8") as f:
            return json.load(f)
    rep = app.library.source(rid)
    if not rep:
        raise FileNotFoundError("That game's replay file isn't on this PC any more")
    d = app.game_build(rid) or {}
    data = watch_data(app.gamedata, replay_state(rep, f"mine_{rid}"))
    by_name = {p.get("name"): p for p in (d.get("players") or {}).values()}
    for p in data["players"]:
        b = by_name.get(p.get("name")) or {}
        p.update({"general": b.get("general"), "won": b.get("result") == "win" if b.get("result") else None,
                  "events": b.get("events") or []})
    a = app.library.get(rid) or {}
    data.update({"game": {"id": rid, "map": d.get("map") or a.get("map"), "fam": d.get("fam"),
                          "date": a.get("played_at"), "dur": d.get("dur") or a.get("duration_s")},
                 "mapinfo": app.map_info(d.get("map_key"))})
    with gzip.open(cache, "wt", encoding="utf-8") as f:
        json.dump(data, f, separators=(",", ":"))
    return data


def watch_session(app, name: str) -> dict:
    """Your take-over for War Room's viewer: the real game up to the moment, then what you did from there."""
    path = os.path.join(_dir("WarRoom", "sessions"), os.path.basename(name))
    if not os.path.isfile(path):
        raise FileNotFoundError("That session isn't there any more")
    with open(path, encoding="utf-8") as f:
        s = json.load(f)
    drill = None
    if s.get("drill") and os.path.isfile(s["drill"]):
        with open(s["drill"], encoding="utf-8") as f:
            drill = json.load(f)
    st_path = (drill or {}).get("state")
    if not st_path or not os.path.isfile(st_path):
        raise FileNotFoundError("That game wasn't recorded")
    data = watch_data(app.gamedata, _read_state(st_path))
    src, tk = drill.get("source") or {}, drill.get("takeover") or {}
    map_key = None
    if src.get("gid"):
        map_key = (app.buildlib.game(src["gid"]) or {}).get("map_key")
    elif src.get("game"):
        map_key = (app.game_build(src["game"]) or {}).get("map_key")
    for p in data["players"]:
        p["you"] = p.get("name") == tk.get("you_name")
    data.update({"game": {"id": None, "map": src.get("map"), "fam": None, "date": None, "dur": (data["end"] or 0) / 60},
                 "takeover": {"t": (tk.get("frame") or 0) / 60, "you": tk.get("you_name"), "them": tk.get("them_name"),
                              "gid": src.get("gid"), "game": src.get("game"), "title": drill.get("title")},
                 "mapinfo": app.map_info(map_key) if map_key else {}})
    return data


def _at(curve: list, t: float) -> int:
    v = 0
    for x, y in curve:
        if x > t:
            break
        v = y
    return v


def summary(session: dict, drill: dict | None) -> dict:
    """One session against the drill: steps done, how far behind their clock, workers and money at the marks."""
    steps = session.get("steps") or []
    done = [s for s in steps if s.get("your_t") is not None]
    late = [s["your_t"] - s["their_t"] for s in done]
    samples = session.get("samples") or []
    you_w = [[s[0], s[1]] for s in samples]
    you_s = [[s[0], s[2]] for s in samples]
    marks = []
    for m in MARKS:
        if (session.get("length_s") or 0) < m:
            break
        marks.append({"t": m, "workers": _at(you_w, m), "spent": _at(you_s, m),
                      "their_workers": _at((drill or {}).get("their_workers") or [], m),
                      "their_spent": _at((drill or {}).get("their_spent") or [], m)})
    off = []
    for s in done:
        if s.get("their_xy") and s.get("your_xy"):
            off.append(math.dist(s["their_xy"], s["your_xy"]))
    return {"steps": len(steps), "done": len(done), "late_median": sorted(late)[len(late) // 2] if late else None,
            "late_last": late[-1] if late else None, "marks": marks,
            "placed_off_median": sorted(off)[len(off) // 2] if off else None}


def takeover_summary(session: dict, drill: dict | None) -> dict:
    """A take-over against the real game: where both sides stood when you stopped, and where the real game stood
    then. Points are [seconds, your army, theirs, what you lost since the moment, what they lost]."""
    tk = session.get("takeover") or {}
    real = ((drill or {}).get("takeover") or {}).get("real") or []
    samples = tk.get("samples") or []
    last = samples[-1] if samples else None
    at = None
    if last:
        for p in real:
            if p[0] > last[0] + 0.01:
                break
            at = p
    return {"t": tk.get("t"), "live": bool(tk.get("live")), "end": last, "real": at,
            "real_ended": bool(real and last and real[-1][0] < last[0] - 1),
            "played_s": round(last[0] - tk["t"], 1) if last and tk.get("t") is not None else 0}


def sessions(limit: int = 30) -> list[dict]:
    """Your trainer sessions, newest first, each with its drill's title and a summary."""
    out = []
    files = sorted(glob.glob(os.path.join(_dir("WarRoom", "sessions"), "*.json")), key=os.path.getmtime, reverse=True)
    for path in files[:limit]:
        try:
            with open(path, encoding="utf-8") as f:
                s = json.load(f)
            drill = None
            if s.get("drill") and os.path.isfile(s["drill"]):
                with open(s["drill"], encoding="utf-8") as f:
                    drill = json.load(f)
            row = {"file": os.path.basename(path), "when": os.path.getmtime(path), "title": s.get("title"),
                   "length_s": s.get("length_s"), "holograms": s.get("holograms"),
                   "source": (drill or {}).get("source"), "summary": summary(s, drill), "steps": s.get("steps"),
                   "sides": s.get("sides") or [], "ghosts": s.get("ghosts") or []}
            if s.get("takeover"):
                row["takeover"] = takeover_summary(s, drill)
                row["watchable"] = bool((drill or {}).get("state") and os.path.isfile(drill["state"]))
            out.append(row)
        except Exception:
            continue
    return out
