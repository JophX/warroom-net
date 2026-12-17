"""Practice scenarios: a real ranked map and your real start, with the opponent's armies coming at you
when and how top players send theirs in that matchup, so you practice holding them while your economy and
production keep going.

How one plays: start an offline skirmish on the scenario map, alone (no AI needed), with the faction the
map names. Build as in a real game. The civilians are made your enemy, and for each of top players'
first, second and third armies sent into the other half (the median time of their games), a wave of the
same units appears at the other start early enough to cross the middle at that time (spawn_times), and
hunts you. A countdown shows when the next wave sets off. When the last wave is destroyed, or
LAST_WAVE_GRACE_S after it appears, the map shows how it went. The replay is then read like any other game
(Profile._sessions): your economy by 5:00 and whether your factories kept working while the waves were on
you, beside your real games and top players' on that map.

Waves come from profile.schedules: what top players' pushes held (by template name, so the general's own
units), scaled to the typical push size. Jets are left out (with no airfield to land on they don't fight).
Scripts follow the Phase 0 rules (drillmaps): civilian side only, text through map.str, a fresh folder
whenever the file set changes.
"""

from __future__ import annotations

import math
import os
import re
import shutil

from . import drillmaps as dm
from . import maps as mapfile
from . import paths
from .drillmaps import A, C, Script, Group, GE, ENEMIES, ME, FOE, FOE_TEAM
from .features import map_family

VERSION = 1
WAVES = 3
LAST_WAVE_GRACE_S = 240.0       # after the last wave arrives, the scenario ends this long later at the latest
WAVE_WINDOW_S = 120.0           # a wave counts as "on you" from when it appears until this long after (walk and fight)
SPAWN_SPACING = 28.0
SPAWN_AHEAD = 150.0             # waves appear this far in front of the other start, toward you
MIN_SPAWN_S = 30.0
SLOW_DEFAULT = 30.0             # speed assumed for a unit whose locomotor isn't known
MIN_SHARE = 0.12                # unit types under this share of a wave's units are left out
JET = re.compile(r"Jet|B52|Aurora", re.I)


def _short(fam: str) -> str:
    return " ".join(w.capitalize() for w in fam.split())


def find_map(fam: str) -> str | None:
    """The newest map folder in your Maps folder for a map family ("vendetta" -> "[RANK] Vendetta ZH v1")."""
    root = os.path.join(paths.zh_user_dir(), "Maps")
    best = None
    for name in os.listdir(root):
        if map_family(name) != fam or name.startswith("WR "):
            continue
        p = os.path.join(root, name, name + ".map")
        if not os.path.isfile(p):
            continue
        key = (name.lower().startswith("[rank]"), os.path.getmtime(p))
        if best is None or key > best[0]:
            best = (key, name)
    return best[1] if best else None


def _starts(ck: dm.Chunky) -> dict:
    """Start waypoints by number: {1: (x, y), 2: (x, y)}."""
    out = {}
    for _name, _ver, _whole, body in ck.sub(ck.get("ObjectsList")[2]):
        r = mapfile._Reader(body)
        x, y, _z, _a, _f = r.f32(), r.f32(), r.f32(), r.f32(), r.i32()
        t = r.astr()
        if "Waypoint" not in t:
            continue
        props = {k: v for k, _, v in dm.read_dict(r, ck.names)}
        m = re.fullmatch(r"Player_(\d)_Start", str(props.get("waypointName", "")))
        if m:
            out[int(m.group(1))] = (x, y)
    return out


_SPEEDS: dict[str, float] = {}


def speeds(gd=None) -> dict[str, float]:
    """Ground speed per unit template (its normal locomotor), from the game data; kept for later calls."""
    if gd is None:
        return _SPEEDS
    by_name = {o.name: o for o in gd.by_id.values()}
    out = {}
    for o in by_name.values():
        cur, seen = o, set()
        while cur and not cur.locomotor and cur.parent and cur.parent not in seen:
            seen.add(cur.parent)
            cur = by_name.get(cur.parent)
        loco = gd.locomotors.get(cur.locomotor) if cur and cur.locomotor else None
        if loco and loco.get("speed"):
            out[o.name] = float(loco["speed"])
    _SPEEDS.clear()
    _SPEEDS.update(out)
    return _SPEEDS


def wave_units(wave: dict, size: int | None = None) -> list[tuple[str, str, int]]:
    """(template, display name, count) for one wave: the units top players' pushes held, scaled to the
    typical push size, without jets and without the rare extras."""
    units = [(n, k, t) for n, k, t in wave.get("units") or [] if t and not JET.search(t)]
    total = sum(k for _, k, _ in units)
    if not total:
        return []
    size = int(size or round(wave.get("size_p50") or 4))
    kept = [(n, k, t) for n, k, t in units if k / total >= MIN_SHARE] or units[:1]
    kt = sum(k for _, k, _ in kept)
    out = []
    for n, k, t in kept:
        c = max(1, round(size * k / kt))
        out.append((t, n, c))
    return out


def plan(sched: dict, waves: int = WAVES) -> list[dict]:
    """The waves of a scenario: when each comes and what it holds."""
    out = []
    last_t = 0.0
    for w in (sched.get("waves") or [])[:waves]:
        units = wave_units(w)
        if not units:
            continue
        t = max(float(w["t_p50"]), last_t + 60.0)            # never two waves on top of each other
        out.append({"t": round(t), "units": units, "games": w["games"], "side": (w.get("sides") or [["middle"]])[0][0]})
        last_t = t
    return out


def spawn_times(waves: list[dict], starts: dict) -> None:
    """When each wave appears: earlier than top players' push by the time its slowest unit needs from
    where it appears to the middle of the map, so it crosses the middle when theirs did (their armies
    usually wait forward). Kept in order and apart."""
    half = max(0.0, math.dist(starts[1], starts[2]) / 2 - SPAWN_AHEAD) if 1 in starts and 2 in starts else 0.0
    last = -1e9
    for w in waves:
        slow = min([_SPEEDS[t] for t, _, _ in w["units"] if _SPEEDS.get(t)] or [SLOW_DEFAULT])
        at = max(MIN_SPAWN_S, w["t"] - half / slow, last + MIN_SPAWN_S)
        w["spawn"] = round(min(at, w["t"]))
        last = w["spawn"]


def _spawn_points(origin: tuple, toward: tuple, n: int) -> list[tuple[float, float]]:
    """A small block of spawn spots SPAWN_AHEAD in front of the other start, facing your base."""
    dx, dy = toward[0] - origin[0], toward[1] - origin[1]
    d = math.hypot(dx, dy) or 1.0
    ux, uy = dx / d, dy / d
    lx, ly = -uy, ux
    cx, cy = origin[0] + ux * SPAWN_AHEAD, origin[1] + uy * SPAWN_AHEAD
    cols = max(1, math.ceil(math.sqrt(n)))
    pts = []
    for i in range(n):
        r, c = divmod(i, cols)
        off = (c - (cols - 1) / 2) * SPAWN_SPACING
        pts.append((cx + lx * off - ux * r * SPAWN_SPACING, cy + ly * off - uy * r * SPAWN_SPACING))
    return pts


def _at(w: dict) -> float:
    return w.get("spawn", w["t"])


def groups(ck: dm.Chunky, sides: list, waves: list[dict], starts: dict, title: str) -> tuple[list, dict]:
    """The scenario's scripts (civilian side) and its map.str strings."""
    from .phase0 import ground_z
    ready = C("FLAG", "wr_ready", 1)
    strings = {}

    def text(label: str, value: str) -> str:
        strings[label] = value
        return label

    intro = text("WR practice intro", title.upper())
    done_l = text("WR practice done", "PRACTICE DONE - QUIT, AND WAR ROOM'S TRAINING PAGE SHOWS YOUR WORKERS, MONEY AND FACTORIES")
    next_l = text("WR next wave", "Next wave sets off:")
    held_l = text("WR waves held", f"Waves destroyed (of {len(waves)}):")
    setup_acts = [
        A("PLAYER_RELATES_PLAYER", FOE, ME, ENEMIES),
        A("PLAYER_RELATES_PLAYER", ME, FOE, ENEMIES),
        A("SET_COUNTER", "S0", 0),
        A("SET_MILLISECOND_TIMER", "wr_tick", 1.0),
        A("SET_MILLISECOND_TIMER", "wr_next", float(_at(waves[0]))),
        A("DISPLAY_COUNTDOWN_TIMER", "wr_next", next_l),
        A("SET_FLAG", "wr_ready", 1),
    ]
    for k, w in enumerate(waves):
        setup_acts.append(A("SET_COUNTER", f"S{k + 1}", 0))
        setup_acts.append(A("SET_MILLISECOND_TIMER", f"wr_w{k}", float(_at(w))))
    setup = Group("WR0 Setup", [
        Script("WR intro", [C("CONDITION_TRUE")], [A("SHOW_MILITARY_CAPTION", intro, 15000)], once=True),
        Script("WR setup", [C("CONDITION_TRUE")], setup_acts, once=True,
               comment="Civilians become your enemy; the wave timers start."),
    ])
    gs = [Group("WR AI", [dm.idle_ai(sides)]), setup]
    for k, w in enumerate(waves):
        names = [f"W{k + 1}U{i + 1}" for i in range(sum(c for _, _, c in w["units"]))]
        flat = [t for t, _, c in w["units"] for _ in range(c)]
        spawn_scripts = []
        for start, other in ((1, 2), (2, 1)):
            if start not in starts or other not in starts:
                continue
            pts = _spawn_points(starts[other], starts[start], len(names))
            ang = math.atan2(starts[start][1] - starts[other][1], starts[start][0] - starts[other][0])
            acts = [A("UNIT_SPAWN_NAMED_LOCATION_ORIENTATION", n, t, FOE_TEAM, (x, y, ground_z(ck, x, y)), ang)
                    for n, t, (x, y) in zip(names, flat, pts)]
            acts += [A("NAMED_HUNT", n) for n in names]
            acts += [A("SET_FLAG", f"wr_w{k}_on", 1)]
            if k + 1 < len(waves):
                acts.append(A("SET_MILLISECOND_TIMER", "wr_next", float(_at(waves[k + 1]) - _at(w))))
            else:
                acts.append(A("HIDE_COUNTER", "wr_next"))
                acts.append(A("SET_MILLISECOND_TIMER", "wr_end", LAST_WAVE_GRACE_S))
            spawn_scripts.append(Script(f"WR wave {k + 1} from start {other}",
                                        [ready, C("TIMER_EXPIRED", f"wr_w{k}"), C("START_POSITION_IS", ME, start)],
                                        acts, once=True,
                                        comment=f"You started at {start}: the wave comes from start {other}."))
        alive = [[C("FLAG", f"wr_w{k}_on", 1), C("FLAG", f"wr_w{k}_done", 0), C("FLAG", "wr_over", 0), C("NAMED_NOT_DESTROYED", n),
                  C("TIMER_EXPIRED", "wr_tick")] for n in names]
        cleared = [C("FLAG", f"wr_w{k}_on", 1), C("FLAG", f"wr_w{k}_done", 0)] + [C("NAMED_DESTROYED", n) for n in names]
        gs.append(Group(f"WR{k + 1} Wave {k + 1}", spawn_scripts + [
            Script(f"WR wave {k + 1} second", alive, [A("INCREMENT_COUNTER", 1, f"S{k + 1}")],
                   comment="One more second with this wave alive."),
            Script(f"WR wave {k + 1} destroyed", cleared, [A("SET_FLAG", f"wr_w{k}_done", 1), A("INCREMENT_COUNTER", 1, "S0")],
                   once=True),
        ]))
        strings[f"WR wave {k + 1} time"] = f"Wave {k + 1} ({', '.join(f'{n} x{c}' for _, n, c in w['units'])}): seconds to destroy"
    all_done = [C("FLAG", f"wr_w{k}_done", 1) for k in range(len(waves))]
    finish = [*[A("DISPLAY_COUNTER", f"S{k + 1}", f"WR wave {k + 1} time") for k in range(len(waves))],
              A("DISPLAY_COUNTER", "S0", held_l), A("SHOW_MILITARY_CAPTION", done_l, 60000)]
    gs.append(Group("WR9 Done", [
        Script("WR all destroyed", [ready] + all_done, finish + [A("SET_FLAG", "wr_over", 1)], once=True),
        Script("WR time up", [ready, C("TIMER_EXPIRED", "wr_end"), C("FLAG", "wr_over", 0)], finish + [A("SET_FLAG", "wr_over", 1)],
               once=True, comment="The last wave has had its time: show how far you got."),
        # last of all, so every group above saw the beat expire this frame before it starts again
        Script("WR tick", [ready, C("TIMER_EXPIRED", "wr_tick")], [A("SET_MILLISECOND_TIMER", "wr_tick", 1.0)],
               comment="A one-second beat for the clear-time counters."),
    ]))
    return gs, strings


def list_built() -> list[dict]:
    """The practice maps in your Maps folder, newest first, with what each holds."""
    import json
    root = os.path.join(paths.zh_user_dir(), "Maps")
    out = []
    try:
        names = os.listdir(root)
    except OSError:
        return out
    for name in names:
        meta = os.path.join(root, name, "warroom.json")
        if not name.startswith("WR Practice ") or not os.path.isfile(meta):
            continue
        try:
            with open(meta, "r", encoding="utf-8") as f:
                m = json.load(f)
        except Exception:
            continue
        m["made"] = os.path.getmtime(meta)
        m["list_name"] = f"{name} ({len(m.get('starts') or {}) or 2})"
        out.append(m)
    return sorted(out, key=lambda m: -m["made"])


def build(sched: dict, out_root: str | None = None) -> dict:
    """Write a practice map for one schedule (profile.schedules entry) into your Maps folder."""
    from .phase0 import ground_z  # noqa: F401  (heights for spawns)
    fam, att, dfd = sched["fam"], sched["attacker"], sched["defender"]
    base = find_map(fam)
    if not base:
        raise FileNotFoundError(f"No map for {fam} in your Maps folder")
    waves = plan(sched)
    if not waves:
        raise ValueError("Top players' games don't say enough about this matchup's pushes yet")
    maps_dir = os.path.join(paths.zh_user_dir(), "Maps")
    with open(os.path.join(maps_dir, base, base + ".map"), "rb") as f:
        ck = dm.Chunky(f.read())
    starts = _starts(ck)
    if len(starts) != 2:
        raise ValueError(f"{base} isn't a two-player map")
    spawn_times(waves, starts)
    sides, prefix, lists, civ = dm.script_lists(ck)
    first = waves[0]["t"]
    title = (f"Practice: hold {att}'s pushes on {_short(fam)}. Play {dfd}, alone. "
             f"The first wave reaches the middle at {int(first // 60)}:{int(first % 60):02d}, as top players' does.")
    gs, strings = groups(ck, sides, waves, starts, title)
    bodies = [body for _, _, _, body in lists]
    subs = ck.sub(bodies[civ])                                  # the map's own scripts stay
    bodies[civ] = (b"".join(c[2] for c in subs if c[0] == "Script") + b"".join(c[2] for c in subs if c[0] != "Script")
                   + b"".join(dm._group_chunk(ck, g) for g in gs))
    dm.set_script_lists(ck, prefix, bodies, sides, civ)
    folder = f"WR Practice {_short(fam)} {dfd} vs {att}"
    out_dir = os.path.join(out_root or maps_dir, folder)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, folder + ".map"), "wb") as f:
        f.write(ck.write())
    own_str = os.path.join(maps_dir, base, "map.str")
    with open(os.path.join(out_dir, "map.str"), "w", encoding="latin-1", newline="\r\n") as f:
        if os.path.isfile(own_str):                              # the base map's own strings (its intro caption)
            f.write(open(own_str, encoding="latin-1").read().replace("\r\n", "\n").rstrip() + "\n\n")
        for label, value in strings.items():
            f.write(f'{label}\n"{value}"\nEnd\n\n')
    own_ini = os.path.join(maps_dir, base, "map.ini")
    if os.path.isfile(own_ini):                                  # the base map's own rules (ranked maps ship some)
        shutil.copyfile(own_ini, os.path.join(out_dir, "map.ini"))
    tga = os.path.join(maps_dir, base, base + ".tga")
    if os.path.isfile(tga):
        shutil.copyfile(tga, os.path.join(out_dir, folder + ".tga"))
    meta = {"v": VERSION, "folder": folder, "base": base, "fam": fam, "money": sched.get("money") or "normal",
            "attacker": att, "defender": dfd,
            "waves": waves, "starts": {k: list(v) for k, v in starts.items()}, "games": sched.get("games")}
    import json
    with open(os.path.join(out_dir, "warroom.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    return {"dir": out_dir, **meta}
