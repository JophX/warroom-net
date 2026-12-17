"""How a player handles pressure, read from both players' orders in a finished replay.

Everything is measured the same way for you and for top players, so a difference is a difference in play:

- pressure: the stretches when the opponent's army is ordered into your half of the map (your base or your
  side of it) or onto your units. A replay holds orders, not positions: a window opens when the order is
  given and stays open PRESSURE_HOLD_S after the last one, which covers the walk and the fight.
- production under pressure: how much of the time the factories you're using stand empty while you're
  pressured, beside the same number when you're not. Champions keep the two close (the blueprint's
  "multi-queue discipline"). Counted per production building from its first unit to its last, with build
  times from the game data, so a factory you stopped using (or lost) isn't counted as idle afterwards.
- macro under pressure: the share of your orders that build, queue, research or set rally points while
  you're pressured, beside the same share when you're not.
- anti-air answer: once the opponent starts an aircraft, how long until you start anything that hits air
  (0 when you already had it).
- pushes: the opponent's first armies into your half (up to MAX_PUSHES): when each was sent, what it was
  (display and template names) and which way - the pressure schedule practice scenarios are built from.

Selections are tracked exactly like the build-order reader does (control groups included), and units are
told apart the same way: workers by what they do, buildings by what they make, army by elimination.
"""

from __future__ import annotations

import math

from . import buildorder

VERSION = 2
PRESSURE_HOLD_S = 30.0          # a window stays open this long after the last order into your half
MIN_PUSH_UNITS = 2              # one unit walking over is a scout, not pressure
MAX_PUSHES = 4                  # pushes kept per game (the pressure schedule practice scenarios use)
LOCATED_ORDERS = {1068, 1069, 1070, 1071, 1072, 1061}  # move, attack-move, force-move, waypoint, guard, fire at ground
TARGET_ORDERS = {1059, 1060}    # attack / force-attack an object
ARMY_ORDERS = LOCATED_ORDERS | TARGET_ORDERS | {1074, 1075}         # + stop, scatter
MACRO_ORDERS = {1047, 1045, 1049, 1050, 1044, 1043, 1064, 1065, 1052}  # queue unit/upgrade, build, science, rally, repair, resume, sell
SELECTION = {1001, 1002, 1003, 1004}


# ---------------------------------------------------------------------- selections
class Selection:
    """The current selection and control groups of one player, from their orders."""

    def __init__(self):
        self.sel: list[int] = []
        self.teams: dict[int, list[int]] = {}

    def update(self, c) -> bool:
        """Apply a selection or control-group order; True when `c` was one."""
        typ = c.type
        if typ in (1001, 1002):
            ids = [v for at, v in c.args if at == 3]
            self.sel = ids if bool(c.first(2)) else self.sel + [i for i in ids if i not in self.sel]
        elif typ == 1003:
            self.sel = []
        elif typ == 1004:
            rm = {v for at, v in c.args if at == 3}
            self.sel = [i for i in self.sel if i not in rm]
        elif 1006 <= typ <= 1015:
            self.teams[typ - 1006] = list(self.sel)
        elif 1016 <= typ <= 1025:
            self.sel = list(self.teams.get(typ - 1016, []))
        elif 1026 <= typ <= 1035:
            self.sel = self.sel + [i for i in self.teams.get(typ - 1026, []) if i not in self.sel]
        else:
            return False
        return True


# ---------------------------------------------------------------------- intervals
def _merge(iv: list) -> list:
    out = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def _overlap(iv: list, windows: list) -> float:
    """Total length of `iv` (merged intervals) inside `windows` (merged intervals)."""
    total, j = 0.0, 0
    for a, b in iv:
        while j < len(windows) and windows[j][1] <= a:
            j += 1
        k = j
        while k < len(windows) and windows[k][0] < b:
            total += max(0.0, min(b, windows[k][1]) - max(a, windows[k][0]))
            k += 1
    return total


def _length(iv: list) -> float:
    return sum(b - a for a, b in iv)


def _clip(iv: list, lo: float, hi: float) -> list:
    return [[max(a, lo), min(b, hi)] for a, b in iv if min(b, hi) > max(a, lo)]


# ---------------------------------------------------------------------- one player's orders
def _production(cmds, table, workers: set, structures: set, fps: float) -> tuple[dict, list]:
    """Army production lanes (producer id -> busy intervals) and the queued army units, with an
    estimated finish time each (the same estimate the build-order reader uses)."""
    sel = Selection()
    busy_until: dict = {}
    lanes: dict = {}
    queued: list[dict] = []
    for c in cmds:
        if sel.update(c):
            continue
        if c.type != 1047:
            continue
        ints = c.ints()
        o = table.obj(ints[0]) if ints else None
        if not o or {"HARVESTER", "DOZER"} & set(o.get("kind") or []):
            continue
        t = c.frame / fps
        lane = sel.sel[0] if sel.sel else None
        start = max(t, busy_until.get(lane, 0.0))
        end = start + float(o.get("time") or 10.0)
        busy_until[lane] = end
        lanes.setdefault(lane, []).append([start, end])
        queued.append({"t": t, "name": buildorder._name(o, ints[0]), "worker": False, "cancelled": False, "done": end,
                       "kind": set(o.get("kind") or []), "obj": o.get("name")})
    return lanes, queued


def _known_ids(cmds) -> set:
    """Every object id a player ever selected: their units and buildings (attack orders on these are pressure)."""
    sel = Selection()
    ids = set()
    for c in cmds:
        if sel.update(c):
            ids.update(sel.sel)
    return ids


def _match(new: list[int], seen: dict, queued: list, t: float):
    """buildorder._assign's rule (ids grow with creation; only finished units match), keeping the queued
    item itself so a push can be told by template name as well as by display name."""
    for i in sorted(new):
        if i in seen:
            continue
        free = [q for q in queued if not q.get("matched") and not q["cancelled"] and t - 150 <= q["done"] <= t + 8]
        if not free:
            seen[i] = None
            continue
        q = min(free, key=lambda q: q["done"])
        q["matched"] = True
        seen[i] = q


def _units(ids: list[int], seen: dict) -> list:
    """[[display name, count, template]] for the identified units, most first; unknown ones as "unit"."""
    c, tmpl = {}, {}
    for i in ids:
        q = seen.get(i)
        name = q["name"] if q else "unit"
        c[name] = c.get(name, 0) + 1
        if q:
            tmpl[name] = q.get("obj")
    return [[n, k, tmpl.get(n)] for n, k in sorted(c.items(), key=lambda kv: -kv[1])]


def _pressure(opp_cmds, table, geo, mine: set, opp_workers: set, opp_structures: set, opp_queued: list,
              fps: float) -> tuple[list, list]:
    """Windows when the opponent sends army into your half or onto your units, and their first pushes
    (a push is an army ordered into your half after PRESSURE_HOLD_S without one)."""
    sel = Selection()
    seen: dict[int, dict | None] = {}
    ordered: set[int] = set()
    windows, pushes = [], []
    last_push = -1e9
    for c in opp_cmds:
        if sel.update(c):
            continue
        typ = c.type
        if typ not in LOCATED_ORDERS and typ not in TARGET_ORDERS:
            continue
        army = [i for i in sel.sel if i not in opp_workers and i not in opp_structures]
        if not army:
            continue
        t = c.frame / fps
        new = [i for i in army if i not in ordered]
        if new:
            _match(new, seen, opp_queued, t)
            ordered.update(new)
        hit = False
        where = None
        if typ in LOCATED_ORDERS:
            loc = c.first(6)
            if loc is not None and len(army) >= MIN_PUSH_UNITS:
                depth, side = geo.part(loc[0], loc[1])
                if depth in ("base", "your"):
                    hit, where = True, (depth, side, round(loc[0]), round(loc[1]))
        else:
            target = c.first(3)
            if target is not None and target in mine:
                hit = True
        if not hit:
            continue
        windows.append([t, t + PRESSURE_HOLD_S])
        if where is not None and t - last_push >= PRESSURE_HOLD_S and len(pushes) < MAX_PUSHES:
            pushes.append({"t": round(t, 1), "units": _units(army, seen), "n": len(army),
                           "depth": where[0], "side": where[1] or "middle", "x": where[2], "y": where[3]})
        if where is not None:
            last_push = t
    return _merge(windows), pushes


def _aa_answer(cmds, opp_queued, table, aa_names: set, fps: float, end: float) -> dict | None:
    """Their first aircraft, and your first anything that hits air."""
    air = next((q for q in opp_queued if "AIRCRAFT" in q["kind"] and "HARVESTER" not in q["kind"]
                and "DRONE" not in q["kind"]), None)
    if not air:
        return None
    t_air = air["t"]
    first_aa = None
    for c in cmds:
        if c.type not in (1047, 1049, 1050):
            continue
        ints = c.ints()
        o = table.obj(ints[0]) if ints else None
        if o and o.get("name") in aa_names:
            first_aa = c.frame / fps
            break
    out = {"t_air": round(t_air, 1), "air": air["name"]}
    if first_aa is not None and first_aa <= t_air:
        out["s"] = 0.0
    elif first_aa is not None:
        out["s"] = round(first_aa - t_air, 1)
    elif end - t_air >= 120:
        out["s"] = None
        out["never"] = True
    else:
        return None                     # the game ended too soon after to say
    return out


def player(rep, a: dict, table, p: dict, q: dict, geo, aa_names: set) -> dict:
    """Pressure features of player `p` against opponent `q` in one game."""
    fps = a.get("logic_fps") or 30
    mine_cmds = [c for c in rep.commands if c.player == p["engine"]]
    opp_cmds = [c for c in rep.commands if c.player == q["engine"]]
    workers, structures, _ = buildorder._classify(mine_cmds, table)
    o_workers, o_structures, _ = buildorder._classify(opp_cmds, table)
    lanes, _queued = _production(mine_cmds, table, workers, structures, fps)
    _o_lanes, o_queued = _production(opp_cmds, table, o_workers, o_structures, fps)
    end = min(float(a.get("duration_s") or 0), float(p.get("active_s") or a.get("duration_s") or 0))
    mine = _known_ids(mine_cmds)
    windows, pushes = _pressure(opp_cmds, table, geo, mine, o_workers, o_structures, o_queued, fps)
    windows = _clip(windows, 0.0, end)
    out = {"v": VERSION, "end": round(end), "pressure_s": round(_length(windows)), "windows": len(windows),
           "first_push": pushes[0] if pushes else None, "pushes": pushes}
    out.update(_measure(mine_cmds, lanes, windows, end, fps))
    if aa_names:                                    # without the game data nothing is known to hit air
        aa = _aa_answer(mine_cmds, o_queued, table, aa_names, fps, end)
        if aa:
            out["aa"] = aa
    return out


def practice(rep, a: dict, table, p: dict, windows: list) -> dict:
    """The same numbers for a practice session, where the pressure windows are the scripted waves'
    (there is no opponent's orders to read them from)."""
    fps = a.get("logic_fps") or 30
    cmds = [c for c in rep.commands if c.player == p["engine"]]
    workers, structures, _ = buildorder._classify(cmds, table)
    lanes, _queued = _production(cmds, table, workers, structures, fps)
    end = min(float(a.get("duration_s") or 0), float(p.get("active_s") or a.get("duration_s") or 0))
    windows = _clip(_merge([list(w) for w in windows]), 0.0, end)
    out = {"v": VERSION, "end": round(end), "pressure_s": round(_length(windows)), "windows": len(windows)}
    out.update(_measure(cmds, lanes, windows, end, fps))
    return out


def _measure(mine_cmds, lanes: dict, windows: list, end: float, fps: float) -> dict:
    """Factories' empty share and the building share of your orders, inside and outside `windows`."""
    out = {}
    # production: per lane, from its first unit to its last
    busy_in = busy_out = span_in = span_out = 0.0
    for lane, iv in lanes.items():
        iv = _clip(_merge(iv), 0.0, end)
        if not iv:
            continue
        span = [[iv[0][0], iv[-1][1]]]
        s_in = _overlap(span, windows)
        b_in = _overlap(iv, windows)
        span_in += s_in
        busy_in += b_in
        span_out += _length(span) - s_in
        busy_out += _length(iv) - b_in
    out["prod_span_in"], out["prod_span_out"] = round(span_in), round(span_out)
    if span_in >= 20:
        out["idle_in"] = round(1 - busy_in / span_in, 3)
    if span_out >= 60:
        out["idle_out"] = round(1 - busy_out / span_out, 3)

    # orders: how much of what you do builds and queues, inside and outside pressure
    macro_in = army_in = macro_out = army_out = 0
    for c in mine_cmds:
        t = c.frame / fps
        if t > end or c.type in SELECTION:
            continue
        inside = any(w0 <= t < w1 for w0, w1 in windows)
        if c.type in MACRO_ORDERS:
            if inside:
                macro_in += 1
            else:
                macro_out += 1
        elif c.type in ARMY_ORDERS:
            if inside:
                army_in += 1
            else:
                army_out += 1
    if macro_in + army_in >= 10:
        out["macro_in"] = round(macro_in / (macro_in + army_in), 3)
    if macro_out + army_out >= 20:
        out["macro_out"] = round(macro_out / (macro_out + army_out), 3)
    out["orders_in"], out["orders_out"] = macro_in + army_in, macro_out + army_out
    return out


def game(rep, a: dict, table, mapinfo: dict | None, aa_names: set) -> dict:
    """Pressure features of both players in a 1v1, keyed by slot. Empty for other modes."""
    active = [p for p in a["players"] if not p["observer"] and p["engine"] is not None]
    if len(active) != 2:
        return {}
    homes = buildorder.bases(rep, a, mapinfo)
    out = {}
    for p, q in ((active[0], active[1]), (active[1], active[0])):
        if p["engine"] not in homes:
            continue
        geo = buildorder.Geo(mapinfo, homes[p["engine"]], homes.get(q["engine"]))
        try:
            out[str(p["slot"])] = player(rep, a, table, p, q, geo, aa_names)
        except Exception as e:                       # one odd replay must not stop a whole library read
            out[str(p["slot"])] = {"v": VERSION, "error": str(e)[:200]}
    return out


# ---------------------------------------------------------------------- what hits air
_AA: set | None = None


def aa_names(gd) -> set:
    """Object names whose default weapons can hit aircraft and do real damage. Upgrade-only anti-air
    (the Humvee's TOW) doesn't count, nor do dummy weapons."""
    global _AA
    if _AA is not None and gd is None:
        return _AA
    out = set()
    if gd is not None:
        for name, o in gd.by_name.items():
            for cond, slots in o.weapon_sets or []:
                if (cond or "NONE").strip().upper() != "NONE":
                    continue
                for w in (slots or {}).values():
                    wd = gd.weapons.get(w)
                    if wd and wd.get("anti_air") and (wd.get("damage") or 0) > 1:
                        out.add(name)
                        break
                if name in out:
                    break
        _AA = out
    return out
