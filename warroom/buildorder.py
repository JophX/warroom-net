"""Build orders as a player tells them: what came out of which building, where it was placed, where
the workers and the first units went, and which promotions were taken, in order, with the time.

Everything comes from the orders in a finished replay, read against the map file: the game numbers
the map's objects in a fixed order (maps.object_ids), so "dock at object 233" becomes "workers to the
supplies on your left" and "special power 42 at object 17" becomes "capture the oil derrick on your
right". Places are said from the player's own point of view (facing the enemy base), so a build
from either start position reads the same way.
"""

from __future__ import annotations

import math
from collections import Counter

from .analysis import clock

OPENING_S = 600            # orders kept in full for the first ten minutes
MERGE_QUEUE_S = 4.0        # "Worker x3" when queued in a burst
CAPTURE = "CAPTURE_BUILDING"
PUSH_GAP_S = 25.0          # an army heading to the enemy's side again after this long is a new push

ORDER_WORDS = {1068: "move", 1069: "attack-move", 1070: "force-move", 1071: "waypoint", 1072: "guard",
               1061: "fire at the ground"}
WORKER_ORDERS = {1049, 1050, 1064, 1065, 1067}       # construct, wall, repair, resume building, dock


# ---------------------------------------------------------------------------------------- places
class Geo:
    """Says where a point is from one player's point of view (facing the enemy base)."""

    def __init__(self, mapinfo: dict | None, base: tuple, enemy: tuple | None):
        self.m = mapinfo or {}
        self.base = (float(base[0]), float(base[1]))
        if enemy is None or math.dist(base, enemy) < 1:
            play = self.m.get("play") or {}
            cx = play.get("x1", base[0] * 2) / 2
            cy = play.get("y1", base[1] * 2) / 2
            enemy = (2 * cx - base[0], 2 * cy - base[1])        # the far side, through the centre
        self.enemy = (float(enemy[0]), float(enemy[1]))
        self.L = max(400.0, math.dist(self.base, self.enemy))
        self.ux, self.uy = (self.enemy[0] - self.base[0]) / self.L, (self.enemy[1] - self.base[1]) / self.L
        self.lx, self.ly = -self.uy, self.ux                     # to your left, facing the enemy
        self.base_r = max(420.0, 0.22 * self.L)
        self.field_names = self._name_fields()
        self.tech_names = self._name_tech()

    def _rel(self, x, y):
        dx, dy = x - self.base[0], y - self.base[1]
        return (dx * self.ux + dy * self.uy) / self.L, (dx * self.lx + dy * self.ly) / self.L

    def part(self, x, y) -> tuple[str, str]:
        """(depth, side): depth is base / your / middle / enemy / enemy base; side is left, right or ''."""
        if math.dist((x, y), self.base) < self.base_r:
            return "base", ""
        if math.dist((x, y), self.enemy) < self.base_r:
            return "enemy base", ""
        s, o = self._rel(x, y)
        side = "left" if o > 0.16 else "right" if o < -0.16 else ""
        depth = "your" if s < 0.4 else "enemy" if s > 0.6 else "middle"
        return depth, side

    def area(self, x, y) -> str:
        """A destination: 'your side (left)', 'the middle', 'the enemy base'..."""
        depth, side = self.part(x, y)
        if depth == "base":
            return "your base"
        if depth == "enemy base":
            return "the enemy base"
        if depth == "your":
            return f"your side ({side})" if side else "in front of your base"
        if depth == "enemy":
            return f"the enemy side ({side})" if side else "in front of the enemy base"
        return f"the middle ({side})" if side else "the middle"

    def _thing(self, what: str, x, y) -> str:
        """'the supplies on your left', 'the oil derrick in the middle (right)'..."""
        depth, side = self.part(x, y)
        if depth == "base":
            return f"the {what} in your base"
        if depth == "enemy base":
            return f"the {what} in the enemy base"
        if depth == "your":
            return f"the {what} on your {side}" if side else f"the {what} in front of your base"
        if depth == "enemy":
            return f"the {what} on the enemy side ({side})" if side else f"the {what} in front of the enemy base"
        return f"the {what} in the middle ({side})" if side else f"the middle {what}"

    def in_base(self, x, y) -> str:
        """Where in the base: toward the enemy, behind, or to a side."""
        dx, dy = x - self.base[0], y - self.base[1]
        if math.hypot(dx, dy) < 90:
            return "next to the Command Center"
        a = math.degrees(math.atan2(dx * self.lx + dy * self.ly, dx * self.ux + dy * self.uy))
        if -50 <= a <= 50:
            return "front of base"
        if a >= 130 or a <= -130:
            return "back of base"
        return "left side of base" if a > 0 else "right side of base"

    def _unique(self, names: dict, items: list, key):
        used = Counter(names.values())
        for n, k in used.items():
            if k > 1:
                group = sorted([it for it in items if names[key(it)] == n],
                               key=lambda it: math.dist((it["x"], it["y"]), self.base))
                for j, it in enumerate(group):
                    names[key(it)] = f"{n}, {'nearer' if j == 0 else 'farther' if j == len(group) - 1 else 'next'}"

    def _name_fields(self) -> dict:
        fields = self.m.get("fields") or []
        names = {}
        if not fields:
            return names
        mine = min(fields, key=lambda f: math.dist((f["x"], f["y"]), self.base))
        theirs = min(fields, key=lambda f: math.dist((f["x"], f["y"]), self.enemy))
        for f in fields:
            p = (f["x"], f["y"])
            if f is mine and math.dist(p, self.base) < 0.45 * self.L:
                names[f["i"]] = "your main supplies"
            elif f is theirs and math.dist(p, self.enemy) < 0.45 * self.L:
                names[f["i"]] = "the enemy's main supplies"
            else:
                names[f["i"]] = self._thing("supplies", *p)
        self._unique(names, fields, lambda f: f["i"])
        return names

    def _name_tech(self) -> dict:
        techs = self.m.get("tech") or []
        names = {(t["x"], t["y"]): self._thing(t["kind"], t["x"], t["y"]) for t in techs}
        self._unique(names, techs, lambda t: (t["x"], t["y"]))
        return names

    def landmark(self, x, y, reach: float = 230) -> str | None:
        best, bd = None, reach
        for f in self.m.get("fields") or []:
            d = math.dist((x, y), (f["x"], f["y"]))
            if d < bd:
                best, bd = self.field_names.get(f["i"]), d
        for t in self.m.get("tech") or []:
            d = math.dist((x, y), (t["x"], t["y"]))
            if d < min(bd, 170):
                best, bd = self.tech_names.get((t["x"], t["y"])), d
        return best

    def where(self, x, y) -> str:
        """A destination, by its landmark when there is one."""
        return self.landmark(x, y) or self.area(x, y)

    def placed(self, x, y, supply_building: bool) -> str:
        """Where a building went: supply buildings by their supplies, others by the part of the base."""
        lm = self.landmark(x, y, 330 if supply_building else 160)
        if supply_building and lm:
            return lm
        if math.dist((x, y), self.base) < self.base_r:
            return self.in_base(x, y)
        return lm or self.area(x, y)

    def field_of(self, oid) -> dict | None:
        for f in self.m.get("fields") or []:
            if oid in f["ids"]:
                return f
        return None

    def tech_of(self, oid) -> dict | None:
        if oid is None:
            return None
        for t in self.m.get("tech") or []:
            if t.get("id") == oid:
                return t
        return None


# ---------------------------------------------------------------------------------------- reading
def bases(rep, a: dict, mapinfo: dict | None) -> dict:
    """Engine player -> where their base is: the start position nearest their first buildings."""
    first = {}
    for c in rep.commands:
        if c.type == 1049 and c.player not in first:
            loc = c.first(6)
            if loc:
                first[c.player] = (loc[0], loc[1])
    starts = [tuple(v) for v in ((mapinfo or {}).get("starts") or {}).values()]
    out = {}
    for p in a["players"]:
        if p["observer"] or p["engine"] is None:
            continue
        f = first.get(p["engine"])
        if f and starts:
            out[p["engine"]] = min(starts, key=lambda s: math.dist(s, f))
        elif f:
            out[p["engine"]] = f
    return out


def _name(o: dict | None, tid) -> str:
    if not o:
        return f"Unit #{tid}"
    from .analysis import _oname
    n = _oname(o, tid)
    if "FS_FAKE" in o.get("kind", []) and "Fake" in o["name"] and "decoy" not in n.lower():
        n = f"{n} (decoy)"
    return n


def _kinds(o: dict | None) -> set:
    return set((o or {}).get("kind") or [])


def _classify(cmds, table) -> tuple[set, set, dict]:
    """First look at the whole game: which object ids are workers or dozers (they build, gather,
    repair), which are buildings (they produce, research, have rally points, get sold), and what
    each producing building is (from what it makes)."""
    sel: list[int] = []
    teams: dict[int, list[int]] = {}
    workers, structures = set(), set()
    makes: dict[int, str] = {}
    for c in cmds:
        typ = c.type
        if typ in (1001, 1002):
            ids = [v for at, v in c.args if at == 3]
            sel = ids if bool(c.first(2)) else sel + [i for i in ids if i not in sel]
        elif typ == 1003:
            sel = []
        elif typ == 1004:
            rm = {v for at, v in c.args if at == 3}
            sel = [i for i in sel if i not in rm]
        elif 1006 <= typ <= 1015:
            teams[typ - 1006] = list(sel)
        elif 1016 <= typ <= 1025:
            sel = list(teams.get(typ - 1016, []))
        elif 1026 <= typ <= 1035:
            sel = sel + [i for i in teams.get(typ - 1026, []) if i not in sel]
        elif typ in WORKER_ORDERS:
            workers.update(sel)
        elif typ in (1047, 1048, 1052):
            structures.update(sel)
            if typ == 1047 and sel:
                ints = c.ints()
                o = table.obj(ints[0]) if ints else None
                if o:
                    for i in sel:
                        makes.setdefault(i, o["name"])
        elif typ == 1043:
            oid = c.first(3)
            if oid:
                structures.add(oid)
    structures -= workers
    # before any unit of the army can exist, every unit selected is a worker or dozer (the ones you
    # start with first); this catches those that only ever gathered on their own
    first_army = min((c.frame for c in cmds if c.type == 1047 and (lambda o: o and not ({"HARVESTER", "DOZER"} & set(o["kind"])))(
        table.obj((c.ints() or [-1])[0]))), default=None)
    sel = []
    for c in cmds:
        if first_army is not None and c.frame > first_army:
            break
        if c.type in (1001, 1002):
            ids = [v for at, v in c.args if at == 3]
            for i in ids:
                if i not in structures:
                    workers.add(i)
    return workers, structures, makes


def _template(table, ref, idx) -> dict | None:
    """The player's general from the replay's table, with what newer tables know (who makes what,
    the starting units) taken from `ref` when the replay's table is older."""
    t = table.template(idx) if idx is not None and idx >= 0 else None
    if t and ref is not None and not t.get("made_by"):
        r = next((x for x in ref.templates if x["name"] == t["name"]), None)
        if r:
            t = {**t, "made_by": r.get("made_by") or {}, "starting_units": r.get("starting_units") or []}
    return t


def player_build(rep, a: dict, table, p: dict, mapinfo: dict | None, geo: Geo, horizon: float = OPENING_S,
                 ref=None) -> dict:
    """One player's game as a build order: events (the opening in full; buildings, upgrades and
    promotions for the whole game) plus what a summary needs."""
    fps = a.get("logic_fps") or 30
    eng = p["engine"]
    cmds = [c for c in rep.commands if c.player == eng]
    tmpl = _template(table, ref, p.get("template"))
    made_by = (tmpl or {}).get("made_by") or {}
    start_units = [table.obj(table.by_name[n]) for n in ((tmpl or {}).get("starting_units") or []) if n in table.by_name]
    supply_ids = {oid for f in (mapinfo or {}).get("fields") or [] for oid in f["ids"]}
    workers, structures, makes = _classify(cmds, table)

    built: list[str] = []                     # building template names, in the order placed
    producer_type: dict[int, str] = {}

    def producer_of(pid, unit_name: str) -> str:
        if pid in producer_type:
            return producer_type[pid]
        want = makes.get(pid, unit_name)
        cands = made_by.get(want) or made_by.get(unit_name) or []
        pick = next((c for c in reversed(built) if c in cands), None) or (cands[0] if cands else None)
        o = table.obj(table.by_name[pick]) if pick and pick in table.by_name else None
        nm = _name(o, None).replace(" (decoy)", "") if o else "a building"
        if pid is not None:
            producer_type[pid] = nm
        return nm

    # gatherers and dozers, counted the way a player counts them
    counts: Counter = Counter()
    for o in start_units:
        if o:
            counts[_name(o, None)] += 1
    gatherer_name = None
    if "HARVESTER" in _kinds(start_units[0] if start_units else None):
        gatherer_name = _name(start_units[0], None)

    sel: list[int] = []
    teams: dict[int, list[int]] = {}
    pending: dict[int, dict] = {}
    events: list[dict] = []
    spent = 0
    queued: list[dict] = []                   # army units in queue order, with an estimated finish
    busy_until: dict = {}
    seen_army: dict[int, str] = {}            # army object id -> what it probably is
    ordered: set[int] = set()                 # army ids that have had an order
    last_push = -999.0
    last_cancel = -999.0
    dozer_word = _short_unit(_name(start_units[0], None)) if start_units else "Worker"

    def add(ev):
        ev["spent"] = spent
        events.append(ev)
        return ev

    for c in cmds:
        t = c.frame / fps
        typ = c.type
        if typ in (1001, 1002):
            ids = [v for at, v in c.args if at == 3]
            sel = ids if bool(c.first(2)) else sel + [i for i in ids if i not in sel]
            continue
        if typ == 1003:
            sel = []
            continue
        if typ == 1004:
            rm = {v for at, v in c.args if at == 3}
            sel = [i for i in sel if i not in rm]
            continue
        if 1006 <= typ <= 1015:
            teams[typ - 1006] = list(sel)
            continue
        if 1016 <= typ <= 1025:
            sel = list(teams.get(typ - 1016, []))
            continue
        if 1026 <= typ <= 1035:
            sel = sel + [i for i in teams.get(typ - 1026, []) if i not in sel]
            continue
        late = t > horizon

        if typ == 1047:                                         # queue a unit
            ints = c.ints()
            tid = ints[0] if ints else -1
            o = table.obj(tid)
            spent += (o or {}).get("cost", 0) or 0
            pid = sel[0] if sel else None
            name = _name(o, tid)
            frm = producer_of(pid, o["name"]) if o else "a building"
            k = _kinds(o)
            worker = bool(k & {"HARVESTER", "DOZER"})
            counts[name] += 1
            if "HARVESTER" in k and gatherer_name is None:
                gatherer_name = name
            item = {"t": t, "name": name, "worker": worker, "cancelled": False}
            if len(ints) > 1:
                pending[ints[1]] = item
            if not worker:
                lane = pid if pid is not None else frm
                start = max(t, busy_until.get(lane, 0.0))
                busy_until[lane] = start + ((o or {}).get("time") or 10.0)
                item["done"] = busy_until[lane]
                queued.append(item)
            if late:
                continue
            prev = events[-1] if events else None
            if prev and prev["k"] == "unit" and prev["what"] == name and prev["from"] == frm and t - prev["last"] <= MERGE_QUEUE_S:
                prev["n"] += 1
                prev["last"] = round(t, 1)
                prev["spent"] = spent
                if worker:
                    prev["count"] = counts[name]
                item["ev"] = prev
                continue
            ev = add({"t": round(t, 1), "k": "unit", "what": name, "n": 1, "from": frm, "last": round(t, 1)})
            if worker:
                ev.update(worker=True, count=counts[name])
            item["ev"] = ev
        elif typ == 1048:                                       # cancel a unit
            ints = c.ints()
            it = pending.pop(ints[0], None) if ints else None
            if it and not it["cancelled"]:
                it["cancelled"] = True
                counts[it["name"]] -= 1
                ev = it.get("ev")
                if ev:
                    ev["n"] -= 1
                    ev["cancelled"] = ev.get("cancelled", 0) + 1
        elif typ in (1049, 1050):                               # place a building (or a line of walls)
            ints = c.ints()
            tid = ints[0] if ints else -1
            o = table.obj(tid)
            loc = c.first(6)
            spent += (o or {}).get("cost", 0) or 0
            if o:
                built.append(o["name"])
                if "FS_SUPPLY_CENTER" in _kinds(o) and p.get("base_side") in ("USA", "China"):
                    free = _free_gatherer(table, made_by, o["name"])
                    if free:
                        counts[free] += 1                       # a Supply Center comes with a free truck or Chinook
            prev = events[-1] if events else None
            if prev and prev["k"] == "build" and prev.get("tid") == tid and t - prev["t"] < 1.0 and loc and \
                    prev.get("x") is not None and math.dist((prev["x"], prev["y"]), (loc[0], loc[1])) < 30:
                continue                                        # the same placement sent twice
            ev = {"t": round(t, 1), "k": "build", "what": _name(o, tid), "tid": tid, "by": len(sel) or 1}
            if o:
                ev["obj"] = o["name"]                           # the template, for footprints and dock bones
            ang = c.first(1)
            if ang is not None:
                ev["a"] = round(ang, 3)                         # radians, as placed (a Supply Center's pad turns with it)
            if loc:
                supply = bool(_kinds(o) & {"FS_SUPPLY_CENTER", "FS_SUPPLY_DROPZONE"})
                where = geo.placed(loc[0], loc[1], supply)
                # away from home: outside the base, and not at your own main supplies
                away = math.dist((loc[0], loc[1]), geo.base) > geo.base_r and where != "your main supplies"
                ev.update(x=round(loc[0]), y=round(loc[1]), where=where, away=away)
            if late:
                ev["late"] = True
            add(ev)
        elif typ == 1051:                                       # cancel a building under construction
            if late or t - last_cancel < 1.0:                   # a second click on the same button
                continue
            last_cancel = t
            cand = [e for e in events if e["k"] == "build" and not e.get("cancelled") and t - e["t"] < 90]
            if cand:
                cand[-1]["cancelled"] = True
                spent -= (table.obj(cand[-1]["tid"]) or {}).get("cost", 0) or 0
        elif typ == 1067:                                       # dock: gather from a supply
            oid = c.first(3)
            if oid not in supply_ids or late:
                continue
            f = geo.field_of(oid)
            label = geo.field_names.get(f["i"]) if f else "a supply pile"
            n = len([i for i in sel if i not in structures]) or 1
            prev = next((e for e in reversed(events[-4:]) if e["k"] == "gather" and e["where"] == label), None)
            if prev and t - prev["t"] < 4:
                prev["n"] = max(prev["n"], n)
                continue
            add({"t": round(t, 1), "k": "gather", "n": n, "where": label, "x": f["x"] if f else None,
                 "y": f["y"] if f else None})
        elif typ == 1043:                                       # rally point
            oid = c.first(3)
            loc = c.first(6)
            if loc is None or late:
                continue
            b = producer_type.get(oid) or (producer_of(oid, makes[oid]) if oid in makes else None)
            if b is None or any(e["k"] == "rally" and e["from"] == b for e in events):
                continue                                        # the first rally point of each building is the plan
            lm = geo.landmark(loc[0], loc[1], 300)
            if not lm and geo.part(loc[0], loc[1])[0] == "base":
                continue                                        # a spot in your own base says nothing
            add({"t": round(t, 1), "k": "rally", "from": b, "x": round(loc[0]), "y": round(loc[1]),
                 "where": lm or geo.area(loc[0], loc[1])})
        elif typ == 1042:                                       # special power at an object
            ints = c.ints()
            objs = [v for at, v in c.args if at == 3]
            sp = table.special_powers.get(ints[0]) if ints else None
            tech = geo.tech_of(objs[0] if objs else None)
            if not sp or late or _is_noise_power(sp):
                continue
            if CAPTURE in (sp.get("enum") or ""):
                if tech:
                    _capture(events, add, t, geo, tech, len(sel))
                continue
            add({"t": round(t, 1), "k": "power", "what": _power_name(sp["name"]),
                 "where": geo.tech_names.get((tech["x"], tech["y"])) if tech else None})
        elif typ in (1040, 1041):                               # general's powers: anywhere / at a spot
            ints = c.ints()
            sp = table.special_powers.get(ints[0]) if ints else None
            if not sp or late or _is_noise_power(sp):
                continue
            loc = c.first(6)
            ev = {"t": round(t, 1), "k": "power", "what": _power_name(sp["name"])}
            if loc:
                ev.update(x=round(loc[0]), y=round(loc[1]), where=geo.where(loc[0], loc[1]))
            add(ev)
        elif typ == 1066:                                       # enter: tech buildings get captured this way too
            objs = [v for at, v in c.args if at == 3]
            tech = geo.tech_of(objs[-1] if objs else None)
            if tech and not late:
                _capture(events, add, t, geo, tech, len(sel))
        elif typ in ORDER_WORDS or typ in (1059, 1060):         # where units are sent
            if late:
                continue
            army = [i for i in sel if i not in workers and i not in structures]
            loc = c.first(6)
            if not army:
                if loc is not None and sel and all(i in workers for i in sel) and t <= 240 and \
                        sum(1 for e in events if e["k"] == "worker_move") < 6 and \
                        (geo.part(loc[0], loc[1])[0] != "base" or geo.landmark(loc[0], loc[1])):
                    prev = events[-1] if events else None
                    where = geo.where(loc[0], loc[1])
                    if prev and prev["k"] == "worker_move" and t - prev["t"] < 4:
                        prev.update(where=where, x=round(loc[0]), y=round(loc[1]))
                    else:
                        add({"t": round(t, 1), "k": "worker_move", "n": len(sel), "what": dozer_word, "where": where,
                             "x": round(loc[0]), "y": round(loc[1])})
                continue
            new = [i for i in army if i not in ordered]
            _assign(new, seen_army, queued, t)
            order = ORDER_WORDS.get(typ, "attack")
            where = geo.where(loc[0], loc[1]) if loc is not None else None
            if new:
                ordered.update(new)
                comp = _comp(new, seen_army)
                prev = next((e for e in reversed(events[-6:]) if e["k"] == "army"), None)
                if prev and t - prev["t"] < 6 and prev.get("where") == where:
                    prev["units"] = _merge_comp(prev["units"], comp)
                    prev["n"] += len(new)
                    continue
                ev = {"t": round(t, 1), "k": "army", "order": order, "n": len(new), "units": comp}
                if loc is not None:
                    ev.update(x=round(loc[0]), y=round(loc[1]), where=where)
                with_old = len(army) - len(new)
                if with_old:
                    ev["joins"] = with_old
                add(ev)
            elif loc is not None and geo.part(loc[0], loc[1])[0] in ("enemy", "enemy base") and t - last_push >= PUSH_GAP_S:
                last_push = t
                add({"t": round(t, 1), "k": "push", "order": order, "n": len(army), "units": _comp(army, seen_army),
                     "x": round(loc[0]), "y": round(loc[1]), "where": where})
        elif typ == 1052 and not late:                          # sell
            if not (events and events[-1]["k"] == "sell" and t - events[-1]["t"] < 1.5):
                add({"t": round(t, 1), "k": "sell", "what": "Sold a building"})

    # promotions and upgrades, already named by the analysis (calibrated per game version)
    seen_promos = set()
    for s in p.get("sciences") or []:
        if s["name"] in seen_promos:
            continue                                            # a promotion can only be bought once
        seen_promos.add(s["name"])
        events.append({"t": s["t"], "k": "promo", "what": s["name"], "spent": None, "late": s["t"] > horizon})
    last_upg: dict[str, float] = {}
    for u in p.get("upgrades") or []:
        if u["t"] - last_upg.get(u["name"], -99) < 3:
            continue                                            # a double click
        last_upg[u["name"]] = u["t"]
        events.append({"t": u["t"], "k": "upgrade", "what": u["name"], "spent": None, "cost": u.get("cost") or 0,
                       "late": u["t"] > horizon})
    events.sort(key=lambda e: e["t"])
    # the money spent so far: units and buildings counted above, upgrades (a GLA decoy made real is one)
    # added here in time order; promotions cost no money
    paid = extra = 0
    for e in events:
        if e["k"] == "upgrade":
            extra += e.pop("cost", 0)
        elif e.get("spent") is not None:
            paid = e["spent"]
        e["spent"] = paid + extra
        e.pop("last", None)
        if not e.get("late"):
            e.pop("late", None)
    events = [e for e in events if not (e["k"] == "unit" and e.get("n", 1) <= 0)]
    return {"events": events, "start": [_name(o, None) for o in start_units if o],
            "base": [round(geo.base[0]), round(geo.base[1])], "enemy_base": [round(geo.enemy[0]), round(geo.enemy[1])]}


def _free_gatherer(table, made_by: dict, building: str) -> str | None:
    """The truck or Chinook a Supply Center makes (and gives one of for free when it's finished)."""
    for unit, makers in made_by.items():
        if building in makers and unit in table.by_name:
            o = table.obj(table.by_name[unit])
            if o and "HARVESTER" in o["kind"]:
                return _name(o, None)
    return None


def _short_unit(n: str) -> str:
    return "Dozer" if "Dozer" in n else n


def _capture(events, add, t, geo, tech, n):
    label = geo.tech_names.get((tech["x"], tech["y"]), "a tech building")
    if any(e["k"] == "capture" and e["where"] == label and t - e["t"] < 25 for e in events[-8:]):
        return
    add({"t": round(t, 1), "k": "capture", "what": f"Capture {label}", "where": label, "x": tech["x"], "y": tech["y"]})


def _assign(new: list[int], seen: dict, queued: list, t: float):
    """What newly ordered units probably are. Object ids grow with creation time, so new ids are
    matched, lowest first, to the earliest finished units not matched yet; units finished long
    before and never ordered (lost, or left at home) are passed over. A unit can't be ordered before
    it exists and build times are a lower bound, so nothing still in production is ever matched: an id
    with no finished unit left (infantry out of a Troop Crawler, a captured vehicle) stays "unit"."""
    for i in sorted(new):
        if i in seen:
            continue
        free = [q for q in queued if not q.get("matched") and not q["cancelled"] and t - 150 <= q["done"] <= t + 8]
        if not free:
            seen[i] = "unit"
            continue
        q = min(free, key=lambda q: q["done"])
        q["matched"] = True
        seen[i] = q["name"]


def _comp(ids: list[int], seen: dict) -> list:
    comp = Counter(seen.get(i, "unit") for i in ids)
    return [[n, k] for n, k in comp.most_common()]


def _merge_comp(a: list, b: list) -> list:
    c = Counter({n: k for n, k in a})
    for n, k in b:
        c[n] += k
    return [[n, k] for n, k in c.most_common()]


def _power_name(name: str) -> str:
    from .analysis import _pretty_power
    return _pretty_power(name).strip()


NOISE_POWERS = ("LaserGuidedMissiles", "RadarVanScan", "SpyDrone", "CashBounty", "TNTAttack", "MissileDefender",
                "DisableVehicle", "DisableBuilding", "StealCash")


def _is_noise_power(sp: dict) -> bool:
    """Unit abilities used over and over in fights (laser lock, scans, hacks); a build order lists
    the general's powers and the abilities that shape the opening."""
    return any(k in sp["name"] for k in NOISE_POWERS)


# ---------------------------------------------------------------------------------------- game
def game_builds(rep, a: dict, table, mapinfo: dict | None, ref=None) -> dict:
    """Build orders of every player in an analyzed game, keyed by slot. `ref` is the newest
    version table, for what older tables don't record."""
    homes = bases(rep, a, mapinfo)
    out = {}
    active = [p for p in a["players"] if not p["observer"] and p["engine"] is not None]
    for p in active:
        if p["engine"] not in homes:
            continue
        foes = [q for q in active if q is not p and (q["team"] == -1 or q["team"] != p["team"]) and q["engine"] in homes]
        enemy = min((homes[q["engine"]] for q in foes), key=lambda b: math.dist(b, homes[p["engine"]])) if foes else None
        geo = Geo(mapinfo, homes[p["engine"]], enemy)
        b = player_build(rep, a, table, p, mapinfo, geo, ref=ref)
        b.update(slot=p["slot"], name=p["name"], general=p["general"], side=p["base_side"], result=p.get("result"))
        b["summary"] = summarize(b)
        out[str(p["slot"])] = b
    return out


def summarize(b: dict) -> dict:
    """The facts used to group openings and to set yours beside others'."""
    ev = [e for e in b["events"] if not e.get("late")]
    builds = [e for e in ev if e["k"] == "build" and not e.get("cancelled")]
    worker_units = [e for e in ev if e["k"] == "unit" and e.get("worker")]
    first_q = sum(e["n"] for e in worker_units if e["t"] <= 15)
    by2 = Counter(b.get("start") or [])
    for e in worker_units:
        if e["t"] <= 120:
            by2[e["what"]] += e["n"]
    army = [e for e in ev if e["k"] == "army"]
    first_unit = next((e for e in ev if e["k"] == "unit" and not e.get("worker")), None)
    promo = [e for e in b["events"] if e["k"] == "promo"]
    gathers = [e["where"] for e in ev if e["k"] == "gather" and e["t"] <= 180]
    return {
        "opening": [[_base_name(e["what"]), e["t"]] for e in builds[:10]],
        "workers_first": first_q,
        "workers_2": dict(by2),
        "first_unit": [first_unit["what"], first_unit["t"]] if first_unit else None,
        "first_moves": [[e["t"], e["units"], e.get("where")] for e in army[:3]],
        "first_push": next(([e["t"], e.get("where")] for e in ev if e["k"] == "push"), None),
        "promos": [[e["what"], e["t"]] for e in promo[:6]],
        "gather": Counter(gathers).most_common(1)[0][0] if gathers else None,
        "captures": [[e["where"], e["t"]] for e in ev if e["k"] == "capture"][:4],
        "expansions": [[_base_name(e["what"]), e["t"], e.get("where")] for e in builds if e.get("away")][:4],
    }


ECONOMY_MARKS = (180, 300, 480)
WORKER_MARKS = (60, 120, 180, 240, 300)


def economy(events: list[dict], dur: float) -> dict:
    """Money spent by 3, 5 and 8 minutes and workers made by each minute to 5 (net of cancels) from one
    player's build events; a mark the game didn't reach is left out."""
    out = {}
    for m in ECONOMY_MARKS:
        if dur >= m:
            out[f"spent{m}"] = max([e.get("spent") or 0 for e in events if e["t"] <= m] or [0])
    for m in WORKER_MARKS:
        if dur >= m:
            out[f"work{m}"] = sum(e.get("n") or 0 for e in events if e["k"] == "unit" and e.get("worker") and e["t"] <= m)
    return out


def _base_name(n: str) -> str:
    return n.replace(" (decoy)", "")


# ---------------------------------------------------------------------------------------- words
def _units(e: dict) -> str:
    us = [(n, c) for n, c in (e.get("units") or []) if n != "unit"]
    unknown = sum(c for n, c in (e.get("units") or []) if n == "unit")
    txt = ", ".join(f"{n} ×{c}" if c > 1 else n for n, c in us)
    if unknown:
        txt = (txt + f" +{unknown}") if txt else f"{unknown} unit{'s' if unknown != 1 else ''}"
    return txt or f"{e.get('n', 1)} unit{'s' if e.get('n', 1) != 1 else ''}"


def step_text(e: dict) -> str:
    """One line of a build order, the way a player would say it."""
    k = e["k"]
    if k == "unit":
        n = f"{e['what']} ×{e['n']}" if e.get("n", 1) > 1 else e["what"]
        tail = f" ({e['count']} total)" if e.get("worker") and e.get("count") else ""
        return f"{e['from']}: {n}{tail}"
    if k == "build":
        by = f" ({e['by']} workers)" if e.get("by", 1) > 1 else ""
        txt = f"{e['what']}{(' — ' + e['where']) if e.get('where') else ''}{by}"
        return txt + (" (cancelled)" if e.get("cancelled") else "")
    if k == "gather":
        return f"{'Worker' if e['n'] == 1 else str(e['n']) + ' workers'} → {e['where']}"
    if k == "rally":
        return f"{e['from']} rally point → {e['where']}"
    if k == "capture":
        return e["what"]
    if k == "army":
        dest = f" → {e['where']}" if e.get("where") else ""
        verb = "" if e["order"] in ("move", "attack") else f" ({e['order']})"
        return f"{_units(e)}{verb}{dest}"
    if k == "push":
        return f"{_units(e)} → {e['where']}"
    if k == "worker_move":
        w = e.get("what") or "Worker"
        return f"{w if e['n'] == 1 else str(e['n']) + ' ' + _plural(w).lower()} → {e['where']}"
    if k == "promo":
        return f"Promotion: {e['what']}"
    if k == "upgrade":
        return f"Upgrade: {e['what']}"
    if k == "power":
        return f"{e['what']}{(' → ' + e['where']) if e.get('where') else ''}"
    return e.get("what") or k


def say_text(e: dict) -> str:
    """The same step, short enough to be spoken during a game."""
    k = e["k"]
    if k == "unit":
        if e.get("n", 1) > 1:
            return f"{_spoken_n(e['n'])} {_plural(e['what'])}"
        return e["what"]
    if k == "build":
        where = e.get("where") or ""
        if not where:
            return e["what"]
        if where.startswith(("front of", "back of", "left side", "right side", "next to")):
            return f"{e['what']}, {where}"
        return f"{e['what']} at {where}"
    if k == "gather":
        return f"Workers to {e['where']}"
    if k == "capture":
        return e["what"]
    if k in ("army", "push"):
        return f"Send your units to {e['where']}" if e.get("where") else "Attack"
    if k == "promo":
        return f"Promotion, {e['what']}"
    if k == "upgrade":
        return f"Upgrade, {e['what']}"
    if k == "rally":
        return f"Rally the {e['from']} to {e['where']}"
    if k == "power":
        return e["what"]
    return step_text(e)


def _plural(n: str) -> str:
    if n.endswith(("s", "x")):
        return n
    if n.endswith("y") and not n.endswith(("ay", "ey", "oy", "uy")):
        return n[:-1] + "ies"
    return n + "s"


def _spoken_n(n: int) -> str:
    return {2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}.get(n, str(n))


def describe(b: dict, until: float = 300) -> list[str]:
    return [f"{clock(e['t'])}  {step_text(e)}" for e in b["events"] if e["t"] <= until and not e.get("late")]
