"""Supply Center placement: how far your gatherers travel, measured against top players' placements.

A gatherer's round trip runs between a supply source and your Supply Center, and where it docks on
each comes from the engine, not from guesses:

- Dock points are the DockStart / DockAction / DockEnd bones of the building's model
  (DockUpdate::loadDockPositions), turned by the angle the building was placed at. The USA Supply
  Center has one pad (all three bones on it), so its angle moves the pad around the building.
- The China Supply Center and the GLA stash only carry dock bones in their construction models;
  the engine loads dock positions when the first gatherer arrives, after the building is finished,
  so they are boneless: trucks and workers stop at the edge of the footprint nearest to them.
- Chinooks fly straight. Trucks and workers drive around your own buildings, so a building in the
  way adds a detour: the "pathing collision penalty". Terrain and neutral map buildings are not
  modelled; both players on a map share them.

Time per trip is travel plus the dock work the gatherer's INI gives: one box per warehouse action
and the whole load in one center action (SupplyWarehouseDockUpdate / SupplyCenterDockUpdate).

The reference is the best placement top players actually used at the same supply field with the
same kind of Supply Center (same model and gatherer). It is "best of what pros did", not a proven
optimum: a placement nobody made may be illegal (cliffs, other buildings, supply clearance).
"""

from __future__ import annotations

import heapq
import math

from . import w3d
from .ini import parse_number, split_chunks

OPENING_S = 360            # buildings placed in the first six minutes stand in the gatherers' way
FIELD_MATCH = 60.0         # a pro's supply source within this of yours is the same source
MIN_PRO_PLACEMENTS = 5


# ---------------------------------------------------------------------- plane geometry
def _rot(a: float, x: float, y: float) -> tuple:
    c, s = math.cos(a), math.sin(a)
    return x * c - y * s, x * s + y * c


def _world(pose: tuple, local: tuple) -> tuple:
    dx, dy = _rot(pose[2], local[0], local[1])
    return pose[0] + dx, pose[1] + dy


def _rect(pose: tuple, major: float, minor: float, pad: float = 0.0) -> list:
    hx, hy = major + pad, minor + pad
    return [_world(pose, c) for c in ((hx, hy), (-hx, hy), (-hx, -hy), (hx, -hy))]


def _closest_on_segment(p, a, b):
    ax, ay = a
    dx, dy = b[0] - ax, b[1] - ay
    L = dx * dx + dy * dy
    t = 0.0 if L == 0 else max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / L))
    return ax + t * dx, ay + t * dy


def _closest_on_poly(poly: list, p) -> tuple:
    best, bd = poly[0], float("inf")
    for i in range(len(poly)):
        q = _closest_on_segment(p, poly[i], poly[(i + 1) % len(poly)])
        d = math.dist(p, q)
        if d < bd:
            best, bd = q, d
    return best


def _inside(poly: list, p) -> bool:
    x, y = p
    n, inside = len(poly), False
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def _cross(o, a, b) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _proper(a, b, c, d) -> bool:
    """Segments ab and cd cross at a point inside both (touching ends do not count)."""
    d1, d2, d3, d4 = _cross(c, d, a), _cross(c, d, b), _cross(a, b, c), _cross(a, b, d)
    return (d1 * d2 < -1e-9) and (d3 * d4 < -1e-9)


def _blocked(a, b, polys: list) -> bool:
    mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    for poly in polys:
        if _inside(poly, mid):
            return True
        for i in range(len(poly)):
            if _proper(a, b, poly[i], poly[(i + 1) % len(poly)]):
                return True
    return False


def shortest_path(a, b, polys: list) -> float:
    """Length of the shortest path from a to b around convex obstacles (visibility graph)."""
    polys = [p for p in polys if not _inside(p, a) and not _inside(p, b)]
    if not _blocked(a, b, polys):
        return math.dist(a, b)
    # corners pushed out a hair so paths along an edge don't count as crossing it
    nodes = [a, b]
    for poly in polys:
        cx = sum(p[0] for p in poly) / len(poly)
        cy = sum(p[1] for p in poly) / len(poly)
        for x, y in poly:
            d = math.hypot(x - cx, y - cy) or 1.0
            nodes.append((x + (x - cx) / d * 0.5, y + (y - cy) / d * 0.5))
    dist = {0: 0.0}
    heap = [(0.0, 0)]
    done = set()
    while heap:
        d, i = heapq.heappop(heap)
        if i in done:
            continue
        if i == 1:
            return d
        done.add(i)
        for j in range(len(nodes)):
            if j in done or j == i:
                continue
            if _blocked(nodes[i], nodes[j], polys):
                continue
            nd = d + math.dist(nodes[i], nodes[j])
            if nd < dist.get(j, float("inf")):
                dist[j] = nd
                heapq.heappush(heap, (nd, j))
    return math.dist(a, b)          # boxed in: fall back to the straight line


# ---------------------------------------------------------------------- what the game data says
class _Templates:
    """Footprints, dock bones and gatherers of object templates, read from the game's INI and W3D."""

    def __init__(self, gd):
        self.gd = gd
        self._chunks: dict[str, object] = {}
        self._sites: dict[str, dict | None] = {}

    def chunk(self, name: str):
        if name in self._chunks:
            return self._chunks[name]
        info = self.gd.by_name.get(name)
        ch = None
        if info is not None:
            for c in split_chunks(self.gd.fs.read_text(info.source) or "", {"Object", "ObjectReskin"}, info.source):
                if c.name == name:
                    ch = c
                    break
        self._chunks[name] = ch
        return ch

    def _lookup(self, name: str, key: str, depth: int = 0):
        ch = self.chunk(name)
        if ch is None:
            return None
        v = ch.first(key)
        if v is None and ch.parent and depth < 6:
            return self._lookup(ch.parent, key, depth + 1)
        return v

    def footprint(self, name: str) -> dict | None:
        geom = (self._lookup(name, "Geometry") or "").strip().upper()
        if not geom:
            return None
        major = parse_number(self._lookup(name, "GeometryMajorRadius"), 0.0)
        minor = parse_number(self._lookup(name, "GeometryMinorRadius"), major)
        if geom != "BOX":
            minor = major
        return {"shape": geom, "major": major, "minor": minor}

    def _pristine_models(self, name: str) -> list[str]:
        """The model each draw module shows on a finished building in daylight (in module order)."""
        ch = self.chunk(name)
        if ch is None:
            return []
        if not any(l.split("=")[0].strip().lower() == "draw" for l in ch.lines) and ch.parent:
            return self._pristine_models(ch.parent)
        models, in_draw, want = [], False, False
        for line in ch.lines:
            key, _, val = line.partition("=")
            k = key.strip().lower()
            if k == "draw":
                in_draw, want = True, False
                models.append(None)
            elif not in_draw:
                continue
            elif k in ("defaultconditionstate",) or (k == "conditionstate" and val.strip().upper() == "NONE"):
                want = models[-1] is None
            elif k.startswith("conditionstate") or k.startswith("transitionstate") or k.startswith("aliasconditionstate"):
                want = False
            elif k == "model" and want:
                models[-1] = val.strip()
                want = False
        return [m for m in models if m]

    def site(self, name: str) -> dict | None:
        """Footprint and dock points (model space) of a building or supply source."""
        if name in self._sites:
            return self._sites[name]
        info = self.gd.by_name.get(name)
        fp = self.footprint(name)
        out = None
        if info is not None and fp is not None:
            dock = {}
            if "IGNORE_DOCKING_BONES" not in info.kindof:
                for model in self._pristine_models(name):
                    b = w3d.bones(self.gd.fs, model)
                    for bone in ("DOCKSTART", "DOCKACTION", "DOCKEND"):
                        if bone not in dock and bone in b:
                            dock[bone] = (round(b[bone][0], 2), round(b[bone][1], 2))
            if len(dock) < 3:
                dock = {}
            out = {"name": name, **fp, "dock": dock or None}
        self._sites[name] = out
        return out

    def gatherer(self, center: str) -> dict | None:
        """The harvester a Supply Center makes, with what a trip costs it in time and carries."""
        info = self.gd.by_name.get(center)
        if info is None:
            return None
        slots = self.gd.command_sets.get(info.command_set) or {}
        for btn in slots.values():
            obj = (self.gd.command_buttons.get(btn) or {}).get("object")
            o = self.gd.by_name.get(obj or "")
            if o is None or "HARVESTER" not in o.kindof:
                continue
            loco = self.gd.locomotors.get(o.locomotor) or {}
            fp = self.footprint(o.name) or {"major": 10.0, "minor": 10.0}
            boxes = parse_number(self._lookup(o.name, "MaxBoxes"), 1)
            return {"name": o.name, "speed": float(loco.get("speed") or 30.0),
                    "air": "AIR" in str(loco.get("surfaces", "")).upper(),
                    "radius": fp["minor"], "boxes": boxes,
                    "center_s": parse_number(self._lookup(o.name, "SupplyCenterActionDelay"), 0) / 1000.0,
                    "warehouse_s": parse_number(self._lookup(o.name, "SupplyWarehouseActionDelay"), 0) / 1000.0}
        return None

    def is_center(self, name: str) -> bool:
        info = self.gd.by_name.get(name or "")
        return info is not None and "FS_SUPPLY_CENTER" in info.kindof

    def box_value(self) -> float:
        for line in (self.gd.fs.read_text("Data\\INI\\GameData.ini") or "").splitlines():
            k, _, v = line.split(";")[0].partition("=")
            if k.strip().lower() == "valuepersupplybox":
                return parse_number(v, 75.0)
        return 75.0


# ---------------------------------------------------------------------- the evaluator
class SupplyAlignmentEvaluator:
    """Grades Supply Center placements by the round trip they give their gatherers."""

    def __init__(self, gamedata):
        self.t = _Templates(gamedata)
        self.box_value = self.t.box_value()

    # -------------------------------------------------------------- one placement
    def trip(self, center: dict, field: dict, buildings: list) -> dict | None:
        """The round trip for a Supply Center placed as `center` (obj, x, y, a) serving the nearest
        source of `field`, with `buildings` (the same player's other placements) in the way."""
        site = self.t.site(center["obj"])
        gat = self.t.gatherer(center["obj"])
        if not site or not gat or not field.get("piles"):
            return None
        pose = (center["x"], center["y"], center.get("a") or 0.0)
        pad = gat["radius"]
        if site["dock"]:
            c_in, c_out = _world(pose, site["dock"]["DOCKSTART"]), _world(pose, site["dock"]["DOCKEND"])
            c_poly = None
        else:
            c_poly = _rect(pose, site["major"], site["minor"], pad)
            c_in = c_out = None
        ref_pt = c_in or (pose[0], pose[1])
        pile = min(field["piles"], key=lambda q: math.dist((q["x"], q["y"]), ref_pt))
        p_site = self.t.site(pile["kind"])
        p_pose = (pile["x"], pile["y"], pile.get("a") or 0.0)
        if p_site and p_site["dock"]:
            p_in, p_out = _world(p_pose, p_site["dock"]["DOCKSTART"]), _world(p_pose, p_site["dock"]["DOCKEND"])
        elif gat["air"] or not p_site:
            p_in = p_out = (pile["x"], pile["y"])              # flyers set down on a boneless source itself
        else:
            p_poly = _rect(p_pose, p_site["major"], p_site["minor"], pad)
            p_in = p_out = _closest_on_poly(p_poly, c_in or (pose[0], pose[1]))
        if c_poly is not None:
            c_in = _closest_on_poly(c_poly, p_out)
            c_out = _closest_on_poly(c_poly, p_in)
        straight = math.dist(p_out, c_in) + math.dist(c_out, p_in)
        if gat["air"]:
            path = straight
        else:
            polys = []
            box = (min(p_out[0], c_in[0]) - 250, min(p_out[1], c_in[1]) - 250,
                   max(p_out[0], c_in[0]) + 250, max(p_out[1], c_in[1]) + 250)
            for b in buildings:
                s = self.t.site(b["obj"]) or self.t.footprint(b["obj"])
                if not s or b is center or not (box[0] <= b["x"] <= box[2] and box[1] <= b["y"] <= box[3]):
                    continue
                polys.append(_rect((b["x"], b["y"], b.get("a") or 0.0), s["major"], s["minor"], pad))
            for q in field["piles"]:
                if q is pile:
                    continue
                s = self.t.site(q["kind"])
                if s:
                    polys.append(_rect((q["x"], q["y"], q.get("a") or 0.0), s["major"], s["minor"], pad))
            path = shortest_path(p_out, c_in, polys) + shortest_path(c_out, p_in, polys)
        dock_s = gat["boxes"] * gat["warehouse_s"] + gat["center_s"]
        trip_s = path / gat["speed"] + dock_s
        return {"path": round(path, 1), "straight": round(straight, 1), "trip_s": round(trip_s, 2),
                "income_pm": round(60.0 / trip_s * gat["boxes"] * self.box_value),
                "gatherer": gat["name"], "speed": gat["speed"], "air": gat["air"],
                "pile": {"x": pile["x"], "y": pile["y"], "kind": pile["kind"]},
                "pad": [round(c_in[0]), round(c_in[1])],
                "sig": (site["name"] if site["dock"] else f"{site['major']}x{site['minor']}", gat["name"])}

    @staticmethod
    def placements(events: list, horizon: float = OPENING_S) -> tuple[list, list]:
        """(Supply Center placements, every building placed) from a player's build events."""
        built = [e for e in events if e.get("k") == "build" and not e.get("cancelled") and e.get("obj")
                 and e.get("x") is not None and e["t"] <= horizon]
        return built, built

    def _centers(self, events: list) -> tuple[list, list]:
        built, all_b = self.placements(events)
        return [e for e in built if self.t.is_center(e["obj"])], all_b

    @staticmethod
    def _field_of(trip_pile: dict, fields: list) -> dict | None:
        for f in fields:
            if any(math.dist((q["x"], q["y"]), (trip_pile["x"], trip_pile["y"])) < 1 for q in f.get("piles", [])):
                return f
        return None

    def _serving(self, center: dict, mapinfo: dict) -> dict | None:
        """The supply field a Supply Center serves: the one whose nearest source is closest to its pad."""
        site = self.t.site(center["obj"])
        if not site:
            return None
        pose = (center["x"], center["y"], center.get("a") or 0.0)
        pt = _world(pose, site["dock"]["DOCKSTART"]) if site["dock"] else pose[:2]
        best, bd = None, float("inf")
        for f in mapinfo.get("fields") or []:
            for q in f.get("piles") or []:
                d = math.dist((q["x"], q["y"]), pt)
                if d < bd:
                    best, bd = f, d
        return best

    # -------------------------------------------------------------- top players' placements
    def pro_placements(self, games, maps, fam: str, sig: tuple, pile_xy: tuple) -> list[dict]:
        """Every top player's Supply Center at the same source, with the same model and gatherer."""
        out = []
        for g in games:
            if g.get("fam") != fam:
                continue
            mi = maps.get(g.get("map_path") or "") if maps else None
            if not mi or not mi.get("fields") or "piles" not in mi["fields"][0]:
                continue
            for p in g.get("players") or []:
                if not p.get("top"):
                    continue
                centers, built = self._centers((p.get("build") or {}).get("events") or [])
                for c in centers:
                    f = self._serving(c, mi)
                    if not f:
                        continue
                    tr = self.trip(c, f, built)
                    if not tr or tr["sig"] != sig or math.dist((tr["pile"]["x"], tr["pile"]["y"]), pile_xy) > FIELD_MATCH:
                        continue
                    out.append({"mid": g.get("id"), "player": p.get("name"), "rating": p.get("rating"),
                                "x": c["x"], "y": c["y"], "a": c.get("a") or 0.0, "t": c["t"], **tr})
        return out

    # -------------------------------------------------------------- the grade
    def evaluate(self, events: list, mapinfo: dict, fps: int, pros: list | None = None) -> dict:
        """Grade the player's first Supply Center (and list the others) against `pros`, the output
        of pro_placements for the same source, model and gatherer. Frames are logic frames at
        `fps` (60 on GeneralsOnline)."""
        if not mapinfo or not mapinfo.get("fields") or "piles" not in mapinfo["fields"][0]:
            return {"error": "This map's supply sources are unknown (map file not found)."}
        centers, built = self._centers(events)
        if not centers:
            return {"error": "No Supply Center placed in the opening."}
        graded = []
        for c in centers:
            f = self._serving(c, mapinfo)
            tr = self.trip(c, f, built) if f else None
            if tr:
                graded.append((c, tr))
        if not graded:
            return {"error": "Could not model a gatherer trip for these Supply Centers."}
        c, tr = graded[0]
        res = {"center": {"obj": c["obj"], "t": c["t"], "x": c["x"], "y": c["y"], "a": c.get("a") or 0.0},
               "trip": tr, "fps": fps,
               "collision_penalty": {"units": round(tr["path"] - tr["straight"], 1),
                                     "frames": round((tr["path"] - tr["straight"]) / tr["speed"] * fps)},
               "others": [{"t": o["t"], "x": o["x"], "y": o["y"], "a": o.get("a") or 0.0, "trip": t2}
                          for o, t2 in graded[1:]]}
        pros = [p for p in (pros or []) if p["sig"] == tr["sig"]]
        players = {p["player"] for p in pros}
        res["pros"] = {"n": len(pros), "players": len(players)}
        if len(pros) < MIN_PRO_PLACEMENTS or len(players) < 2:
            res["grade"] = None
            res["note"] = (f"Only {len(pros)} top-player placements at this supply source "
                           f"(need {MIN_PRO_PLACEMENTS} from 2+ players); no reference yet.")
            return res
        best = min(pros, key=lambda p: p["path"])
        paths = sorted(p["path"] for p in pros)
        median = paths[len(paths) // 2]
        near = [p for p in pros if math.dist((p["x"], p["y"]), (best["x"], best["y"])) <= 20
                and abs(_wrap(p["a"] - best["a"])) <= math.radians(15)]
        waste = tr["path"] - best["path"]
        da = _wrap((c.get("a") or 0.0) - best["a"])
        res["reference"] = {k: best[k] for k in ("mid", "player", "rating", "x", "y", "a", "t", "path", "straight", "trip_s",
                                                 "income_pm", "pad")}
        res["reference"]["same_spot"] = len(near)
        res["pro_median_path"] = median
        res["grade"] = {
            "travel_waste": round(waste, 1),                                  # units per round trip
            "frame_delay": round(waste / tr["speed"] * fps),                  # logic frames per round trip
            "pathing_collision_penalty": res["collision_penalty"],
            "income_pm_lost": round(best["income_pm"] - tr["income_pm"]),
            "position_delta": round(math.dist((c["x"], c["y"]), (best["x"], best["y"])), 1),
            "angle_delta_deg": round(math.degrees(da), 1),
            "vs_median": round(tr["path"] - median, 1),
            "pros_beaten": sum(1 for p in paths if p > tr["path"]),
        }
        return res


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi
