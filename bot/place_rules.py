"""What the game's files say about where a thing may stand, for the Policy's construct point: the footprint of every template in the
vocabulary (Geometry, GeometryMajorRadius, GeometryMinorRadius), whether it is IMMOBILE (it blocks a building for good; units
only get pushed aside) and the placement constants of GameData.ini. Nothing typed in by hand.

    python -m bot.place_rules        # writes bot/place_rules.json

and the test itself (Legal), a port of BuildAssistant::isLocationLegalToBuild for what the observation shows: the footprints of
what stands there (including the factory exit rectangles), the map edge, passable and flat ground, and shroud.
"""
import json
import os
import re

import numpy as np

from warroom.gamedata import GameData
from warroom.supply_align import _Templates

TRAINER = os.environ.get("WARROOM_TRAINER", r"C:\WarRoomBot\Trainer")     # (4 Nov) as ladder.py: a host runs with its own trainer folder
VOCAB = os.path.join(TRAINER, "UserData", "WarRoom", "templates.json")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "place_rules.json")


def build(game_dir: str = TRAINER) -> dict:
    g = GameData.load(game_dir, use_cache=False)
    tp = _Templates(g)
    with open(VOCAB, encoding="utf-8") as f:
        names = [r[0] for r in json.load(f)]
    text = g.fs.read_text(r"Data\INI\GameData.ini") or ""
    const = {k: float(re.search(k + r"\s*=\s*([-0-9.]+)", text).group(1))
             for k in ("AllowedHeightVariationForBuilding", "SupplyBuildBorder", "MinDistFromEdgeOfMapForBuild")}
    foot = {}
    for i, n in enumerate(names):
        fp = tp.footprint(n)
        info = g.by_name.get(n)
        if fp and info is not None:
            num = lambda k: float(tp._lookup(n, k) or 0)
            foot[str(i)] = [fp["shape"], fp["major"], fp["minor"], int("IMMOBILE" in info.kindof), int("STRUCTURE" in info.kindof),
                            int("CANNOT_BUILD_NEAR_SUPPLIES" in info.kindof), num("FactoryExitWidth"), num("FactoryExtraBibWidth"),
                            int("SUPPLY_SOURCE" in info.kindof)]
    return {"constants": const, "footprints": foot}


if __name__ == "__main__":
    t = build()
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(t, f, indent=0)
    print(len(t["footprints"]), "footprints;", t["constants"])


def _corners(cx, cy, major, minor, a):
    """Corners of oriented boxes: centres (N,), radii and angle scalars or (N,): (N, 4, 2)."""
    c, s = np.cos(a), np.sin(a)
    out = []
    for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
        lx, ly = sx * major, sy * minor
        out.append(np.stack([cx + lx * c - ly * s, cy + lx * s + ly * c], -1))
    return np.stack(out, 1)


def _boxes_overlap(c1, h1, a1, c2, h2, a2):
    """Separating axis test of oriented boxes. c1 (N,2) centres, h1 (2,) half sizes, a1 angle; c2/h2/a2 one box. -> (N,) bool"""
    d = c2[None, :] - c1
    hit = np.ones(len(c1), bool)
    for ang in (a1, a1 + np.pi / 2, a2, a2 + np.pi / 2):
        ax = np.array([np.cos(ang), np.sin(ang)])
        r1 = h1[0] * abs(np.cos(a1 - ang)) + h1[1] * abs(np.sin(a1 - ang))
        r2 = h2[0] * abs(np.cos(a2 - ang)) + h2[1] * abs(np.sin(a2 - ang))
        hit &= np.abs(d @ ax) < r1 + r2
    return hit


GRIDS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "terrain")


def grid_file(map_name: str) -> str:
    return os.path.join(GRIDS, re.sub(r"[^A-Za-z0-9]+", "_", map_name or "").strip("_") + ".grid")


def load_grid(map_name: str):
    """The static part of BuildAssistant's checkSampleBuildLocation for a map, dumped by WarRoomTrainer_grid.exe
    (WARROOM_TERRAIN_GRID=<file>, WarRoomObs.cpp dumpBuildGrid): per 10-unit cell, bit0 terrain tile restricts construction, bit1 pathfind
    cell is water/cliff/impassable, bit2 no cell. Returns (cells (ny, nx) uint8, lo (x, y), hi (x, y), edge margin) or None."""
    path = grid_file(map_name)
    if not os.path.isfile(path):
        return None
    with open(path, "rb") as f:
        head = f.readline().split()
        nx, ny = int(head[0]), int(head[1])
        cells = np.frombuffer(f.read(nx * ny), np.uint8).reshape(ny, nx)
    return cells, (float(head[2]), float(head[3])), (float(head[4]), float(head[5])), float(head[6])


def footprint_samples(major: float, minor: float, res: float = 10.0):
    """Local sample points of BuildAssistant::iterateFootprint (the engine's loops, incl. the clamp to the far edge)."""
    def axis(h):
        out, v = [], -h
        while v < h + res:
            out.append(min(v, h))
            v += res
        return out
    return [(x, y) for y in axis(minor) for x in axis(major)]


class Legal:
    """The game's placement test from the observation, for many centres at once."""
    def __init__(self, path: str = OUT, map_name: str | None = None):
        with open(path, encoding="utf-8") as f:
            r = json.load(f)
        self.k = r["constants"]
        self.fp = {int(i): v for i, v in r["footprints"].items()}
        self.set_map(map_name)

    def set_map(self, map_name: str | None) -> None:
        """Use the exact terrain test when this map's grid file exists (else the observation's coarse planes, as before)."""
        self.grid = load_grid(map_name) if map_name else None

    def box(self, tmpl: int):
        v = self.fp.get(int(tmpl))
        return None if v is None else (v[1], v[1] if v[0] != "BOX" else v[2])

    def __call__(self, obs, tmpl: int, angle: float, xs, ys, builder_ok: bool = True):
        """Which of the centres (map fractions 0..1, arrays) the game lets this template stand on: bool array."""
        from bot import obs_spec as S
        E = S.ENTITY.index
        v = self.fp.get(int(tmpl))
        xs, ys = np.asarray(xs, float), np.asarray(ys, float)
        ok = np.ones(len(xs), bool)
        if v is None:
            return ok
        W, H = float(obs.header["map_w"]), float(obs.header["map_h"])
        cx, cy = xs * W, ys * H
        major, minor = v[1], (v[1] if v[0] != "BOX" else v[2])
        exit_w, extra = v[6], v[7]
        pl = lambda n: obs.planes[S.PLANE_NAMES.index(n)]
        grid = pl("passable").shape[0]
        # terrain: every sample of the footprint on passable, flat ground, the edge border, and clear (not shrouded) at the centre
        edge = self.k["MinDistFromEdgeOfMapForBuild"]
        c, s = np.cos(angle), np.sin(angle)
        if self.grid is not None:
            # exact (31 Oct): the engine's own samples across the footprint against the dumped grid; the engine's height test
            # reads the ground at the LOCAL sample coordinates (a quirk: it varies with the template only), so it is not modelled
            cells, glo, ghi, marg = self.grid
            ny_, nx_ = cells.shape
            for lx, ly in footprint_samples(major, minor):
                px, py = cx + lx * c - ly * s, cy + lx * s + ly * c
                ok &= (px >= glo[0] + marg) & (px <= ghi[0] - marg) & (py >= glo[1] + marg) & (py <= ghi[1] - marg)
                gx, gy = np.floor(px / 10.0).astype(int), np.floor(py / 10.0).astype(int)
                inside = (gx >= 0) & (gx < nx_) & (gy >= 0) & (gy < ny_)
                ok &= inside & (cells[np.clip(gy, 0, ny_ - 1), np.clip(gx, 0, nx_ - 1)] == 0)
            loc = np.zeros((0, 2))
        else:
            loc = np.array([[sx, sy] for sx in (-1, -0.5, 0, 0.5, 1) for sy in (-1, -0.5, 0, 0.5, 1)])
        lo, hi = np.full(len(xs), np.inf), np.full(len(xs), -np.inf)
        for sx, sy in loc:
            lx, ly = sx * major, sy * minor
            px, py = cx + lx * c - ly * s, cy + lx * s + ly * c
            ok &= (px >= edge) & (px <= W - edge) & (py >= edge) & (py <= H - edge)
            gx = np.clip((px / W * grid).astype(int), 0, grid - 1)
            gy = np.clip((py / H * grid).astype(int), 0, grid - 1)
            ok &= pl("passable")[gy, gx] > 0
            h = pl("height")[gy, gx].astype(float) * 2.0
            lo, hi = np.minimum(lo, h), np.maximum(hi, h)
        if self.grid is None:
            ok &= (hi - lo) <= self.k["AllowedHeightVariationForBuilding"] + 2.0      # the plane keeps height in steps of 2
        gx = np.clip((cx / W * grid).astype(int), 0, grid - 1)
        gy = np.clip((cy / H * grid).astype(int), 0, grid - 1)
        ok &= pl("fog")[gy, gx] == 255
        # objects: what stands there (structures and other immobile things, seen or remembered)
        en = obs.entities
        mine = np.stack([cx, cy], -1)
        me = np.array([major, minor])
        mb = np.array([major + extra, (minor + extra) if v[0] == "BOX" else major + extra])
        exit_c = None
        if exit_w > 0:
            off = major + exit_w / 2
            exit_c = mine + np.array([np.cos(angle), np.sin(angle)]) * off
        for r in range(len(obs.ids)):
            t = int(en[r, E("template")])
            o = self.fp.get(t)
            if o is None or not o[3] or not ok.any():
                continue
            if en[r, E("hp")] <= 0:
                continue
            ox, oy = float(en[r, E("x")]) * W, float(en[r, E("y")]) * H
            oa = float(np.arctan2(en[r, E("sin")], en[r, E("cos")]))
            omaj, omin = o[1], (o[1] if o[0] != "BOX" else o[2])
            oc = np.array([ox, oy])
            near = ok & (np.hypot(cx - ox, cy - oy) < 2 * (major + minor + omaj + omin + 80))
            if not near.any():
                continue
            idx = np.nonzero(near)[0]
            hit = _boxes_overlap(mine[idx], me, angle, oc, np.array([omaj, omin]), oa)
            # structures also keep their bib / exit area free (BuildAssistant::isLocationClearOfObjects)
            hb = np.array([omaj + o[7], (omin + extra) if o[0] == "BOX" else omaj + o[7]])
            if o[4]:
                hit |= _boxes_overlap(mine[idx], mb, angle, oc, hb, oa)
            if exit_c is not None:
                hit |= _boxes_overlap(exit_c[idx], np.array([exit_w / 2, minor]), angle, oc, hb, oa)
            if o[6] > 0:
                his_exit = oc + np.array([np.cos(oa), np.sin(oa)]) * (omaj + o[6] / 2)
                hit |= _boxes_overlap(mine[idx], mb, angle, his_exit, np.array([o[6] / 2, omaj if o[0] != "BOX" else omin]), oa)
                if exit_c is not None:
                    hit |= _boxes_overlap(exit_c[idx], np.array([exit_w / 2, minor]), angle, his_exit,
                                          np.array([o[6] / 2, omaj if o[0] != "BOX" else omin]), oa)
            ok[idx[hit]] = False
            # a Supply Center keeps SupplyBuildBorder away from supply sources
            if v[5] and o[8]:
                bord = self.k["SupplyBuildBorder"]
                ok[idx[_boxes_overlap(mine[idx], me, angle, oc, np.array([omaj + bord, omin + bord]), oa)]] = False
        return ok
