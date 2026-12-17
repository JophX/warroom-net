"""Map files: where the supplies, oil derricks and start positions are, and a picture to draw on.

A build order only means something on its map: "workers to the pile behind your base", "first
Technical to the middle oil". Replays give positions in world units; the map file says what is at
those positions. Maps are read straight from your Maps folder (GeneralsOnline keeps every ranked map
there), never from the game while it runs.

The .map format: an optional "EAR" header with RefPack compression, then "CkMp" chunks. Objects
are listed with their template name and world position; waypoints named Player_N_Start mark the
bases. World units: 10 per height-map cell, with (0, 0) at the corner of the playable area.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import threading
import time

from . import paths

XY = 10.0                  # world units per height-map cell
CACHE_VERSION = 3

SUPPLY = {"SupplyWarehouse", "SupplyDock", "SupplyPile", "SupplyPileSmall", "ToxinRepository"}
TECH_NAMES = {
    "TechOilDerrick": "oil derrick", "TechHospital": "hospital", "TechOilRefinery": "oil refinery",
    "TechArtilleryPlatform": "artillery platform", "TechReinforcementPad": "reinforcement pad",
    "TechRepairPad": "repair pad", "TechRepairbay": "repair bay",
}


# ---------------------------------------------------------------------- RefPack
def refpack(data: bytes, p: int = 0) -> bytes:
    """Decompress EA's RefPack (QFS) stream starting at p."""
    flags = data[p]
    p += 2
    big = flags & 0x80
    if flags & 0x01:
        p += 4 if big else 3              # compressed size, not needed
    if big:
        size = int.from_bytes(data[p:p + 4], "big")
        p += 4
    else:
        size = int.from_bytes(data[p:p + 3], "big")
        p += 3
    out = bytearray()
    n = len(data)
    while p < n:
        b0 = data[p]
        if b0 < 0x80:
            b1 = data[p + 1]
            p += 2
            lit = b0 & 3
            ref_len = ((b0 & 0x1C) >> 2) + 3
            ref_off = ((b0 & 0x60) << 3) + b1 + 1
        elif b0 < 0xC0:
            b1, b2 = data[p + 1], data[p + 2]
            p += 3
            lit = (b1 >> 6) & 3
            ref_len = (b0 & 0x3F) + 4
            ref_off = ((b1 & 0x3F) << 8) + b2 + 1
        elif b0 < 0xE0:
            b1, b2, b3 = data[p + 1], data[p + 2], data[p + 3]
            p += 4
            lit = b0 & 3
            ref_len = ((b0 & 0x0C) << 6) + b3 + 5
            ref_off = ((b0 & 0x10) << 12) + (b1 << 8) + b2 + 1
        elif b0 < 0xFC:
            p += 1
            lit = ((b0 & 0x1F) << 2) + 4
            ref_len = 0
            ref_off = 0
        else:
            p += 1
            lit = b0 & 3
            out += data[p:p + lit]
            break
        out += data[p:p + lit]
        p += lit
        if ref_len:
            start = len(out) - ref_off
            if ref_off >= ref_len:
                out += out[start:start + ref_len]
            else:
                for i in range(ref_len):
                    out.append(out[start + i])
    if len(out) < size:
        raise ValueError("truncated map data")
    return bytes(out[:size])


def unpack_map(raw: bytes) -> bytes:
    if raw[:4] == b"EAR\0":
        return refpack(raw, 8)
    return raw


# ---------------------------------------------------------------------- chunks
class _Reader:
    def __init__(self, data: bytes):
        self.d = data
        self.p = 0

    def u8(self):
        v = self.d[self.p]
        self.p += 1
        return v

    def u16(self):
        v = struct.unpack_from("<H", self.d, self.p)[0]
        self.p += 2
        return v

    def i32(self):
        v = struct.unpack_from("<i", self.d, self.p)[0]
        self.p += 4
        return v

    def u32(self):
        v = struct.unpack_from("<I", self.d, self.p)[0]
        self.p += 4
        return v

    def f32(self):
        v = struct.unpack_from("<f", self.d, self.p)[0]
        self.p += 4
        return v

    def astr(self):
        n = self.u16()
        s = self.d[self.p:self.p + n].decode("latin-1", "replace")
        self.p += n
        return s

    def ustr(self):
        n = self.u16()
        s = self.d[self.p:self.p + 2 * n].decode("utf-16-le", "replace")
        self.p += 2 * n
        return s


def _dict(r: _Reader, names: dict) -> dict:
    out = {}
    for _ in range(r.u16()):
        kt = r.i32()
        typ, key = kt & 0xFF, names.get(kt >> 8, str(kt >> 8))
        if typ == 0:
            out[key] = bool(r.u8())
        elif typ == 1:
            out[key] = r.i32()
        elif typ == 2:
            out[key] = r.f32()
        elif typ == 3:
            out[key] = r.astr()
        elif typ == 4:
            out[key] = r.ustr()
        else:
            raise ValueError(f"unknown dict type {typ}")
    return out


def parse_map(raw: bytes) -> dict:
    """Height map, objects (template, position, properties) and the playable area of a .map file."""
    d = unpack_map(raw)
    if d[:4] != b"CkMp":
        raise ValueError("not a map file")
    r = _Reader(d)
    r.p = 4
    names = {}
    for _ in range(r.i32()):
        n = r.u8()
        s = d[r.p:r.p + n].decode("latin-1")
        r.p += n
        names[r.u32()] = s
    out = {"objects": [], "width": 0, "height": 0, "border": 0, "bounds": []}

    def walk(end: int):
        while r.p + 10 <= end:
            cid, ver, size = r.u32(), r.u16(), r.i32()
            name = names.get(cid, "")
            body_end = r.p + size
            if name == "HeightMapData":
                w, h = r.i32(), r.i32()
                border = r.i32() if ver >= 3 else 0
                bounds = []
                if ver >= 4:
                    for _ in range(r.i32()):
                        bounds.append((r.i32(), r.i32()))
                n = r.i32()
                out.update(width=w, height=h, border=border, bounds=bounds, heights=d[r.p:r.p + n])
            elif name == "ObjectsList":
                walk(body_end)
            elif name == "Object":
                x, y = r.f32(), r.f32()
                r.f32()                            # height above the ground, not needed
                angle = r.f32()
                flags = r.i32()
                tname = r.astr()
                props = _dict(r, names) if ver >= 2 else {}
                out["objects"].append({"name": tname, "x": x, "y": y, "angle": angle, "flags": flags, "props": props})
            elif name == "WorldInfo":
                out["world"] = _dict(r, names)
            r.p = body_end
    walk(len(d))
    return out


# ---------------------------------------------------------------------- object ids
F_ROAD = 0x02 | 0x04
F_BRIDGE1, F_BRIDGE2 = 0x10, 0x20
RENAMED = {"AmericaTankLeopard": "AmericaTankCrusader", "AmericaVehicleHumVee": "AmericaVehicleHumvee"}


def object_ids(m: dict, info, multiplayer: bool = True) -> dict[int, int]:
    """Map object index -> the object id the game gives it when a match starts.

    Replays name targets by object id ("dock at object 233"), so this is what turns an order
    into "workers to the supply pile behind your base". It follows GameLogic::startNewGame:
    bridges first (one GenericBridge per bridge pair, then landmark bridges), then every other
    map object in file order, except trees, props and, in online games, clutter that building
    clears away (fences excepted). `info(name)` gives a template's kind set, fence width and
    bridge flag, or None when the game has no such template.
    """
    objs = m["objects"]
    out: dict[int, int] = {}
    nid = 1
    i = 0
    while i < len(objs):                                   # W3DBridgeBuffer::loadBridges
        if objs[i]["flags"] & F_BRIDGE1 and i + 1 < len(objs) and objs[i + 1]["flags"] & F_BRIDGE2:
            nid += 1
            i += 2
            continue
        i += 1
    for k, o in enumerate(objs):                           # landmark bridges
        if o["flags"] & (F_ROAD | F_BRIDGE1 | F_BRIDGE2):
            continue
        t = info(RENAMED.get(_short(o["name"]), _short(o["name"])))
        if t and (t["bridge"] or "WALK_ON_TOP_OF_WALL" in t["kind"]):
            out[k] = nid
            nid += 1
    for k, o in enumerate(objs):
        if o["flags"] & (F_ROAD | F_BRIDGE1 | F_BRIDGE2):
            continue
        t = info(RENAMED.get(_short(o["name"]), _short(o["name"])))
        if t is None or t["bridge"] or "WALK_ON_TOP_OF_WALL" in t["kind"]:
            continue
        kind = t["kind"]
        if "OPTIMIZED_TREE" in kind or "PROP" in kind:
            continue
        if multiplayer and "CLEARED_BY_BUILD" in kind and not t["fence"]:
            continue
        out[k] = nid
        nid += 1
    return out


def template_info(table, fallback=None):
    """info(name) for object_ids, from a version table (fence/bridge fields from `fallback` when
    the table predates them)."""
    low = {}
    for src in ([fallback] if fallback is not None else []) + [table]:
        for o in src.objects.values():
            low[o["name"].lower()] = o
    extra = {o["name"].lower(): o for o in fallback.objects.values()} if fallback is not None else {}

    def info(name: str):
        o = low.get(name.lower())
        if o is None:
            return None
        f = o if "fence" in o else extra.get(name.lower(), {})
        return {"kind": set(o["kind"]), "fence": f.get("fence", 0.0), "bridge": f.get("bridge", False)}
    return info


# ---------------------------------------------------------------------- what's on the map
def _short(name: str) -> str:
    return name.split("/")[-1]


def _inside(play: dict, x: float, y: float, margin: float = 60) -> bool:
    return play["x0"] - margin <= x <= play["x1"] + margin and play["y0"] - margin <= y <= play["y1"] + margin


def landmarks(m: dict, ids: dict | None = None) -> dict:
    """Start positions, supply sources (grouped into fields) and tech buildings, in world units,
    each with the object id it gets in a match when `ids` (from object_ids) is given."""
    ids = ids or {}
    w, h, b = m["width"], m["height"], m["border"]
    play = {"x0": 0, "y0": 0, "x1": (w - 2 * b) * XY, "y1": (h - 2 * b) * XY}
    if m.get("bounds"):
        bx, by = m["bounds"][0]
        if bx > 0 and by > 0:
            play = {"x0": 0, "y0": 0, "x1": bx * XY, "y1": by * XY}
    starts, supplies, tech = {}, [], []
    for k, o in enumerate(m["objects"]):
        nm = _short(o["name"])
        if "Waypoint" in o["name"]:
            wn = str(o["props"].get("waypointName", ""))
            if wn.startswith("Player_") and wn.endswith("_Start"):
                try:
                    starts[int(wn.split("_")[1])] = [round(o["x"]), round(o["y"])]
                except ValueError:
                    pass
            continue
        if not _inside(play, o["x"], o["y"]):
            continue                    # map makers park unused objects off the map
        if nm in SUPPLY:
            supplies.append({"id": ids.get(k), "x": round(o["x"]), "y": round(o["y"]), "kind": nm,
                             "a": round(o["angle"], 3)})
        elif nm in TECH_NAMES:
            tech.append({"id": ids.get(k), "x": round(o["x"]), "y": round(o["y"]), "kind": TECH_NAMES[nm]})
    # piles placed together are one place to a player: "the supplies on your left"
    fields: list[dict] = []
    for s in supplies:
        near = [f for f in fields if any(math.hypot(s["x"] - q["x"], s["y"] - q["y"]) < 160 for q in f["piles"])]
        if near:
            keep = near[0]
            for f in near[1:]:
                keep["piles"] += f["piles"]
                fields.remove(f)
            keep["piles"].append(s)
        else:
            fields.append({"piles": [s]})
    out_fields = []
    for i, f in enumerate(fields):
        xs = [q["x"] for q in f["piles"]]
        ys = [q["y"] for q in f["piles"]]
        out_fields.append({"i": i, "x": round(sum(xs) / len(xs)), "y": round(sum(ys) / len(ys)), "n": len(f["piles"]),
                           "ids": [q["id"] for q in f["piles"] if q["id"] is not None],
                           "piles": [{"x": q["x"], "y": q["y"], "kind": q["kind"], "a": q["a"]} for q in f["piles"]],
                           "dock": any(q["kind"] in ("SupplyDock", "SupplyWarehouse") for q in f["piles"])})
    return {"starts": {str(k): v for k, v in sorted(starts.items())}, "fields": out_fields, "tech": tech,
            "play": play, "size": [w, h], "border": b}


# ---------------------------------------------------------------------- picture
def render(m: dict, out_png: str, tga: str | None = None, px: int = 560) -> dict:
    """The playable area as the in-game radar shows it, north up: the map's own preview picture
    (stretched back to the map's real shape) over a relief shaded from the height map."""
    from PIL import Image, ImageChops, ImageFilter
    import numpy as np
    w, h, b = m["width"], m["height"], m["border"]
    hm = np.frombuffer(m["heights"], dtype=np.uint8)[: w * h].reshape(h, w).astype(np.float32)
    lm = landmarks(m)
    pw, ph = max(1, int(lm["play"]["x1"] / XY)), max(1, int(lm["play"]["y1"] / XY))
    area = hm[b:b + ph, b:b + pw]
    if area.size == 0:
        area = hm
    gy, gx = np.gradient(area)
    shade = np.clip(0.62 + (-gx - gy) * 0.05, 0.25, 1.0)
    lo, hi = np.percentile(area, 2), np.percentile(area, 98)
    norm = np.clip((area - lo) / max(1.0, hi - lo), 0, 1)
    scale = px / max(area.shape[1], area.shape[0])
    size = (max(1, int(area.shape[1] * scale)), max(1, int(area.shape[0] * scale)))
    relief = Image.fromarray((shade[::-1] * 255).astype(np.uint8)).resize(size, Image.BILINEAR)
    pic = None
    if tga and os.path.isfile(tga):
        try:
            pic = Image.open(tga).convert("RGB").resize(size, Image.BICUBIC)
        except Exception:
            pic = None
    if pic is None:
        base = np.stack([70 + 70 * norm, 80 + 70 * norm, 66 + 50 * norm], axis=-1)[::-1]
        pic = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8)).resize(size, Image.BILINEAR)
    shaded = ImageChops.multiply(pic, Image.merge("RGB", (relief, relief, relief)))
    out = Image.blend(pic, shaded, 0.55).filter(ImageFilter.SMOOTH)
    out.save(out_png)
    return {"w": out.width, "h": out.height}


# ---------------------------------------------------------------------- the library of maps
class Maps:
    """Finds the .map file for a replay's map path and caches what War Room needs from it."""

    def __init__(self, info_fn=None):
        self.dir = os.path.join(paths.DATA_DIR, "maps")
        os.makedirs(self.dir, exist_ok=True)
        self.lock = threading.Lock()
        self.mem: dict[str, dict | None] = {}
        self._index = None
        self._indexed = 0.0
        self.info_fn = info_fn          # () -> info(name) for object_ids, from the current game data

    def _folders(self) -> list[str]:
        out = [os.path.join(paths.zh_user_dir(), "Maps")]
        return [d for d in out if os.path.isdir(d)]

    def _find(self, map_path: str) -> str | None:
        """'userdata/maps/[rank] blue hole zh v1' -> the .map file in your Maps folder."""
        base = (map_path or "").replace("\\", "/").rstrip("/").split("/")[-1]
        if not base:
            return None
        # GeneralsOnline adds maps as you meet them, so a miss looks again (at most every few minutes)
        if self._index is None or (base.lower() not in self._index and time.time() - self._indexed > 300):
            idx = {}
            for root in self._folders():
                try:
                    for n in os.listdir(root):
                        f = os.path.join(root, n, n + ".map")
                        if os.path.isfile(f):
                            idx.setdefault(n.lower(), f)
                except OSError:
                    pass
            self._index, self._indexed = idx, time.time()
        return self._index.get(base.lower())

    def key(self, map_path: str) -> str:
        base = (map_path or "").replace("\\", "/").rstrip("/").split("/")[-1].lower()
        return hashlib.sha1(base.encode("utf-8")).hexdigest()[:12]

    def get(self, map_path: str) -> dict | None:
        """Landmarks (with object ids) plus a picture for this map, or None when the map isn't on this PC."""
        k = self.key(map_path)
        with self.lock:
            if k in self.mem:
                return self.mem[k]
        meta_f = os.path.join(self.dir, k + ".json")
        try:
            with open(meta_f, "r", encoding="utf-8") as f:
                meta = json.load(f)
            if meta.get("v") == CACHE_VERSION:
                with self.lock:
                    self.mem[k] = meta
                return meta
        except Exception:
            pass
        f = self._find(map_path)
        meta = None
        if f:
            try:
                with open(f, "rb") as fh:
                    raw = fh.read()
                m = parse_map(raw)
                info = self.info_fn() if self.info_fn else None
                ids = object_ids(m, info) if info else {}
                meta = landmarks(m, ids)
                tga = os.path.splitext(f)[0] + ".tga"
                pic = render(m, os.path.join(self.dir, k + ".png"), tga)
                meta.update(v=CACHE_VERSION, key=k, file=os.path.basename(f), image=k + ".png", image_size=pic,
                            ids_known=bool(ids), crc=hashlib.sha1(raw).hexdigest()[:10])
                if info:                # without game data the object ids are unknown: don't keep that answer
                    with open(meta_f, "w", encoding="utf-8") as fh:
                        json.dump(meta, fh)
                else:
                    return meta
            except Exception as e:
                meta = None
                print("map read failed", f, e)
        with self.lock:
            self.mem[k] = meta
        return meta

    def image_path(self, k: str) -> str | None:
        p = os.path.join(self.dir, os.path.basename(k) + ".png")
        return p if os.path.isfile(p) else None


def dist(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])
