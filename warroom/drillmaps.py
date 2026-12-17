"""Drill maps: small skirmish maps that reset a micro drill in two logic frames, never reloading.

A drill map is a copy of a real ranked map (its terrain, start points and lighting) with the
objects cleared, a flat arena pressed into the middle, a map.ini that changes only what the drill
needs, and scripts on the civilian side that spawn, judge, score and reset the drill.

Engine facts the scripts are built on (EA source, GeneralsMD):
- In skirmish only the FactionCivilian side of the map stays a side (SidesList::prepareForMP_or_Skirmish),
  and it keeps its own scripts: the skirmish table holds duplicates, so SkirmishScripts.scb never
  touches them. Its default team "teamPlyrCivilian" survives, and PLAYER_RELATES_PLAYER makes it
  hostile to you. You are always slot 0 in skirmish: team "teamplayer0"; "<Local Player>" names you.
- Scripts must stay on the civilian side ONLY. The human player is handed a copy of the skirmish
  civilian list (Player::initFromDict, "Human player gets scripts from CIVILIAN player"): normally
  the standard music scripts, but once any other side carries a script the standard file isn't
  loaded and you get a copy of the MAP's civilian scripts, renamed: "PlyrCivilian" becomes you
  (so "civilians vs you" turns into "you vs you"), counters and flags get a "0" suffix. build()
  refuses such maps.
- A skirmish AI is renamed "<its skirmish side><start position>", e.g. "SkirmishChina1", and gets the
  standard AI scripts. idle_ai() stops it building anything, by every name it could have.
- FileSystem::doesFileExist caches "no" for the life of the game: a map.ini or map.str added to a
  folder the running game already looked in stays invisible until a restart. Write all files at once.
- A unit keeps its script name until the end of the frame it is deleted in (the name is released
  in the Object destructor, run by processDestroyList), and a spawn under a name still held by a
  living object is refused ("already exists. Failed Create"). So a reset deletes in frame N+1 and
  spawns in frame N+2: the respawn group sits before the detect group, and each side runs its
  top-level scripts, then its groups, in file order.
- Scripts and conditions are stored with their internal name; the engine re-matches by name when
  enum numbers differ between builds, so these maps survive GeneralsOnline adding actions.

Build them with `python -m warroom.drillmaps` (writes into your Maps folder).
"""

from __future__ import annotations

import math
import os
import shutil
import struct
from dataclasses import dataclass, field

import numpy as np

from . import mapini
from . import maps as mapfile
from . import paths
from . import settings
from .gamedata import get_gamedata

BASE_MAP = "[RANK] TD NoBugsCars ZH v1"
HEIGHT_SCALE = 10.0 / 16.0           # MAP_HEIGHT_SCALE: world height per height-map step

# ---------------------------------------------------------------------- script templates
# Enum position and parameter types, from Scripts.h / ScriptEngine::init (EA source).
PT = {n: i for i, n in enumerate(
    "INT REAL SCRIPT TEAM COUNTER FLAG COMPARISON WAYPOINT BOOLEAN TRIGGER_AREA TEXT_STRING SIDE SOUND "
    "SCRIPT_SUBROUTINE UNIT OBJECT_TYPE COORD3D ANGLE TEAM_STATE RELATION AI_MOOD DIALOG MUSIC MOVIE "
    "WAYPOINT_PATH LOCALIZED_TEXT BRIDGE KIND_OF_PARAM ATTACK_PRIORITY_SET RADAR_EVENT_TYPE SPECIAL_POWER "
    "SCIENCE UPGRADE".split())}
INTS = {"INT", "BOOLEAN", "COMPARISON", "RELATION", "AI_MOOD"}
REALS = {"REAL", "ANGLE"}
ACTIONS = {
    "NO_OP": (5, []),
    "SET_FLAG": (1, ["FLAG", "BOOLEAN"]),
    "SET_COUNTER": (2, ["COUNTER", "INT"]),
    "INCREMENT_COUNTER": (15, ["INT", "COUNTER"]),
    "SET_MILLISECOND_TIMER": (20, ["COUNTER", "REAL"]),
    "STOP_TIMER": (149, ["COUNTER"]),
    "ENABLE_SCRIPT": (8, ["SCRIPT"]),
    "DISABLE_SCRIPT": (9, ["SCRIPT"]),
    "UNIT_SPAWN_NAMED_LOCATION_ORIENTATION": (309, ["UNIT", "OBJECT_TYPE", "TEAM", "COORD3D", "ANGLE"]),
    "NAMED_DELETE": (71, ["UNIT"]),
    "NAMED_ATTACK_NAMED": (39, ["UNIT", "UNIT"]),
    "NAMED_HUNT": (59, ["UNIT"]),
    "PLAYER_RELATES_PLAYER": (86, ["SIDE", "SIDE", "RELATION"]),
    "DISPLAY_COUNTER": (236, ["COUNTER", "LOCALIZED_TEXT"]),
    "DISPLAY_COUNTDOWN_TIMER": (160, ["COUNTER", "LOCALIZED_TEXT"]),
    "HIDE_COUNTER": (237, ["COUNTER"]),
    "MOVE_CAMERA_TO": (14, ["WAYPOINT", "REAL", "REAL", "REAL", "REAL"]),
    "SHOW_MILITARY_CAPTION": (139, ["TEXT_STRING", "INT"]),         # map.str label, milliseconds
    "NAMED_SET_HELD": (225, ["UNIT", "BOOLEAN"]),                   # can't move; fires, but no special powers
    "NAMED_SET_ATTITUDE": (45, ["UNIT", "AI_MOOD"]),                # AI_SLEEP -2: never auto-acquires
    "MAP_REVEAL_ALL_PERM": (229, ["SIDE"]),
    "NAMED_FIRE_SPECIAL_POWER_AT_NAMED": (169, ["UNIT", "SPECIAL_POWER", "UNIT"]),
    "NAMED_DAMAGE": (70, ["UNIT", "INT"]),                          # DAMAGE_UNRESISTABLE: armor plays no part
    "PLAYER_DISABLE_BASE_CONSTRUCTION": (62, ["SIDE"]),             # no-op for a player that doesn't exist
    "PLAYER_DISABLE_UNIT_CONSTRUCTION": (64, ["SIDE"]),
}
CONDITIONS = {
    "CONDITION_FALSE": (0, []),
    "CONDITION_TRUE": (3, []),
    "COUNTER": (1, ["COUNTER", "COMPARISON", "INT"]),
    "FLAG": (2, ["FLAG", "BOOLEAN"]),
    "TIMER_EXPIRED": (4, ["COUNTER"]),
    "UNIT_HEALTH": (52, ["UNIT", "COMPARISON", "INT"]),
    "NAMED_DESTROYED": (15, ["UNIT"]),
    "NAMED_NOT_DESTROYED": (16, ["UNIT"]),
    "NAMED_ATTACKED_BY_PLAYER": (21, ["UNIT", "SIDE"]),             # last damage came from that player
    "PLAYER_HAS_N_OR_FEWER_BUILDINGS": (32, ["SIDE", "INT"]),       # false when the player doesn't exist
    "PLAYER_TRIGGERED_SPECIAL_POWER": (60, ["SIDE", "SPECIAL_POWER"]),
    "PLAYER_TRIGGERED_SPECIAL_POWER_FROM_NAMED": (63, ["SIDE", "SPECIAL_POWER", "UNIT"]),
    "START_POSITION_IS": (107, ["SIDE", "INT"]),                    # start 1, 2, ... (Player_1_Start = 1)
}
LT, LE, EQ, GE, GT, NE = range(6)        # Parameter comparison values
ENEMIES, NEUTRAL, ALLIES = range(3)      # Relationship values
PLAYER_SCRIPTS_VERSION = 5               # K_SCRIPTS_DATA_VERSION_1 follows the 1..4 enums in Scripts.cpp

ME, ME_TEAM = "<Local Player>", "teamplayer0"
FOE, FOE_TEAM = "PlyrCivilian", "teamPlyrCivilian"
MAX_START_POSITIONS = 8
TECHNICAL = "GLAVehicleTechnicalChassisOne"   # not the random GLAVehicleTechnical: its reskins escape overrides


@dataclass
class Op:
    """One condition or action: its internal name and parameter values, in template order."""
    name: str
    args: tuple = ()

    def __post_init__(self):
        tmpl = (CONDITIONS if self.name in CONDITIONS else ACTIONS).get(self.name)
        if tmpl is None:
            raise KeyError(self.name)
        if len(tmpl[1]) != len(self.args):
            raise ValueError(f"{self.name} takes {len(tmpl[1])} parameters, got {len(self.args)}")


def A(name, *args):
    return Op(name, args)


C = A


@dataclass
class Script:
    name: str
    when: list                      # OR of ANDs: [[cond, cond], [cond]]; a flat list is one AND
    do: list
    once: bool = False
    active: bool = True
    comment: str = ""

    def ors(self) -> list:
        if self.when and isinstance(self.when[0], Op):
            return [self.when]
        return self.when


@dataclass
class Group:
    name: str
    scripts: list
    active: bool = True


@dataclass
class Drill:
    folder: str
    title: str
    groups: list                    # on the civilian side, in evaluation order
    map_ini: str
    strings: dict                   # map.str label -> text
    waypoints: dict = field(default_factory=dict)       # name -> (x, y)
    notes: list = field(default_factory=list)


# ---------------------------------------------------------------------- chunk files
class Chunky:
    """A CkMp file: its name table and top-level chunks, with new names added as needed."""

    def __init__(self, raw: bytes):
        d = mapfile.unpack_map(raw)
        if d[:4] != b"CkMp":
            raise ValueError("not a map file")
        r = mapfile._Reader(d)
        r.p = 4
        self.names: dict[int, str] = {}
        for _ in range(r.i32()):
            n = r.u8()
            s = d[r.p:r.p + n].decode("latin-1")
            r.p += n
            self.names[r.u32()] = s
        self.ids = {v: k for k, v in self.names.items()}
        self.chunks: list[list] = []                    # [name, version, body]
        while r.p + 10 <= len(d):
            cid, ver, size = r.u32(), r.u16(), r.i32()
            self.chunks.append([self.names[cid], ver, d[r.p:r.p + size]])
            r.p += size

    def id(self, name: str) -> int:
        if name not in self.ids:
            nid = max(self.names) + 1 if self.names else 1
            self.names[nid] = name
            self.ids[name] = nid
        return self.ids[name]

    def get(self, name: str) -> list:
        return next(c for c in self.chunks if c[0] == name)

    def sub(self, body: bytes) -> list:
        """Nested chunks of a chunk body: [(name, version, bytes of the whole sub-chunk, body)]."""
        out, p = [], 0
        while p + 10 <= len(body):
            cid, ver, size = struct.unpack_from("<IHi", body, p)
            out.append((self.names[cid], ver, body[p:p + 10 + size], body[p + 10:p + 10 + size]))
            p += 10 + size
        return out

    def chunk(self, name: str, ver: int, body: bytes) -> bytes:
        return struct.pack("<IHi", self.id(name), ver, len(body)) + body

    def write(self) -> bytes:
        head = bytearray(b"CkMp" + struct.pack("<i", len(self.names)))
        for k, v in self.names.items():
            b = v.encode("latin-1")
            head += bytes([len(b)]) + b + struct.pack("<I", k)
        for name, ver, body in self.chunks:
            head += self.chunk(name, ver, body)
        return bytes(head)


class W:
    """Little-endian writer for chunk bodies (DataChunkOutput)."""

    def __init__(self, ck: Chunky):
        self.ck = ck
        self.b = bytearray()

    def i32(self, v):
        self.b += struct.pack("<i", int(v))
        return self

    def f32(self, v):
        self.b += struct.pack("<f", float(v))
        return self

    def u8(self, v):
        self.b += bytes([int(v) & 0xFF])
        return self

    def astr(self, s: str):
        e = s.encode("latin-1")
        self.b += struct.pack("<H", len(e)) + e
        return self

    def namekey(self, name: str):
        return self.i32((self.ck.id(name) << 8) | 3)

    def raw(self, data: bytes):
        self.b += data
        return self


def read_dict(r, names) -> list:
    """A Dict as [(key name, type, value)], keeping types so it can be written back unchanged."""
    out = []
    for _ in range(r.u16()):
        kt = r.i32()
        typ, key = kt & 0xFF, names[kt >> 8]
        val = {0: lambda: r.u8(), 1: r.i32, 2: r.f32, 3: r.astr, 4: r.ustr}[typ]()
        out.append((key, typ, val))
    return out


def write_dict(w: W, entries: list):
    w.b += struct.pack("<H", len(entries))
    for key, typ, val in entries:
        w.i32((w.ck.id(key) << 8) | typ)
        if typ == 0:
            w.u8(1 if val else 0)
        elif typ == 1:
            w.i32(val)
        elif typ == 2:
            w.f32(val)
        elif typ == 3:
            w.astr(val)
        else:
            e = val.encode("utf-16-le")
            w.b += struct.pack("<H", len(val)) + e


# ---------------------------------------------------------------------- scripts -> chunks
def _param(w: W, ptype: str, value):
    w.i32(PT[ptype])
    if ptype == "COORD3D":
        x, y, z = value
        w.f32(x).f32(y).f32(z)
        return
    w.i32(int(value) if ptype in INTS else 0)
    w.f32(float(value) if ptype in REALS else 0.0)
    w.astr("" if ptype in INTS or ptype in REALS else str(value))


def _op_chunk(ck: Chunky, chunk: str, ver: int, op: Op, table: dict) -> bytes:
    num, types = table[op.name]
    w = W(ck).i32(num).namekey(op.name).i32(len(types))
    for t, v in zip(types, op.args):
        _param(w, t, v)
    return ck.chunk(chunk, ver, bytes(w.b))


def _script_chunk(ck: Chunky, s: Script) -> bytes:
    w = W(ck).astr(s.name).astr(s.comment).astr("").astr("")
    w.u8(s.active).u8(s.once).u8(1).u8(1).u8(1).u8(0).i32(0)      # easy/normal/hard on, not a subroutine, no delay
    for conds in s.ors():
        inner = b"".join(_op_chunk(ck, "Condition", 4, c, CONDITIONS) for c in conds)
        w.raw(ck.chunk("OrCondition", 1, inner))
    for a in s.do:
        w.raw(_op_chunk(ck, "ScriptAction", 2, a, ACTIONS))
    return ck.chunk("Script", 2, bytes(w.b))


def _group_chunk(ck: Chunky, g: Group) -> bytes:
    gw = W(ck).astr(g.name).u8(g.active).u8(0)
    gw.raw(b"".join(_script_chunk(ck, s) for s in g.scripts))
    return ck.chunk("ScriptGroup", 2, bytes(gw.b))


# ---------------------------------------------------------------------- the map itself
def _sides(ck: Chunky, body: bytes, ver: int):
    """SidesList: side dicts (with build lists) and teams, as bytes up to the scripts."""
    r = mapfile._Reader(body)
    sides = []
    for _ in range(r.i32()):
        d = read_dict(r, ck.names)
        for _ in range(r.i32()):                                    # build list entries
            r.astr(), r.astr()
            r.p += 16 + 1 + 4
            if ver >= 3:
                r.astr()
                r.p += 4 + 3
        sides.append({k: v for k, _, v in d})
    if ver >= 2:
        for _ in range(r.i32()):
            read_dict(r, ck.names)
    return sides, body[:r.p]


def script_lists(ck: Chunky) -> tuple:
    """The SidesList chunk split up: (sides, bytes before the scripts, per-side script list chunks, civilian index)."""
    sl = ck.get("SidesList")
    sides, prefix = _sides(ck, sl[2], sl[1])
    (pname, pver, _, pbody), = ck.sub(sl[2][len(prefix):])
    if pname != "PlayerScriptsList" or pver != PLAYER_SCRIPTS_VERSION:
        raise ValueError(f"unexpected {pname} v{pver}")
    lists = ck.sub(pbody)
    if len(lists) != len(sides):
        raise ValueError(f"{len(lists)} script lists for {len(sides)} sides")
    civ = next(i for i, s in enumerate(sides) if s.get("playerFaction") == "FactionCivilian")
    return sides, prefix, lists, civ


def set_script_lists(ck: Chunky, prefix: bytes, bodies: list, sides: list, civ: int) -> None:
    """Write the per-side script list bodies back, refusing scripts on any side but the civilians'."""
    for i, body in enumerate(bodies):
        if i != civ and body:
            raise ValueError(f"side {sides[i].get('playerName')!r} has scripts: the human would get a renamed "
                             "copy of the civilian scripts (Player::initFromDict); keep scripts on the civilians")
    chunks = b"".join(ck.chunk("ScriptList", 1, body) for body in bodies)
    ck.get("SidesList")[2] = prefix + ck.chunk("PlayerScriptsList", PLAYER_SCRIPTS_VERSION, chunks)


def skirmish_ai_names(sides: list) -> list:
    """Every name a skirmish AI can get on this map: its skirmish side's name plus its start position."""
    return [f"{s['playerName']}{i}" for s in sides
            if s.get("playerName") and s.get("playerFaction") not in ("FactionCivilian", None, "")
            for i in range(MAX_START_POSITIONS)]


def idle_ai(sides: list) -> Script:
    """Frame 0: the AI opponent you add to start a skirmish may not build buildings or units."""
    acts = []
    for n in skirmish_ai_names(sides):
        acts += [A("PLAYER_DISABLE_BASE_CONSTRUCTION", n), A("PLAYER_DISABLE_UNIT_CONSTRUCTION", n)]
    return Script("WR idle AI", [C("CONDITION_TRUE")], acts, once=True,
                  comment="The AI keeps its starting Command Center and builder, and can't make anything.")


def _flatten(ck: Chunky, center: tuple, half: float, band: float) -> tuple:
    """Press a flat square arena into the height map; returns (ground height, heights array, info)."""
    c = ck.get("HeightMapData")
    body = bytearray(c[2])
    r = mapfile._Reader(bytes(body))
    w, h = r.i32(), r.i32()
    border = r.i32() if c[1] >= 3 else 0
    if c[1] >= 4:
        for _ in range(r.i32()):
            r.i32(), r.i32()
    n = r.i32()
    start = r.p
    hm = np.frombuffer(bytes(body[start:start + n]), dtype=np.uint8)[: w * h].reshape(h, w).astype(float)
    cx, cy = center[0] / 10.0 + border, center[1] / 10.0 + border
    hc, bc = half / 10.0, band / 10.0
    inner = hm[int(cy - hc):int(cy + hc) + 1, int(cx - hc):int(cx + hc) + 1]
    level = float(np.round(np.median(inner)))
    ys, xs = np.mgrid[0:h, 0:w]
    d = np.maximum(np.abs(xs - cx), np.abs(ys - cy))                # square distance from the centre, in cells
    t = np.clip((d - hc) / bc, 0.0, 1.0)
    t = t * t * (3 - 2 * t)                                         # smoothstep into the old terrain
    new = np.clip(np.round(level * (1 - t) + hm * t), 0, 255).astype(np.uint8)
    body[start:start + w * h] = new.tobytes()
    c[2] = bytes(body)
    return level * HEIGHT_SCALE, new, {"w": w, "h": h, "border": border}


def _objects(ck: Chunky, keep_waypoints: tuple, add: dict) -> None:
    """Clear every object except the start waypoints; add the drill's waypoints."""
    c = ck.get("ObjectsList")
    kept, template, next_id = [], None, 1
    for name, ver, whole, body in ck.sub(c[2]):
        r = mapfile._Reader(body)
        x, y, z, ang, flags = r.f32(), r.f32(), r.f32(), r.f32(), r.i32()
        tname = r.astr()
        d = read_dict(r, ck.names) if ver >= 2 else []
        props = {k: v for k, _, v in d}
        if "Waypoint" in tname:
            next_id = max(next_id, int(props.get("waypointID", 0)) + 1)
            if str(props.get("waypointName", "")).startswith(keep_waypoints):
                kept.append(whole)
                if template is None:
                    template = (ver, z, flags, tname, d)
    body = b"".join(kept)
    for wname, (x, y) in add.items():
        ver, z, flags, tname, d = template
        nd = []
        for k, typ, v in d:
            if k == "waypointID":
                v = next_id
            elif k in ("waypointName", "uniqueID"):
                v = wname
            nd.append((k, typ, v))
        next_id += 1
        w = W(ck).f32(x).f32(y).f32(z).f32(0.0).i32(flags).astr(tname)
        write_dict(w, nd)
        body += ck.chunk("Object", ver, bytes(w.b))
    c[2] = body
    ck.get("WaypointsList")[2] = struct.pack("<i", 0)            # the routes' waypoints are gone


def build(drill: Drill, base_dir: str, out_root: str, arena: tuple, gi: mapini.GameIni, half: float = 450.0) -> dict:
    """Write the drill's map folder (map, map.ini, map.str, preview) and return what was written."""
    base_map = os.path.join(base_dir, BASE_MAP + ".map")
    with open(base_map, "rb") as f:
        ck = Chunky(f.read())
    _flatten(ck, arena, half, 120.0)
    _objects(ck, ("Player_",), drill.waypoints)
    problems = mapini.lint(drill.map_ini, gi)
    if problems:
        raise ValueError(f"{drill.folder} map.ini: " + "; ".join(problems))
    sides, prefix, lists, civ = script_lists(ck)
    groups = [Group("WR AI", [idle_ai(sides)])] + drill.groups
    bodies = [b"".join(_group_chunk(ck, g) for g in groups) if i == civ else b"" for i in range(len(sides))]
    set_script_lists(ck, prefix, bodies, sides, civ)
    out_dir = os.path.join(out_root, drill.folder)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, drill.folder + ".map"), "wb") as f:
        f.write(ck.write())
    with open(os.path.join(out_dir, "map.ini"), "w", encoding="latin-1", newline="\r\n") as f:
        f.write(drill.map_ini)
    with open(os.path.join(out_dir, "map.str"), "w", encoding="latin-1", newline="\r\n") as f:
        for label, text in drill.strings.items():
            f.write(f'{label}\n"{text}"\nEND\n\n')
    tga = os.path.join(base_dir, BASE_MAP + ".tga")
    if os.path.isfile(tga):
        shutil.copyfile(tga, os.path.join(out_dir, drill.folder + ".tga"))
    return {"dir": out_dir, "scripts": sum(len(g.scripts) for g in drill.groups)}


# ---------------------------------------------------------------------- drill 1: Humvee kiting
def humvee_kiting(arena: tuple, z: float, gi: mapini.GameIni) -> Drill:
    """Humvee (TOW) against a Gattling Tank that hunts it. Fail = Humvee below 20% or dead.

    Numbers (GeneralsOnline data): Gattling gun 15 dmg / 400 ms, range 150, spins up after 2 and
    6 continuous shots and spins down after 1 s without firing (ContinuousFireCoast 1000); speed
    40. Humvee 240 HP, speed 60 (30 when badly damaged), TOW 30 dmg, 1 s between shots, 2 s
    reload, range 150. Range is checked edge to edge (attack range - 2.5 + both bounding
    spheres: 19.53 + 16.68), so either unit hits the other at 183.7 centre to centre; the ring
    under the Gattling marks that distance.

    The TOW comes from map.ini: the Humvee's upgraded weapon set is restated as its default one
    (NAMED_RECEIVE_UPGRADE has no script template in this engine and loads as a no-op).
    """
    hx, hy = arena[0] - 260, arena[1]
    gx, gy = arena[0] + 260, arena[1]
    hum, gat = "WRHumvee", "WRGattling"
    steps_e = [90, 80, 70, 60, 50, 40, 30, 20, 10]       # 30 HP each on a 300 HP Gattling
    steps_h = [90, 80, 70, 60, 50, 40, 30]               # 24 HP each on a 240 HP Humvee
    no_reset = C("FLAG", "wr_reset", 0)

    def spawn_gattling():
        return [A("UNIT_SPAWN_NAMED_LOCATION_ORIENTATION", gat, "ChinaTankGattling", FOE_TEAM, (gx, gy, z), math.pi),
                A("NAMED_ATTACK_NAMED", gat, hum)] + \
               [A("ENABLE_SCRIPT", f"WR E{s} clean") for s in steps_e] + \
               [A("ENABLE_SCRIPT", f"WR E{s} hit") for s in steps_e]

    setup = Group("WR0 Setup", [
        Script("WR setup", [C("CONDITION_TRUE")], [
            A("PLAYER_RELATES_PLAYER", FOE, ME, ENEMIES),
            A("PLAYER_RELATES_PLAYER", ME, FOE, ENEMIES),
            A("DISPLAY_COUNTER", "wr_attempts", "MAP:WR_Attempts"),
            A("DISPLAY_COUNTER", "wr_runsec", "MAP:WR_Survived"),
            A("DISPLAY_COUNTER", "wr_clean", "MAP:WR_Clean"),
            A("DISPLAY_COUNTER", "wr_enemydmg", "MAP:WR_Dealt"),
            A("DISPLAY_COUNTER", "wr_kills", "MAP:WR_Kills"),
            A("SET_FLAG", "wr_reset", 1),
        ], once=True, comment="Civilians become the enemy; first spawn happens next frame."),
    ])
    respawn = Group("WR1 Respawn", [
        Script("WR respawn", [C("FLAG", "wr_reset", 1)], [
            A("UNIT_SPAWN_NAMED_LOCATION_ORIENTATION", hum, "AmericaVehicleHumvee", ME_TEAM, (hx, hy, z), 0.0),
            *spawn_gattling(),
            *[A("ENABLE_SCRIPT", f"WR H{s}") for s in steps_h],
            A("SET_COUNTER", "wr_runsec", 0),
            A("SET_MILLISECOND_TIMER", "wr_tick", 1.0),
            A("SET_FLAG", "wr_hit", 0),
            A("MOVE_CAMERA_TO", "WR_Arena", 0.0, 0.0, 0.0, 0.0),
            A("SET_FLAG", "wr_reset", 0),
        ], comment="Frame N+2: the names were released at the end of N+1."),
        Script("WR respawn gattling", [C("FLAG", "wr_enemy", 1)], [
            *spawn_gattling(),
            A("SET_FLAG", "wr_enemy", 0),
        ]),
    ])
    detect = Group("WR2 Detect", [
        Script("WR fail", [[C("UNIT_HEALTH", hum, LT, 20), no_reset], [C("NAMED_DESTROYED", hum), no_reset]], [
            A("INCREMENT_COUNTER", 1, "wr_attempts"),
            A("NAMED_DELETE", hum),
            A("NAMED_DELETE", gat),
            A("SET_FLAG", "wr_reset", 1),
        ], comment="Frame N+1: Humvee under 20% (rounded, of starting health) or dead."),
        Script("WR kill", [C("NAMED_DESTROYED", gat), no_reset, C("FLAG", "wr_enemy", 0)], [
            A("INCREMENT_COUNTER", 1, "wr_kills"),
            A("NAMED_DELETE", gat),
            A("SET_FLAG", "wr_enemy", 1),
        ], comment="Gattling dead: a new one next frame, the Humvee keeps going."),
    ])
    score = [Script("WR tick", [C("TIMER_EXPIRED", "wr_tick"), no_reset], [
        A("INCREMENT_COUNTER", 1, "wr_runsec"),
        A("SET_MILLISECOND_TIMER", "wr_tick", 1.0),
    ])]
    for s in steps_h:                                   # damage taken first, so a trade in the same frame counts it
        score.append(Script(f"WR H{s}", [C("UNIT_HEALTH", hum, LT, s), no_reset], [A("SET_FLAG", "wr_hit", 1)], once=True))
    for s in steps_e:
        both = [C("UNIT_HEALTH", gat, LT, s), no_reset, C("FLAG", "wr_enemy", 0)]
        score.append(Script(f"WR E{s} clean", both + [C("FLAG", "wr_hit", 0)], [
            A("INCREMENT_COUNTER", 1, "wr_enemydmg"),
            A("INCREMENT_COUNTER", 1, "wr_clean"),
            A("DISABLE_SCRIPT", f"WR E{s} hit"),
        ], once=True, comment="30 HP off the Gattling with no Humvee step lost since the last one."))
        score.append(Script(f"WR E{s} hit", both + [C("FLAG", "wr_hit", 1)], [
            A("INCREMENT_COUNTER", 1, "wr_enemydmg"),
            A("SET_FLAG", "wr_hit", 0),
            A("DISABLE_SCRIPT", f"WR E{s} clean"),
        ], once=True))
    upgraded = next(s for s in gi.sets("AmericaVehicleHumvee", "WeaponSet") if s[0] == "Conditions = PLAYER_UPGRADE")
    ini = "\n".join([
        "; War Room drill 1: Humvee vs Gattling Tank.",
        "; The Gattling's shadow becomes a ring at 183.7 (its 150 range checked edge to edge,",
        "; Weapon::isWithinAttackRange + PartitionManager bounding spheres). EXTargeterAlpha's ring",
        "; sits at 0.9375 of the texture's half width, so the decal is 2 * 183.7 / 0.9375 = 392 wide.",
        "; The ring is a ground decal: it shows when ground decals/shadows are on in Options.",
        mapini.object_override("ChinaTankGattling", ["Shadow = SHADOW_ALPHA_DECAL", "ShadowSizeX = 392.0",
                                                     "ShadowSizeY = 392.0", "ShadowTexture = EXTargeterAlpha"]),
        "; TOW from the start: the upgraded weapon set is also the default one (sets are restated, not merged).",
        mapini.object_override("AmericaVehicleHumvee", ["WeaponSet", "Conditions = NONE", *upgraded[1:], "End",
                                                        "WeaponSet", *upgraded, "End"]),
    ]) + "\n"
    return Drill(
        folder="WR Drill 1 Humvee Kiting", title="Humvee vs Gattling kiting",
        groups=[setup, respawn, detect, Group("WR3 Score", score)], map_ini=ini,
        strings={"MAP:WR_Attempts": "Resets", "MAP:WR_Survived": "Seconds alive", "MAP:WR_Clean": "Clean trades",
                 "MAP:WR_Dealt": "Damage dealt (x30)", "MAP:WR_Kills": "Gattlings killed"},
        waypoints={"WR_Arena": arena})


# ---------------------------------------------------------------------- drill 2: laser lock split
def laser_split(arena: tuple, z: float, gi: mapini.GameIni, exact: bool = False) -> Drill:
    """Six Missile Defenders against three Technicals coming in fast; only Laser Lock does damage.

    Laser Lock (SpecialAbilityUpdate) prepares, then the SECONDARY weapon
    (MissileDefenderLaserGuidedMissileWeapon: 40 armor-piercing, 500 ms, range 300) fires at the
    target until it dies. Measured in GeneralsOnline from the first Defender's lock to the kill,
    Defenders already in range: normal 180 HP Technical, two Defenders 107 frames (1.78 s), one
    167 (2.78 s) - their ordinary rockets add damage during a lock; with those rockets made
    harmless (this drill's armor) and 160 HP, two Defenders 137 frames (2.28 s). The window is the
    pair's kill plus 0.9 s for your two other locks, so any split but 2-2-2 runs out of time.
    180 HP with harmless rockets is one volley more than 160 HP (estimate 2.78 s, unmeasured).
    OPEN: harmless rockets make kills slower than in a real game; whether the drill should keep
    real rockets, and judging each Technical on its own, are design decisions still to make.

    Only Laser Lock hurts them: the Technicals wear a new armor that takes no INFANTRY_MISSILE
    damage (a map.ini Weapon override does nothing in this engine). The drill spawns Chassis One
    directly; the random GLAVehicleTechnical would pick reskins the overrides don't cover.
    """
    hp = 160.0 if exact else 180.0
    window = 3.2 if exact else 3.7            # pair's kill (2.28 measured / 2.78 estimated) + 0.9 s for the other locks
    mds = [f"WRMD{i}" for i in range(1, 7)]
    techs = ["WRT1", "WRT2", "WRT3"]
    mx = arena[0] - 230
    md_pos = [(mx + (i // 3) * -28, arena[1] + (i % 3 - 1) * 34) for i in range(6)]
    tech_pos = [(arena[0] + 330, arena[1] + dy) for dy in (-150, 0, 150)]
    no_reset = C("FLAG", "wr_reset", 0)
    power = "SpecialAbilityMissileDefenderLaserGuidedMissiles"

    setup = Group("WR0 Setup", [
        Script("WR setup", [C("CONDITION_TRUE")], [
            A("PLAYER_RELATES_PLAYER", FOE, ME, ENEMIES),
            A("PLAYER_RELATES_PLAYER", ME, FOE, ENEMIES),
            A("DISPLAY_COUNTER", "wr_waves", "MAP:WR_Waves"),
            A("DISPLAY_COUNTER", "wr_wins", "MAP:WR_Wins"),
            A("DISPLAY_COUNTER", "wr_locks", "MAP:WR_Locks"),
            A("SET_FLAG", "wr_reset", 1),
        ], once=True),
    ])
    respawn = Group("WR1 Respawn", [
        Script("WR respawn", [C("FLAG", "wr_reset", 1)], [
            *[A("UNIT_SPAWN_NAMED_LOCATION_ORIENTATION", n, "AmericaInfantryMissileDefender", ME_TEAM, (x, y, z), 0.0)
              for n, (x, y) in zip(mds, md_pos)],
            *[A("UNIT_SPAWN_NAMED_LOCATION_ORIENTATION", n, TECHNICAL, FOE_TEAM, (x, y, z), math.pi)
              for n, (x, y) in zip(techs, tech_pos)],
            *[A("NAMED_HUNT", n) for n in techs],
            A("INCREMENT_COUNTER", 1, "wr_waves"),
            A("SET_COUNTER", "wr_locks", 0),
            A("SET_FLAG", "wr_window", 0),
            A("STOP_TIMER", "wr_volley"),
            A("HIDE_COUNTER", "wr_volley"),
            A("SET_MILLISECOND_TIMER", "wr_wave", 20.0),
            A("MOVE_CAMERA_TO", "WR_Arena", 0.0, 0.0, 0.0, 0.0),
            A("SET_FLAG", "wr_reset", 0),
        ]),
    ])
    lock = Group("WR2 Locks", [
        Script("WR first lock", [C("PLAYER_TRIGGERED_SPECIAL_POWER", ME, power), C("FLAG", "wr_window", 0), no_reset], [
            A("INCREMENT_COUNTER", 1, "wr_locks"),
            A("SET_MILLISECOND_TIMER", "wr_volley", window),
            A("DISPLAY_COUNTDOWN_TIMER", "wr_volley", "MAP:WR_Volley"),
            A("SET_FLAG", "wr_window", 1),
        ], comment=f"The window starts when the first Defender starts its lock: {window} s."),
        Script("WR more locks", [C("PLAYER_TRIGGERED_SPECIAL_POWER", ME, power), C("FLAG", "wr_window", 1)], [
            A("INCREMENT_COUNTER", 1, "wr_locks"),
        ]),
    ])
    all_dead = [C("NAMED_DESTROYED", t) for t in techs]
    reset = [*[A("NAMED_DELETE", n) for n in mds + techs], A("SET_FLAG", "wr_reset", 1)]
    judge = Group("WR3 Judge", [
        Script("WR win", all_dead + [C("FLAG", "wr_window", 1), no_reset],
               [A("INCREMENT_COUNTER", 1, "wr_wins"), *reset],
               comment="All three dead inside the window: 2 Defenders on each Technical."),
        Script("WR too slow", [[C("TIMER_EXPIRED", "wr_volley"), C("FLAG", "wr_window", 1), C("NAMED_NOT_DESTROYED", t), no_reset]
                               for t in techs], reset,
               comment="Window over with a Technical alive: the split was wrong or the locks were late."),
        Script("WR no lock", [C("TIMER_EXPIRED", "wr_wave"), C("FLAG", "wr_window", 0), no_reset], reset,
               comment="Twenty seconds without a lock."),
    ])
    (armor_set,) = gi.sets(TECHNICAL, "ArmorSet")
    fx = next((l.partition("=")[2].strip() for l in armor_set if l.startswith("DamageFX")), None)
    body = mapini.armor_set("NONE", "WRLaserSplitArmor", fx)
    if exact:
        body += mapini.replace_module(gi, TECHNICAL, "ModuleTag_04", {"MaxHealth": hp, "InitialHealth": hp})
    lines = [
        "; War Room drill 2: Laser Lock split fire. Only the laser-guided missiles do damage:",
        "; the Technicals wear TruckArmor minus INFANTRY_MISSILE (the Defenders' ordinary rocket).",
        mapini.new_armor("WRLaserSplitArmor", {**gi.armor("TruckArmor"), "INFANTRY_MISSILE": "0%"}),
        *(["; 160 HP: two Defenders kill with exactly four 40-damage hits (zero overkill)."] if exact else []),
        mapini.object_override(TECHNICAL, body),
    ]
    return Drill(
        folder="WR Drill 2 Laser Split" + (" Exact" if exact else ""),
        title="Laser Lock split fire" + (" (160 HP, zero overkill)" if exact else ""),
        groups=[setup, respawn, lock, judge], map_ini="\n".join(lines) + "\n",
        strings={"MAP:WR_Waves": "Waves", "MAP:WR_Wins": "Clean splits", "MAP:WR_Locks": "Locks this wave",
                 "MAP:WR_Volley": "Volley window"},
        waypoints={"WR_Arena": arena})


# ---------------------------------------------------------------------- export, CLI
def describe(drill: Drill) -> str:
    """The drill's scripts as WorldBuilder lists them, for reading and reviewing."""
    def op(o: Op) -> str:
        return o.name + ("(" + ", ".join(repr(a) for a in o.args) + ")" if o.args else "")
    out = [f"{drill.title}  [{drill.folder}]", "Side PlyrCivilian; evaluation order = file order", ""]
    for g in drill.groups:
        out.append(f"Group {g.name}")
        for s in g.scripts:
            flags = ", ".join(f for f, on in (("one-shot", s.once), ("inactive", not s.active)) if on)
            out.append(f"  Script \"{s.name}\"" + (f"  ({flags})" if flags else ""))
            if s.comment:
                out.append(f"    // {s.comment}")
            for i, conds in enumerate(s.ors()):
                out.append(("    IF   " if i == 0 else "    OR   ") + "  AND  ".join(op(c) for c in conds))
            for a in s.do:
                out.append("    DO   " + op(a))
        out.append("")
    out += ["map.ini:", drill.map_ini]
    return "\n".join(out)


def build_all(out_root: str | None = None) -> list[dict]:
    maps_dir = os.path.join(paths.zh_user_dir(), "Maps")
    base_dir = os.path.join(maps_dir, BASE_MAP)
    out_root = out_root or maps_dir
    with open(os.path.join(base_dir, BASE_MAP + ".map"), "rb") as f:
        m = mapfile.parse_map(f.read())
    play = mapfile.landmarks(m)["play"]
    arena = (round(play["x1"] / 2), round(play["y1"] / 2))
    ck = Chunky(open(os.path.join(base_dir, BASE_MAP + ".map"), "rb").read())
    z, _, _ = _flatten(ck, arena, 450.0, 120.0)
    res = []
    docs = os.path.join(paths.APP_DIR, "docs", "drills")
    os.makedirs(docs, exist_ok=True)
    gi = mapini.GameIni(get_gamedata(settings.load()))
    for drill in (humvee_kiting(arena, z, gi), laser_split(arena, z, gi), laser_split(arena, z, gi, exact=True)):
        r = build(drill, base_dir, out_root, arena, gi)
        with open(os.path.join(docs, drill.folder + ".txt"), "w", encoding="utf-8") as f:
            f.write(describe(drill))
        r.update(title=drill.title, arena=arena, z=round(z, 2))
        res.append(r)
    return res


if __name__ == "__main__":
    import sys
    for r in build_all(sys.argv[1] if len(sys.argv) > 1 else None):
        print(r)
