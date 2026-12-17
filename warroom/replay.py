"""Zero Hour replay (.rep) reader.

The format is self-describing: every command lists its argument types, so a reader never needs to
know a command in advance to skip over it. Network command numbers start at 1000 and never change
between game versions (the engine forbids reordering them), which is why this reader keeps working
when GeneralsOnline updates break replay *playback*.

Fair-play rule: the command stream is only read for replays that are finished (the header carries
an end time). A replay that is still being written belongs to a running match and contains the
opponent's orders, so War Room only ever reads its header.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import os
import struct
from dataclasses import dataclass, field

LOGIC_FPS = 30

ARG_SIZES = {0: 4, 1: 4, 2: 1, 3: 4, 4: 4, 5: 4, 6: 12, 7: 8, 8: 16, 9: 4, 10: 2}
ARG_INT, ARG_REAL, ARG_BOOL, ARG_OBJ, ARG_DRAW, ARG_TEAM, ARG_LOC, ARG_PIXEL, ARG_REGION, ARG_TIME, ARG_WCHAR = range(11)

MSG = {
    1001: "CREATE_SELECTED_GROUP", 1002: "CREATE_SELECTED_GROUP_NO_SOUND", 1003: "DESTROY_SELECTED_GROUP",
    1004: "REMOVE_FROM_SELECTED_GROUP", 1005: "SELECTED_GROUP_COMMAND",
    **{1006 + i: f"CREATE_TEAM{i}" for i in range(10)},
    **{1016 + i: f"SELECT_TEAM{i}" for i in range(10)},
    **{1026 + i: f"ADD_TEAM{i}" for i in range(10)},
    1036: "DO_ATTACKSQUAD", 1037: "DO_WEAPON", 1038: "DO_WEAPON_AT_LOCATION", 1039: "DO_WEAPON_AT_OBJECT",
    1040: "DO_SPECIAL_POWER", 1041: "DO_SPECIAL_POWER_AT_LOCATION", 1042: "DO_SPECIAL_POWER_AT_OBJECT",
    1043: "SET_RALLY_POINT", 1044: "PURCHASE_SCIENCE", 1045: "QUEUE_UPGRADE", 1046: "CANCEL_UPGRADE",
    1047: "QUEUE_UNIT_CREATE", 1048: "CANCEL_UNIT_CREATE", 1049: "DOZER_CONSTRUCT", 1050: "DOZER_CONSTRUCT_LINE",
    1051: "DOZER_CANCEL_CONSTRUCT", 1052: "SELL", 1053: "EXIT", 1054: "EVACUATE", 1055: "EXECUTE_RAILED_TRANSPORT",
    1056: "COMBATDROP_AT_LOCATION", 1057: "COMBATDROP_AT_OBJECT", 1058: "AREA_SELECTION", 1059: "DO_ATTACK_OBJECT",
    1060: "DO_FORCE_ATTACK_OBJECT", 1061: "DO_FORCE_ATTACK_GROUND", 1062: "GET_REPAIRED", 1063: "GET_HEALED",
    1064: "DO_REPAIR", 1065: "RESUME_CONSTRUCTION", 1066: "ENTER", 1067: "DOCK", 1068: "DO_MOVETO",
    1069: "DO_ATTACKMOVETO", 1070: "DO_FORCEMOVETO", 1071: "ADD_WAYPOINT", 1072: "DO_GUARD_POSITION",
    1073: "DO_GUARD_OBJECT", 1074: "DO_STOP", 1075: "DO_SCATTER", 1076: "INTERNET_HACK", 1077: "DO_CHEER",
    1078: "TOGGLE_OVERCHARGE", 1079: "SWITCH_WEAPONS", 1080: "CONVERT_TO_CARBOMB", 1081: "CAPTUREBUILDING",
    1082: "DISABLEVEHICLE_HACK", 1083: "STEALCASH_HACK", 1084: "DISABLEBUILDING_HACK", 1085: "SNIPE_VEHICLE",
    1086: "DO_SPECIAL_POWER_OVERRIDE_DESTINATION", 1087: "DO_SALVAGE", 1088: "CLEAR_INGAME_POPUP_MESSAGE",
    1089: "PLACE_BEACON", 1090: "REMOVE_BEACON", 1091: "SET_BEACON_TEXT", 1092: "SET_REPLAY_CAMERA",
    1093: "SELF_DESTRUCT", 1094: "CREATE_FORMATION", 1095: "LOGIC_CRC", 1096: "SET_MINE_CLEARING_DETAIL",
    1097: "ENABLE_RETALIATION_MODE",
}

# Commands that are bookkeeping rather than player actions.
NON_ACTIONS = {1092, 1095, 1088}
SELECTION = {1001, 1002, 1003, 1004}
CREATE_TEAM = set(range(1006, 1016))
SELECT_TEAM = set(range(1016, 1026))
ADD_TEAM = set(range(1026, 1036))
PRODUCE = {1047}
CONSTRUCT = {1049, 1050}
POWERS = {1040, 1041, 1042}
ORDERS_WITH_LOCATION = {1068, 1069, 1070, 1071, 1072, 1061, 1041, 1038, 1049, 1050, 1043, 1056}


@dataclass
class Slot:
    index: int
    kind: str            # human, ai, open, closed
    name: str = ""
    color: int = -1
    template: int = -1   # -1 random, -2 observer
    start_pos: int = -1
    team: int = -1
    ai_level: str = ""
    accepted: bool = True    # pressed ready in the lobby (nobody does in GeneralsOnline's ranked queue)
    key_name: str = ""       # the name as read before UTF-8 names were decoded; match keys keep using it

    @property
    def occupied(self) -> bool:
        return self.kind in ("human", "ai")

    @property
    def observer(self) -> bool:
        return self.template == -2


@dataclass
class Command:
    frame: int
    type: int
    player: int
    args: list

    @property
    def name(self) -> str:
        return MSG.get(self.type, str(self.type))

    def ints(self) -> list:
        return [v for t, v in self.args if t == ARG_INT]

    def first(self, arg_type: int):
        for t, v in self.args:
            if t == arg_type:
                return v
        return None


@dataclass
class Replay:
    path: str
    size: int = 0
    start_time: int = 0
    end_time: int = 0
    frames: int = 0
    desync: bool = False
    quit_early: bool = False
    discons: list = field(default_factory=list)
    replay_name: str = ""
    local_time: tuple = ()
    version: str = ""
    build_date: str = ""
    version_number: int = 0
    exe_crc: int = 0
    ini_crc: int = 0
    options: str = ""
    map_path: str = ""
    map_crc: str = ""
    seed: int = 0
    start_cash: int = 10000
    superweapon_restriction: int = 0
    old_factions: bool = False
    slots: list = field(default_factory=list)
    local_index: int = -1
    difficulty: int = 0
    game_mode: int = 0
    rank_points: int = 0
    max_fps: int = 0
    header_size: int = 0
    commands: list = field(default_factory=list)
    truncated: bool = False
    error: str = ""

    # ---------------------------------------------------------------- properties
    @property
    def finished(self) -> bool:
        return self.end_time != 0

    @property
    def logic_fps(self) -> int:
        """Logic frames per second. Retail runs 30; GeneralsOnline's 60 Hz build runs 60.

        The header has no field for it, so it is measured: frames divided by wall-clock seconds.
        Retail can never exceed 30 (lag only slows it down), so anything clearly above means 60.
        """
        span = self.end_time - self.start_time
        if not (self.frames and span > 20):
            return LOGIC_FPS
        ratio = self.frames / span
        modern = self.build_year >= 2020
        if ratio <= 34:
            return 30
        # Faster than 34 frames/s: either the 60 Hz build, or a single-player game with an uncapped
        # frame rate (retail ties skirmish speed to the frame rate). Only community builds run 60 Hz.
        return 60 if modern else 30

    @property
    def build_year(self) -> int:
        for tok in reversed(self.build_date.split()):
            if tok.isdigit() and len(tok) == 4:
                return int(tok)
        return 0

    @property
    def speed(self) -> float:
        """How much faster than real time the game ran (above 1 only for uncapped single-player games)."""
        span = self.end_time - self.start_time
        if not (self.frames and span > 20):
            return 1.0
        ratio = self.frames / span / self.logic_fps
        return round(ratio, 2) if ratio > 1.25 else 1.0

    @property
    def duration_s(self) -> float:
        fps = self.logic_fps
        if self.frames:
            return self.frames / fps
        if self.commands:
            return self.commands[-1].frame / fps
        return 0.0

    @property
    def map_name(self) -> str:
        base = self.map_path.replace("\\", "/").rstrip("/").split("/")[-1]
        return base or "Unknown map"

    @property
    def played_at(self) -> _dt.datetime | None:
        if self.local_time and len(self.local_time) == 8:
            y, mo, _, d, h, mi, s, _ = self.local_time
            try:
                return _dt.datetime(y, mo, d, h, mi, s)
            except ValueError:
                pass
        if self.start_time:
            return _dt.datetime.fromtimestamp(self.start_time)
        return None

    @property
    def version_key(self) -> str:
        return f"{self.exe_crc:08x}-{self.ini_crc:08x}"

    @property
    def match_key(self) -> str:
        """The same for every player's recording of one match: they share the seed, map and lobby.

        Network addresses are left out on purpose; everything else in the lobby line is what the
        host sent to all players, so your saved replay and your opponent's upload get one key.
        """
        lobby = ";".join(f"{s.kind[:1]}{s.key_name or s.name},{s.color},{s.template},{s.start_pos},{s.team}"
                         for s in self.slots if s.occupied)
        raw = f"{self.seed}|{self.map_path.lower()}|{self.start_cash}|{lobby}"
        return hashlib.sha1(raw.encode("utf-8", "replace")).hexdigest()[:16]

    def occupied_slots(self) -> list:
        return [s for s in self.slots if s.occupied]

    def player_slots(self) -> list:
        return [s for s in self.slots if s.occupied and not s.observer]

    @property
    def local_slot_index(self) -> int:
        """The slot of the player who recorded this replay.

        Retail writes the slot number. GeneralsOnline writes the position among the taken slots,
        which only differs when the lobby has an empty slot in between (seen: slots 0 and 2 taken,
        "1" written for the player in slot 2). A slot number that points at an empty slot can't
        be the recorder, so it is read as a position instead.
        """
        for s in self.slots:
            if s.index == self.local_index and s.occupied:
                return s.index
        occ = self.occupied_slots()
        if 0 <= self.local_index < len(occ):
            return occ[self.local_index].index
        return -1

    @property
    def local_slot(self) -> Slot | None:
        i = self.local_slot_index
        return next((s for s in self.slots if s.index == i), None) if i >= 0 else None


def _read_wstr(d: bytes, p: int) -> tuple[str, int]:
    e = p
    n = len(d)
    while e + 1 < n and (d[e] or d[e + 1]):
        e += 2
    return d[p:e].decode("utf-16-le", errors="replace"), e + 2


def _read_cstr(d: bytes, p: int) -> tuple[str, int]:
    e = d.index(b"\0", p)
    return d[p:e].decode("latin-1", errors="replace"), e + 1


def _player_name(latin: str) -> str:
    """GeneralsOnline writes names in UTF-8; the options line is read byte for byte (latin-1), so a name
    like "Ярослав" or "{WAR}^RobOt™" comes out garbled until it's decoded again. Padding spaces go too."""
    try:
        name = latin.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        name = latin
    return name.strip() or latin


def parse_options(rep: Replay, text: str):
    rep.options = text
    for part in text.split(";"):
        if "=" not in part:
            continue
        k, _, v = part.partition("=")
        if k == "M":
            rep.map_path = v[2:] if len(v) > 2 else v
        elif k == "MC":
            rep.map_crc = v
        elif k == "SD":
            try:
                rep.seed = int(v) & 0xFFFFFFFF
            except ValueError:
                pass
        elif k == "SC":
            try:
                rep.start_cash = int(v)
            except ValueError:
                pass
        elif k == "SR":
            try:
                rep.superweapon_restriction = int(v)
            except ValueError:
                pass
        elif k == "O":
            rep.old_factions = v.upper().startswith("Y")
        elif k == "S":
            rep.slots = parse_slots(v)
            for s in rep.slots:
                s.key_name, s.name = s.name, _player_name(s.name)


def parse_slots(text: str) -> list:
    slots = []
    for i, raw in enumerate(text.split(":")[:8]):
        if not raw:
            slots.append(Slot(i, "open"))
            continue
        c = raw[0]
        if c == "H":
            parts = raw[1:].split(",")
            name = parts[0] if parts else ""
            vals = parts[1:]

            def gi(k, default=-1):
                try:
                    return int(vals[k])
                except (IndexError, ValueError):
                    return default
            slots.append(Slot(i, "human", name=name, color=gi(3), template=gi(4), start_pos=gi(5), team=gi(6),
                              accepted=not (len(vals) > 2 and vals[2][:1] == "F")))
        elif c == "C":
            parts = raw[1:].split(",")
            level = {"E": "Easy", "M": "Medium", "H": "Hard"}.get(parts[0][:1], "AI") if parts else "AI"

            def gi(k, default=-1):
                try:
                    return int(parts[k])
                except (IndexError, ValueError):
                    return default
            slots.append(Slot(i, "ai", name=f"{level} AI", color=gi(1), template=gi(2), start_pos=gi(3), team=gi(4), ai_level=level))
        elif c == "O":
            slots.append(Slot(i, "open"))
        else:
            slots.append(Slot(i, "closed"))
    return slots


def read_header(path: str, data: bytes | None = None) -> Replay:
    """Read only the header: cheap and safe to call on a replay that is still being recorded."""
    rep = Replay(path=path)
    if data is None:
        with open(path, "rb") as f:
            data = f.read(4096)
        try:
            rep.size = os.path.getsize(path)
        except OSError:
            pass
    else:
        rep.size = len(data)
    d = data
    if d[:6] != b"GENREP":
        raise ValueError("not a Zero Hour replay")
    rep.start_time, rep.end_time, rep.frames = struct.unpack("<iiI", d[6:18])
    rep.desync = bool(d[18])
    rep.quit_early = bool(d[19])
    rep.discons = [bool(b) for b in d[20:28]]
    p = 28
    rep.replay_name, p = _read_wstr(d, p)
    rep.local_time = struct.unpack("<8H", d[p:p + 16])
    p += 16
    rep.version, p = _read_wstr(d, p)
    rep.build_date, p = _read_wstr(d, p)
    rep.version_number, rep.exe_crc, rep.ini_crc = struct.unpack("<III", d[p:p + 12])
    p += 12
    opts, p = _read_cstr(d, p)
    parse_options(rep, opts)
    li, p = _read_cstr(d, p)
    try:
        rep.local_index = int(li)
    except ValueError:
        rep.local_index = -1
    rep.difficulty, rep.game_mode, rep.rank_points, rep.max_fps = struct.unpack("<iiii", d[p:p + 16])
    p += 16
    rep.header_size = p
    return rep


def read_replay(path: str, allow_unfinished: bool = False) -> Replay:
    with open(path, "rb") as f:
        data = f.read()
    rep = read_header(path, data)
    if not rep.finished and not allow_unfinished:
        rep.error = "in progress"
        return rep
    rep.commands, rep.truncated = parse_commands(data, rep.header_size)
    return rep


def parse_commands(d: bytes, p: int) -> tuple[list, bool]:
    cmds = []
    n = len(d)
    unpack_from = struct.unpack_from
    while p + 13 <= n:
        frame, mtype, player = unpack_from("<IiI", d, p)
        num_types = d[p + 12]
        p += 13
        if p + num_types * 2 > n:
            return cmds, True
        layout = []
        for _ in range(num_types):
            layout.append((d[p], d[p + 1]))
            p += 2
        args = []
        try:
            for atype, count in layout:
                size = ARG_SIZES.get(atype)
                if size is None:
                    return cmds, True
                for _ in range(count):
                    if p + size > n:
                        return cmds, True
                    if atype in (ARG_INT, ARG_OBJ, ARG_DRAW, ARG_TEAM, ARG_TIME):
                        v = unpack_from("<i", d, p)[0]
                    elif atype == ARG_REAL:
                        v = unpack_from("<f", d, p)[0]
                    elif atype == ARG_BOOL:
                        v = bool(d[p])
                    elif atype == ARG_LOC:
                        v = unpack_from("<fff", d, p)
                    elif atype == ARG_PIXEL:
                        v = unpack_from("<ii", d, p)
                    elif atype == ARG_REGION:
                        v = unpack_from("<iiii", d, p)
                    else:
                        v = unpack_from("<H", d, p)[0]
                    args.append((atype, v))
                    p += size
        except struct.error:
            return cmds, True
        cmds.append(Command(frame, mtype, player, args))
    return cmds, p != n


def frame_to_clock(frame: int) -> str:
    s = int(frame / LOGIC_FPS)
    return f"{s // 60}:{s % 60:02d}"
