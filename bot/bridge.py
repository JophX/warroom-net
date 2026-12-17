"""The Python side of the bridge (milestone M1): read the trainer's observations, answer with orders.

The trainer plays the bot's seat through a shared-memory slot (layout: bot/obs_spec.py). In lockstep mode
(-wrgym) it waits at every decision for our answer; in live mode (-wrbot) it never waits.

    env = Env("demo1")              # after the trainer started with -wrgym demo1
    obs = env.observe()             # blocks until the next decision (None when the game is over)
    env.act([Order(...)])           # up to 2 orders; the game goes on

`python -m bot.bridge --demo` runs a random-legal policy against Easy for a minute of game time and reports
orders sent, refused and the frame rate through the bridge.
"""
from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as W
import json
import mmap
import os
import random
import select
import signal
import socket
import struct
import subprocess
import sys
import time
from dataclasses import dataclass, field

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import obs_spec as S  # noqa: E402

OFF = S.offsets()
if os.name == "nt":
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenEventW.restype = W.HANDLE
    k32.OpenEventW.argtypes = [W.DWORD, W.BOOL, W.LPCWSTR]
else:
    k32 = None          # (Linux, hosta: the trainer runs under Wine and the bot talks to it over TCP, TcpEnv)
EVENT_ALL = 0x1F0003
ORDER = {n: i for i, n in enumerate(S.ORDERS)}
HEADER_FMT = "<" + "".join("I" if t.startswith("uint") else "i" if t.startswith("int") else "f" for _, t in S.HEADER)
HEADER_NAMES = [n for n, _ in S.HEADER]
ORDER_FMT = "<ii" + "i" * S.MAX_UNITS + "iiffiifii"      # type, n_units, units, target_kind, target_row, x, y, tmpl,
                                                        # power, angle, queued, delay_frames (bot/obs_spec.py ORDER_FIELDS)
assert struct.calcsize(ORDER_FMT) == OFF["order_bytes"]


@dataclass
class Order:
    type: str = "noop"
    units: list[int] = field(default_factory=list)     # entity rows
    target_kind: str = "none"
    target_row: int = -1
    x: float = 0.0                                      # 0..1 across the map
    y: float = 0.0
    tmpl: int = -1                                      # template vocabulary index
    power: int = -1                                     # powers.json / sciences.json index, or a weapon slot
    angle: float = 0.0
    delay_frames: int = 30                              # when the model wants to decide again (first order's counts)

    def pack(self) -> bytes:
        units = (self.units + [-1] * S.MAX_UNITS)[:S.MAX_UNITS]
        # (4 Nov) the real UI cannot point outside the map: 0..1 is the map's own extent (the engine's TerrainLogic extent, which
        # mapPoint scales by), so every point order, whatever built it, is held inside it here
        x, y = min(max(float(self.x), 0.0), 1.0), min(max(float(self.y), 0.0), 1.0)
        return struct.pack(ORDER_FMT, ORDER[self.type], min(len(self.units), S.MAX_UNITS), *units,
                           S.TARGET[self.target_kind], self.target_row, x, y, self.tmpl, self.power, self.angle, 0,
                           self.delay_frames)


@dataclass
class Observation:
    header: dict
    entities: np.ndarray        # (n, 32) float32
    ids: np.ndarray             # (n,) uint32
    planes: np.ndarray          # (6, 64, 64) uint8
    scalars: np.ndarray         # (160,) float32
    order_mask: np.ndarray      # (len(ORDERS),) bool
    unit_mask: np.ndarray       # (n,) bool
    buildable: np.ndarray       # (k,) int32
    buildable_by: np.ndarray    # (k,) int32: the row that can make each one
    powers: np.ndarray          # (MAX_POWERS,) float32: readiness of the most ready source, -1 none
    sciences: np.ndarray        # (MAX_SCIENCES,) bool: can buy it now
    # v3 (29 Oct): the rest of what the player's screen shows
    own_sciences: np.ndarray = None     # (MAX_SCIENCES,) uint8: has it
    enemy_sciences: np.ndarray = None   # (MAX_SCIENCES,) uint8: an enemy has it
    upgrades: np.ndarray = None         # (MAX_UPGRADES,) uint8: 1 being researched, 2 done
    enemy_powers: np.ndarray = None     # (MAX_POWERS,) float32: an enemy's public timer readiness, -1 none
    queue: np.ndarray = None            # (MAX_QUEUE, QUEUE_FIELDS) float32: kind, index, producer row, progress
    events: np.ndarray = None           # v4 (MAX_EVENTS, EVENT_FIELDS) float32: kind, x, y, age, own
    # 31 Oct: the engine's own answer, WarRoomLegal.cpp. None when the trainer was not
    # started with WARROOM_LEGAL=1 (older exes never send it). Bit t of a uint64 is order type t (S.ORDERS index).
    legal_obj: np.ndarray = None        # (n,) uint64: order types this object, selected alone, could take now
    legal_tgt: np.ndarray = None        # (n,) uint64: order types some own unit could give with this row as the target
    # exe e1x with WARROOM_BUTTON_STATE=1: the engine's button-state line for this decision, byte-identical to a line of the extraction
    # sidecar PATH.<slot>.buttons.jsonl (docs/BUTTON_STATE_FIELD.md); read it with bot.buttons.parse_line. None when the exe does not send it.
    buttons_line: str = None
    # (31 Oct, joint2) the pair block (obs_spec "pair"): what each actor may do to each target. None without the legal block.
    pair_rows: np.ndarray = None        # (PAIR_ACTORS,) uint16: the row of actor ordinal a (0xFFFF none)
    pair_ktype: np.ndarray = None       # (PAIR_KINDS,) uint8: order type of each kind
    pair_kpow: np.ndarray = None        # (PAIR_KINDS,) int16: power index of a power kind, else -1
    pair_bits: np.ndarray = None        # (PAIR_KINDS, PAIR_ACTORS, 8) uint64: bit t = actor a may give kind k's order on row t
    pwr_ok: np.ndarray = None           # (2, PAIR_ACTORS, 3) uint64: bit p = actor a may fire power p (0 plain, 1 at a location: button only)

    def can(self, row: int, order_type: int) -> bool:
        """The engine's answer for one own row and order type; True when the engine gave none."""
        return True if self.legal_obj is None else bool((int(self.legal_obj[row]) >> order_type) & 1)

    def legal_rows(self, order_type: int) -> np.ndarray | None:
        """(n,) bool: own rows that may take this order type; None when the engine gave none."""
        return None if self.legal_obj is None else ((self.legal_obj >> np.uint64(order_type)) & np.uint64(1)).astype(bool)

    def legal_targets(self, order_type: int) -> np.ndarray | None:
        """(n,) bool: rows that may be the target of this order type; None when the engine gave none."""
        return None if self.legal_tgt is None else ((self.legal_tgt >> np.uint64(order_type)) & np.uint64(1)).astype(bool)

    # ---- the pair block: all of these answer "who can do what to whom" from the engine's own per-unit check
    def pair_kind(self, order_type: int, power: int = -1):
        """The kind index of an order type (power_at_object: of that power), or None when the block has none."""
        if self.pair_bits is None:
            return None
        for k in range(len(self.pair_ktype)):
            if int(self.pair_ktype[k]) == order_type and int(self.pair_kpow[k]) == power and (power >= 0 or k < PAIR_FIXED):
                return k
        return None

    def _actor_sel(self, n: int, units=None) -> np.ndarray:
        """ordinals of actors whose row is below n (and, when given, among `units`)"""
        rows = self.pair_rows.astype(np.int64)
        ok = (rows < n)
        if units is not None:
            ok &= np.isin(rows, np.asarray(list(units), np.int64))
        return np.nonzero(ok)[0]

    def pair_actor_rows(self, kind: int, n: int) -> np.ndarray:
        """(n,) bool: actor rows that have at least one target for this kind"""
        v = np.zeros(n, bool)
        a = self._actor_sel(n)
        has = self.pair_bits[kind][a].any(axis=1)
        v[self.pair_rows[a].astype(np.int64)[has]] = True
        return v

    def pair_targets(self, kind: int, n: int, units) -> np.ndarray:
        """(n,) bool: target rows some unit of `units` may give kind's order on"""
        a = self._actor_sel(n, units)
        w = np.bitwise_or.reduce(self.pair_bits[kind][a], axis=0) if len(a) else np.zeros(PAIR_WORDS, np.uint64)
        return np.unpackbits(w.view(np.uint8), bitorder="little")[:n].astype(bool) if True else None

    def power_actor_rows(self, which: int, p: int, n: int) -> np.ndarray:
        """(n,) bool: actor rows that may fire power p (which 0 plain, 1 at a location)"""
        v = np.zeros(n, bool)
        a = self._actor_sel(n)
        has = ((self.pwr_ok[which][a, p >> 6] >> np.uint64(p & 63)) & np.uint64(1)).astype(bool)
        v[self.pair_rows[a].astype(np.int64)[has]] = True
        return v

    def power_args(self, typ_name: str, n: int, rows: np.ndarray) -> np.ndarray:
        """(MAX_POWERS,) bool: powers some actor of `rows` (n bool) may fire with this order type ('power', 'power_at_location', 'power_at_object')"""
        out = np.zeros(S.MAX_POWERS, bool)
        a = self._actor_sel(n)
        a = a[rows[self.pair_rows[a].astype(np.int64)]]
        if not len(a):
            return out
        if typ_name == "power_at_object":
            for k in range(PAIR_FIXED, len(self.pair_ktype)):
                p = int(self.pair_kpow[k])
                if p >= 0 and self.pair_bits[k][a].any():
                    out[p] = True
            return out
        w = np.bitwise_or.reduce(self.pwr_ok[0 if typ_name == "power" else 1][a], axis=0)
        return np.unpackbits(w.view(np.uint8), bitorder="little")[:S.MAX_POWERS].astype(bool)

    def col(self, name: str) -> np.ndarray:
        return self.entities[:, S.ENTITY.index(name)]


class Env:
    """One environment's slot. The trainer creates it; we open it (waiting until it exists)."""

    def __init__(self, name: str, wait_s: float = 120):
        t0 = time.time()
        self.obs_event = self.act_event = None
        while True:
            self.obs_event = k32.OpenEventW(EVENT_ALL, False, f"Local\\WarRoomGymObs_{name}")
            if self.obs_event:
                break
            if time.time() - t0 > wait_s:
                raise TimeoutError(f"the trainer never opened environment {name}")
            time.sleep(0.2)
        self.act_event = k32.OpenEventW(EVENT_ALL, False, f"Local\\WarRoomGymAct_{name}")
        self.mm = mmap.mmap(-1, S.SLOT_BYTES, tagname=f"Local\\WarRoomGymShm_{name}")
        self.seen = 0

    def header(self) -> dict:
        return dict(zip(HEADER_NAMES, struct.unpack_from(HEADER_FMT, self.mm, 0)))

    def ready(self) -> bool:
        """Does observe() have something to read (as TcpEnv.ready)? Two seats: the game asks either one, so neither can be waited on."""
        return self.header()["obs_seq"] != self.seen

    def observe(self, timeout_s: float = 120, alive=None) -> Observation | None:
        """The next observation (blocks until the trainer publishes it); None once the game is over, or once
        `alive()` says the trainer process has gone."""
        t0 = time.time()
        while True:
            h = self.header()
            if h["obs_seq"] != self.seen:
                break
            k32.WaitForSingleObject(self.obs_event, 200)
            if alive is not None and not alive():
                return None
            if time.time() - t0 > timeout_s:
                raise TimeoutError("no observation from the trainer")
        self.seen = h["obs_seq"]
        if h["status"] != S.STATUS["observation"]:
            return None
        if h["version"] != S.VERSION:
            raise RuntimeError(f"the trainer writes layout version {h['version']}, this code reads {S.VERSION}: "
                               "rebuild the trainer, or use the code of its version")
        return parse_slot(self.mm, h)

    def act(self, orders: list[Order]):
        """Answer the last observation (lockstep: the game resumes; live: the orders apply next frame)."""
        orders = (orders + [Order()] * S.MAX_ORDERS)[:S.MAX_ORDERS]
        for i, o in enumerate(orders):
            self.mm[OFF["actions"] + i * OFF["order_bytes"]:OFF["actions"] + (i + 1) * OFF["order_bytes"]] = o.pack()
        # act_seq answers obs_seq; the trainer reads the orders only after it sees this
        struct.pack_into("<I", self.mm, 4 * HEADER_NAMES.index("act_seq"), self.seen)
        k32.SetEvent(self.act_event)


class TcpEnv:
    """The same as Env over a TCP socket (29 Oct): the trainer, started with WARROOM_BRIDGE_TCP=<port> in lockstep mode
    (-wrgym), connects to us on localhost, sends each observation (the slot up to the actions) and waits for the orders.
    For a bot that can't reach Windows shared memory: Linux Python with a trainer under Wine (hosta)."""

    def __init__(self, port: int = 0, wait_s: float = 600):  # 31 Oct: 180 s lost whole iterations, a Wine start takes 50-190 s when 30-48 start together
        self.srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.srv.bind(("127.0.0.1", port))          # port 0: a free one (many games side by side), see self.port
        self.port = self.srv.getsockname()[1]
        self.srv.listen(1)
        self.srv.settimeout(wait_s)
        self.wait_s, self.t_open = wait_s, time.time()
        self.conn = None
        self.buf = bytearray(S.SLOT_BYTES)
        self.closed = False
        self.last = {}

    def header(self) -> dict:
        """The last header received (Env.header reads the live one; over TCP the game's last word is the last)."""
        return self.last

    def ready(self) -> bool:
        """Does observe() have something to read? With two seats the game asks either one, so neither can be waited on."""
        return self.closed or bool(select.select([self.conn or self.srv], [], [], 0)[0])

    def observe(self, timeout_s: float = 120, alive=None) -> Observation | None:
        if self.closed:
            return None
        if self.conn is None:
            # (31 Oct 11:52) 88 games died before they connected and their workers sat out the whole wait: ask every 5 s
            # whether the game is still there, as the reads below do
            self.srv.settimeout(5.0)
            while self.conn is None:
                try:
                    self.conn, _ = self.srv.accept()
                except socket.timeout:
                    if alive is not None and not alive():
                        return None
                    if time.time() - self.t_open > self.wait_s:
                        raise TimeoutError("the trainer never connected")
            self.conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.conn.settimeout(1.0)
        view, need, got, t0 = memoryview(self.buf), OFF["actions"], 0, time.time()
        while got < need:
            try:
                k = self.conn.recv_into(view[got:need])
            except socket.timeout:
                if (alive is not None and not alive()) or time.time() - t0 > timeout_s:
                    self.closed = True
                    return None
                continue
            if k == 0:
                self.closed = True
                return None
            got += k
        h = dict(zip(HEADER_NAMES, struct.unpack_from(HEADER_FMT, self.buf, 0)))
        self.last = h
        if h["status"] != S.STATUS["observation"]:
            self.closed = True
            return None
        if h["version"] != S.VERSION:
            raise RuntimeError(f"the trainer writes layout version {h['version']}, this code reads {S.VERSION}")
        if h.get("reserved0") == S.LEGAL_TAG:           # the legal block follows the observation chunk (WarRoomBridge.cpp)
            lo, hi, got = OFF["legal_obj"], OFF["end"], OFF["legal_obj"]
            while got < hi:
                try:
                    k = self.conn.recv_into(view[got:hi])
                except socket.timeout:
                    if (alive is not None and not alive()) or time.time() - t0 > timeout_s:
                        self.closed = True
                        return None
                    continue
                if k == 0:
                    self.closed = True
                    return None
                got += k
        if h.get("reserved1") == S.BTN_TAG:             # the button-state block follows the legal block
            hi, got = S.OFF_BUTTONS + 4 + S.BTN_MAX_BYTES, S.OFF_BUTTONS
            while got < hi:
                try:
                    k = self.conn.recv_into(view[got:hi])
                except socket.timeout:
                    if (alive is not None and not alive()) or time.time() - t0 > timeout_s:
                        self.closed = True
                        return None
                    continue
                if k == 0:
                    self.closed = True
                    return None
                got += k
        return parse_slot(self.buf, h)

    def act(self, orders: list[Order]):
        orders = (orders + [Order()] * S.MAX_ORDERS)[:S.MAX_ORDERS]
        self.conn.sendall(b"".join(o.pack() for o in orders))


QUIT_SENTINEL = 0x51554954         # "QUIT": order 0 of this type makes the engine end the game cleanly (exe e1x2, WarRoomBridge.cpp)
QUIT_MARKER = b"WARROOM_CLEAN_QUIT"    # a string only an exe with the command contains (its trainer.log line)


@dataclass
class QuitOrder(Order):
    def pack(self) -> bytes:
        return struct.pack(ORDER_FMT, QUIT_SENTINEL, 0, *([-1] * S.MAX_UNITS), 0, -1, 0.0, 0.0, -1, -1, 0.0, 0, 0)


def trainer_exe(exe: str | None = None) -> str:
    return exe or os.environ.get("WARROOM_TRAINER_EXE", "WarRoomTrainer.exe")


_EXE_MD5: dict = {}


def exe_md5(exe: str | None = None) -> str:
    """ops-1011 (review 6.9): md5 of the trainer exe a game runs (same lookup as start_trainer; cached per path, size and mtime). "" if unreadable."""
    try:
        import hashlib
        from bot import ladder
        p = trainer_exe(exe)
        p = p if os.path.isabs(p) else os.path.join(ladder.TRAINER, p)
        st = os.stat(p)
        k = (p, st.st_size, st.st_mtime_ns)
        if k not in _EXE_MD5:
            h = hashlib.md5()
            with open(p, "rb") as f:
                for b in iter(lambda: f.read(1 << 20), b""):
                    h.update(b)
            _EXE_MD5[k] = h.hexdigest()
        return _EXE_MD5[k]
    except Exception:
        return ""


def supports_quit(exe: str | None = None) -> bool:
    """Does this trainer exe know the quit command? A static scan for QUIT_MARKER (cached per path and mtime). False when not found."""
    from bot import ladder
    p = trainer_exe(exe)
    p = p if os.path.isabs(p) else os.path.join(ladder.TRAINER, p)
    try:
        key = (p, os.path.getmtime(p))
        if key not in _QUIT_SUPPORT:
            with open(p, "rb") as f:
                _QUIT_SUPPORT[key] = QUIT_MARKER in f.read()
        return _QUIT_SUPPORT[key]
    except OSError:
        return False


_QUIT_SUPPORT: dict = {}


def request_quit(env) -> bool:
    """Answer the game's current observation with the quit command: the engine ends the game at this frame through the same path as
    its time cap (session, replay and .wr.json sidecar written), then exits. Only for an exe where supports_quit() is true.
    True if sent (the connection was open)."""
    try:
        env.act([QuitOrder()])
        return True
    except OSError:
        return False


def parse_slot(buf, h: dict) -> Observation:
    """An observation from a slot's bytes (shared memory or what TcpEnv received)."""
    n = h["n_entities"]
    ent = np.frombuffer(buf, np.float32, S.MAX_ENTITIES * S.ENTITY_FLOATS, OFF["entities"]).reshape(S.MAX_ENTITIES, S.ENTITY_FLOATS)[:n].copy()
    return Observation(
        header=h, entities=ent,
        ids=np.frombuffer(buf, np.uint32, S.MAX_ENTITIES, OFF["ids"])[:n].copy(),
        planes=np.frombuffer(buf, np.uint8, S.PLANES * S.GRID * S.GRID, OFF["planes"]).reshape(S.PLANES, S.GRID, S.GRID).copy(),
        scalars=np.frombuffer(buf, np.float32, S.SCALARS, OFF["scalars"]).copy(),
        order_mask=np.frombuffer(buf, np.uint8, len(S.ORDERS), OFF["order_mask"]).astype(bool),
        unit_mask=np.frombuffer(buf, np.uint8, S.MAX_ENTITIES, OFF["unit_mask"])[:n].astype(bool),
        buildable=np.frombuffer(buf, np.int32, S.MAX_BUILDABLE, OFF["buildable"])[:h["n_buildable"]].copy(),
        buildable_by=np.frombuffer(buf, np.int32, S.MAX_BUILDABLE, OFF["buildable_by"])[:h["n_buildable"]].copy(),
        powers=np.frombuffer(buf, np.float32, S.MAX_POWERS, OFF["powers"]).copy(),
        sciences=np.frombuffer(buf, np.uint8, S.MAX_SCIENCES, OFF["sciences"]).astype(bool),
        own_sciences=np.frombuffer(buf, np.uint8, S.MAX_SCIENCES, OFF["own_sciences"]).copy(),
        enemy_sciences=np.frombuffer(buf, np.uint8, S.MAX_SCIENCES, OFF["enemy_sciences"]).copy(),
        upgrades=np.frombuffer(buf, np.uint8, S.MAX_UPGRADES, OFF["upgrades"]).copy(),
        enemy_powers=np.frombuffer(buf, np.float32, S.MAX_POWERS, OFF["enemy_powers"]).copy(),
        queue=np.frombuffer(buf, np.float32, S.MAX_QUEUE * S.QUEUE_FIELDS, OFF["queue"]).reshape(S.MAX_QUEUE, S.QUEUE_FIELDS).copy(),
        events=np.frombuffer(buf, np.float32, S.MAX_EVENTS * S.EVENT_FIELDS, OFF["events"]).reshape(S.MAX_EVENTS, S.EVENT_FIELDS).copy(),
        legal_obj=np.frombuffer(buf, np.uint64, S.MAX_ENTITIES, OFF["legal_obj"])[:n].copy() if h.get("reserved0") == S.LEGAL_TAG else None,
        legal_tgt=np.frombuffer(buf, np.uint64, S.MAX_ENTITIES, OFF["legal_tgt"])[:n].copy() if h.get("reserved0") == S.LEGAL_TAG else None,
        buttons_line=_buttons_line(buf, h),
        **(_pair(buf) if h.get("reserved0") == S.LEGAL_TAG else {}))


def _buttons_line(buf, h: dict):
    """The button-state line the trainer put after the legal block (header.reserved1 == BTN_TAG), or None."""
    if h.get("reserved1") != S.BTN_TAG:
        return None
    n = struct.unpack_from("<I", buf, S.OFF_BUTTONS)[0]
    if n == 0 or n > S.BTN_MAX_BYTES:
        return None
    return bytes(buf[S.OFF_BUTTONS + 4:S.OFF_BUTTONS + 4 + n]).decode("utf-8")


PAIR_ACTORS, PAIR_KINDS, PAIR_FIXED, PAIR_WORDS = 96, 16, 10, 8


def _pair(buf) -> dict:
    """The pair block (WarRoomLegal.h PAIR_OFF_*) from the slot's bytes."""
    o = OFF["pair"]
    bits_off = o + 256
    return dict(
        pair_rows=np.frombuffer(buf, np.uint16, PAIR_ACTORS, o).copy(),
        pair_ktype=np.frombuffer(buf, np.uint8, PAIR_KINDS, o + 192).copy(),
        pair_kpow=np.frombuffer(buf, np.int16, PAIR_KINDS, o + 208).copy(),
        pair_bits=np.frombuffer(buf, np.uint64, PAIR_KINDS * PAIR_ACTORS * PAIR_WORDS, bits_off).reshape(PAIR_KINDS, PAIR_ACTORS, PAIR_WORDS).copy(),
        pwr_ok=np.frombuffer(buf, np.uint64, 2 * PAIR_ACTORS * 3, bits_off + PAIR_KINDS * PAIR_ACTORS * PAIR_WORDS * 8).reshape(2, PAIR_ACTORS, 3).copy())


# ---------------------------------------------------------------- the D1 demo policy: random but always legal

TPL_CACHE = False       # (actor-speed 12 Nov) --tpl-cache: templates() reads templates.json once per file version (see below); off = a read per call, as always
_TPL = {}


def templates() -> list:
    from bot.ladder import TRAINER
    if TPL_CACHE:
        # scripted_opus.update_ahead called this once per observation: json.load of the same file ~10x per main decision (5-6 % of a
        # tomahawk_rush game's wall, g299773 cProfile). Same content: the key is the file's (mtime_ns, size), so a trainer rewriting it
        # (every start does) is read again. The caller gets the cached list; no caller mutates it.
        path = os.path.join(TRAINER, "UserData", "WarRoom", "templates.json")
        try:
            st = os.stat(path)
            key = (path, st.st_mtime_ns, st.st_size)
        except OSError:
            key = None
        if key is not None and key in _TPL:
            return _TPL[key]
        v = _templates_read()
        if key is not None:
            _TPL.clear()
            _TPL[key] = v
        return v
    return _templates_read()


def _templates_read() -> list:
    from bot.ladder import TRAINER
    # every trainer rewrites this file as it starts: with games starting side by side a read can catch it half
    # written (30 Oct, hosta: 1 of 20 sandbox games died on a JSONDecodeError), so a bad read waits and reads again
    for attempt in range(20):
        try:
            with open(os.path.join(TRAINER, "UserData", "WarRoom", "templates.json"), encoding="utf-8") as f:
                return json.load(f)
        except json.JSONDecodeError:
            if attempt == 19:
                raise
            time.sleep(0.5)


CORE = ("PowerPlant", "Barracks", "SupplyCenter", "WarFactory", "Airfield", "ArmsDealer", "SupplyStash",
        "StrategyCenter", "PropagandaCenter", "Palace", "BlackMarket")
NOT_ARMY = ("Dozer", "Worker", "SupplyTruck", "Chinook", "Hacker")


def random_policy(obs: Observation, rng: random.Random, names: list) -> list[Order]:
    """A test bot, not a model: random choices among legal orders, nudged to build a base, train an army and
    attack toward the mirrored start. It exercises every part of the bridge for the D1 demo."""
    E = S.ENTITY.index
    rows = np.flatnonzero(obs.unit_mask).tolist()
    if not rows:
        return [Order(delay_frames=30)]
    tmpl_name = lambda t: names[int(t)][0] if 0 <= int(t) < len(names) else ""
    workers = [r for r in rows if obs.entities[r, E("worker")] and not obs.entities[r, E("structure")]
               and "Dozer" in tmpl_name(obs.entities[r, E("template")]) or "Worker" in tmpl_name(obs.entities[r, E("template")])]
    producers = [r for r in rows if obs.entities[r, E("structure")]]
    army = [r for r in rows if not obs.entities[r, E("structure")] and not obs.entities[r, E("worker")]]
    enemies = np.flatnonzero((obs.col("relation") == 2) & (obs.col("ghost") == 0) & (obs.col("targetable") > 0)).tolist()
    by_worker = {int(t): int(r) for t, r in zip(obs.buildable, obs.buildable_by) if obs.entities[r, E("worker")]}
    by_factory = {int(t): int(r) for t, r in zip(obs.buildable, obs.buildable_by) if obs.entities[r, E("structure")]}
    can_build = [t for t in by_worker if any(k in tmpl_name(t) for k in CORE)]
    can_train = [t for t in by_factory if not any(k in tmpl_name(t) for k in NOT_ARMY)]
    mine = np.flatnonzero((obs.col("relation") == 0) & (obs.col("structure") == 1)).tolist()   # finished or not
    have = {tmpl_name(obs.entities[r, E("template")]).split("_")[-1] for r in mine}
    ccs = [r for r in producers if "CommandCenter" in tmpl_name(obs.entities[r, E("template")])]
    base = (float(obs.entities[ccs[0], E("x")]), float(obs.entities[ccs[0], E("y")])) if ccs else (0.5, 0.5)
    money = obs.scalars[S.SCALAR.index("money")]
    choices = []
    if workers and can_build and obs.order_mask[ORDER["construct"]] and money > 300:
        choices += ["construct"] * (3 if len(have) < 6 else 1)
    if producers and can_train and obs.order_mask[ORDER["queue_unit"]] and money > 200:
        choices += ["queue_unit"] * 3
    if len(army) >= 6:
        choices += ["attack_move"] * 2
        if enemies and obs.order_mask[ORDER["attack_object"]]:
            choices.append("attack_object")
    elif army:
        choices.append("guard_position")
    if not choices:
        return [Order(delay_frames=30)]
    kind = rng.choice(choices)
    if kind == "construct":
        idle = [w for w in workers if obs.entities[w, E("idle")]]
        if not idle:
            return [Order(delay_frames=30)]          # the worker is building: let it finish
        missing = [t for t in can_build if tmpl_name(t).split("_")[-1] not in have]
        t = rng.choice(missing or can_build)
        a, r = rng.uniform(0, 6.283), rng.uniform(0.035, 0.09)
        return [Order("construct", [rng.choice(idle)], x=float(np.clip(base[0] + r * np.cos(a), 0.02, 0.98)),
                      y=float(np.clip(base[1] + r * np.sin(a), 0.02, 0.98)), tmpl=t,
                      angle=rng.choice([0.0, 1.5708, 3.1416, 4.7124]), delay_frames=8)]
    if kind == "queue_unit":
        t = rng.choice(can_train)
        return [Order("queue_unit", [by_factory[t]], tmpl=t, delay_frames=15)]
    if kind == "guard_position":
        return [Order("guard_position", army, x=base[0] + (0.5 - base[0]) * 0.25, y=base[1] + (0.5 - base[1]) * 0.25,
                      delay_frames=60)]
    group = army if rng.random() < 0.7 else rng.sample(army, max(1, len(army) // 2))
    if kind == "attack_object":
        # only targets some of the group can hit: anti-air bits for a target in the air, anti-ground otherwise
        def hits(u, t):
            anti = int(obs.entities[u, E("antimask")])
            if obs.entities[t, E("airborne")]:
                return bool(anti & (0x01 | 0x20))
            return bool(anti & 0x02)
        pairs = [(t, [u for u in group if hits(u, t)]) for t in enemies]
        pairs = [(t, us) for t, us in pairs if us]
        if not pairs:
            return [Order("attack_move", group, x=1 - base[0], y=1 - base[1], delay_frames=90)]
        t, us = rng.choice(pairs)
        return [Order("attack_object", us, target_kind="entity", target_row=t, delay_frames=60)]
    return [Order("attack_move", group, x=1 - base[0], y=1 - base[1], delay_frames=90)]


_GYM_SEQ = 0     # games started by this process (start_trainer)


def wine_env(env: dict) -> dict:
    """What a trainer under Wine needs. Drawing goes D3D8 -> wined3d -> Mesa in software: llvmpipe's JIT runs out of the
    32-bit game's address space ("LLVM ERROR: Unable to allocate section memory!") before the drill loads. softpipe has no
    JIT, and a -wrhidden game draws no frames anyway (W3DDisplay skips them), so the slower rasteriser costs nothing. The
    PC's own runtime DLLs (copied next to the exe): Wine's ucrtbase math differs in the last bit (the simulation drifts),
    and these are the ones the bridge games were checked with."""
    return {"GALLIUM_DRIVER": "softpipe", "WINEDLLOVERRIDES": "ucrtbase,msvcp140,msvcp140_atomic_wait,vcruntime140=n,b", **env}


def start_trainer(drill: dict, drill_path: str, tag: str, extra_env: dict | None = None, exe: str | None = None,
                  args: list | None = None):
    """Start a lockstep (-wrgym) game from a drill and connect to it: (process, env). The one place that knows the two
    hosts (30 Oct): on Windows the trainer runs natively and talks through shared memory (Env); on Linux (hosta) it
    runs under Wine, its file arguments are Z:\\ paths, and it talks over TCP (TcpEnv, a free port per game)."""
    from bot import ladder
    from bot.extract import WINE, wpath
    exe = exe or os.environ.get("WARROOM_TRAINER_EXE", "WarRoomTrainer.exe")
    for k in ("session", "state"):           # every file the game opens (Z:\ paths under Wine)
        if drill.get(k):
            drill = {**drill, k: wpath(drill[k])}
    if drill.get("ghosts"):
        drill = {**drill, "ghosts": [{**g, "file": wpath(g["file"])} if g.get("file") else g for g in drill["ghosts"]]}
    with open(drill_path, "w", encoding="utf-8") as f:
        json.dump(drill, f, indent=1)
    # the gym name names the trainer's shared memory and events: one per game, or games side by side share a slot and
    # overwrite each other's observations and orders (30 Oct, hosta: 4 sandbox games all "t1_0" -> ~10 of ~560 orders
    # reached the game; Wine's processes share one wineserver, so even the TCP games collide)
    global _GYM_SEQ
    _GYM_SEQ += 1
    gym = f"{tag}_{os.getpid()}_{_GYM_SEQ}"
    cmd = ["-wrdrill", wpath(drill_path), "-nologo", "-win", "-xres", "800", "-yres", "600", "-wrhidden",
           "-noaudio", "-wrfast", "-wrgym", gym] + (args or [])
    popen_env = {"WARROOM_LEGAL": "1", **os.environ, **(extra_env or {}), "WR_GAME": gym}     # (31 Oct) Wine hands its env to every child: the game's explorer.exe carries this name
    seats = max(1, len(drill.get("bots") or []))     # (30 Oct) two bots in one game: one environment each, in the drill's order
    if WINE:
        envs = [TcpEnv(0) for _ in range(seats)]
        popen_env["WARROOM_BRIDGE_TCP"] = ",".join(str(e.port) for e in envs)
        proc = subprocess.Popen(["nice", "-n", "19", "wine", exe] + cmd, cwd=ladder.TRAINER, env=wine_env(popen_env),
                                stdout=open(drill_path + ".wine.log", "w"), stderr=subprocess.STDOUT)
        proc.wr_game = gym
        return proc, envs[0] if seats == 1 else envs
    proc = subprocess.Popen([os.path.join(ladder.TRAINER, exe)] + cmd, cwd=ladder.TRAINER, env=popen_env,
                            creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS)
    envs = [Env(gym if i == 0 else f"{gym}_{i}") for i in range(seats)]
    return proc, envs[0] if seats == 1 else envs


def reap_explorers(proc) -> list:
    """(31 Oct, hosta) Kill the idle desktop processes a finished game left behind; returns their pids. Under Wine a game that
    finds no desktop window starts `explorer.exe /desktop`; on a cold server every game of a burst finds none (the Medium
    gates, 11:07: 44 games, 44 explorers), the extra ones never exit and each keeps an X client, so Xvfb's 256 clients ran out
    and new games failed with "the trainer never connected". The one that owns the desktop has 4 threads and serves the
    other games; a loser has 1 and does nothing. Only this game's own (its WR_GAME env, set in start_trainer), same user,
    single-threaded explorer.exe: never by name alone, never another game's, never the desktop owner."""
    gym = getattr(proc, "wr_game", None)
    if not gym:
        return []
    want, me, gone = f"WR_GAME={gym}".encode(), os.getuid(), []
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            if os.stat(f"/proc/{d}").st_uid != me:
                continue
            with open(f"/proc/{d}/comm") as f:
                if f.read().strip() != "explorer.exe":
                    continue
            with open(f"/proc/{d}/environ", "rb") as f:
                if want not in f.read().split(b"\0"):
                    continue
            if len(os.listdir(f"/proc/{d}/task")) != 1:
                continue
            os.kill(int(d), signal.SIGKILL)
            gone.append(int(d))
        except OSError:        # gone already, or not ours to read
            pass
    return gone


def demo(args):
    from bot import ladder
    out = os.path.join(ladder.OUT, "bridge_demo")
    os.makedirs(out, exist_ok=True)
    d = {"title": "Bridge demo", "map": next((m for m in ladder.MAPS if args.map.lower() in m.lower()), ladder.MAPS[0]), "faction": "FactionAmerica", "observer": True,
         "end_on_win": True, "max_s": args.seconds, "seed": 4242, "you_slot": 0, "holograms": False, "steps": [],
         "session": os.path.join(out, "demo.session.json"),
         "bots": [{"slot": 1, "faction": args.faction, "start": 0, "color": 2}],
         "ais": [{"slot": 2, "level": args.level, "faction": "FactionGLA", "start": 1, "color": 1}]}
    proc, env = start_trainer(d, os.path.join(out, "demo.drill.json"), args.env, exe=args.exe)
    names = templates()
    rng = random.Random(1)
    t0, decisions, frame0 = time.time(), 0, None
    last = None
    while True:
        obs = env.observe()
        if obs is None:
            break
        if frame0 is None:
            frame0, t0 = obs.header["frame"], time.time()
        last = obs
        decisions += 1
        env.act(random_policy(obs, rng, names))
    proc.wait(timeout=60)
    h = env.header()
    wall = time.time() - t0
    frames = (last.header["frame"] - frame0) if last else 0
    print(f"{decisions} decisions over {frames / 60:.0f} game seconds in {wall:.1f} s: {frames / max(wall, 1e-3):.0f} frames/s "
          f"through the bridge; orders sent {h['sent']}, refused {h['illegal']}")
    if last is not None:
        own = last.col("relation") == 0
        kinds = sorted({names[int(t)][0] for t in last.col("template")[own] if t >= 0})
        print(f"at the end: {int(own.sum())} own things ({', '.join(kinds[:20])}), "
              f"{int((last.col('ghost') == 1).sum())} remembered enemies, money ${last.scalars[0]:.0f}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m bot.bridge")
    p.add_argument("--demo", action="store_true")
    p.add_argument("--env", default="demo1")
    p.add_argument("--seconds", type=float, default=600)
    p.add_argument("--level", default="easy")
    p.add_argument("--faction", default="FactionAmerica")
    p.add_argument("--exe", default=None, help="a test build by name (default: WARROOM_TRAINER_EXE or WarRoomTrainer.exe)")
    p.add_argument("--map", default="Tournament Desert", help="part of a ladder map name")
    args = p.parse_args(argv)
    if args.demo:
        demo(args)


if __name__ == "__main__":
    sys.exit(main())
