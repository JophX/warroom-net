"""The M1 fog test: no observation may show an enemy the player can't see.

For every observation in the extraction files (bot/parity.py writes them), every enemy row that is not a memory
(ghost) must stand where the player's fog plane says "in view" now: its own cell, or a neighbouring one (a unit
on a cell edge can be partly in view, which the game counts as seen; a building, two cells, since any part of its
footprint in view shows it). Anything else is a leak.

    python -m bot.fogcheck D:\\WarRoomEngine\\bot\\parity
"""
from __future__ import annotations

import glob
import json
import math
import os
import struct
import sys
import time
from functools import lru_cache

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import obs_spec as S  # noqa: E402
from warroom.gamedata import GameData  # noqa: E402
from warroom.ini import parse_number  # noqa: E402

OFF = S.offsets()
CHUNK = OFF["actions"]
E = S.ENTITY.index
HDR = {name: 4 * i for i, (name, _) in enumerate(S.HEADER)}   # every header field is 4 bytes
TRAINER = os.environ.get("WARROOM_TRAINER", r"C:\WarRoomBot\Trainer")     # (4 Nov) as ladder.py: a host runs with its own trainer folder
PARTITION_CELL = 40.0       # GameData.ini PartitionCellSize: the engine's partition manager cell (world units)


@lru_cache(maxsize=None)
def structure_radius() -> dict:
    """Template row -> hypot(GeometryMajorRadius, GeometryMinorRadius), for the templates that have geometry."""
    g = GameData.load(TRAINER, use_cache=True)
    geo = {c.name: c for c in g._chunks(["Data\\INI\\Default\\Object", "Data\\INI\\Object"], {"Object", "ObjectReskin"})}
    # (5 Nov) every game the engine starts rewrites templates.json: with games starting side by side a read can see it half
    # written (hosta, v7fixA: JSONDecodeError at char 49152 ended a whole refusal_count run). Wait for a whole file, as
    # imitate._vocab_json does
    path = os.path.join(TRAINER, "UserData", "WarRoom", "templates.json")
    for attempt in range(40):
        try:
            with open(path, encoding="utf-8") as f:
                names = [r[0] for r in json.load(f)]
            break
        except json.JSONDecodeError:
            if attempt == 39:
                raise
            time.sleep(0.5)
    out = {}
    for i, name in enumerate(names):
        c = geo.get(name)
        if c is None:
            continue
        major = parse_number(c.first("GeometryMajorRadius"), 0.0)
        minor = parse_number(c.first("GeometryMinorRadius"), major)
        if major > 0:
            out[i] = math.hypot(major, minor)
    return out


def margin(tid: int, cell: float) -> int:
    """Plane cells a building's footprint can reach from its centre: the engine shows it when any part is in view."""
    r = structure_radius().get(tid)
    return 2 if r is None else math.ceil((r + PARTITION_CELL) / cell)


def rows_out_of_view(ent: np.ndarray, fog: np.ndarray, cell: float) -> tuple[int, list]:
    """One observation: how many enemy rows are shown as in view, and the row numbers of those standing out of view.
    cell: world units per plane cell (map width / S.GRID)."""
    rows = np.flatnonzero((ent[:, E("relation")] == 2) & (ent[:, E("ghost")] == 0))
    bad = []
    for r in rows:
        gx = min(S.GRID - 1, max(0, int(ent[r, E("x")] * S.GRID)))
        gy = min(S.GRID - 1, max(0, int(ent[r, E("y")] * S.GRID)))
        k = margin(int(ent[r, E("template")]), cell) if ent[r, E("structure")] else 1
        if not (fog[max(0, gy - k):gy + k + 1, max(0, gx - k):gx + k + 1] == 255).any():
            bad.append(int(r))
    return len(rows), bad


def check(path: str) -> tuple[int, int, list]:
    data = np.fromfile(path, np.uint8)
    seen = leaks = 0
    examples = []
    for i in range(len(data) // CHUNK):
        ch = data[i * CHUNK:(i + 1) * CHUNK].tobytes()
        n = struct.unpack_from("<I", ch, 28)[0]
        frame = struct.unpack_from("<I", ch, 16)[0]
        cell = struct.unpack_from("<f", ch, HDR["map_w"])[0] / S.GRID
        ent = np.frombuffer(ch, np.float32, S.MAX_ENTITIES * S.ENTITY_FLOATS, OFF["entities"]).reshape(-1, S.ENTITY_FLOATS)[:n]
        fog = np.frombuffer(ch, np.uint8, S.GRID * S.GRID, OFF["planes"] + S.PLANE_NAMES.index("fog") * S.GRID * S.GRID).reshape(S.GRID, S.GRID)
        n_seen, bad = rows_out_of_view(ent, fog, cell)
        seen += n_seen
        leaks += len(bad)
        for r in bad[:max(0, 5 - len(examples))]:
            examples.append((os.path.basename(path), frame, r))
    return seen, leaks, examples


def main(argv=None):
    folder = (argv or sys.argv[1:] or [r"D:\WarRoomEngine\bot\parity"])[0]
    total_seen = total_leaks = 0
    for p in sorted(glob.glob(os.path.join(folder, "*.bin"))):
        seen, leaks, ex = check(p)
        total_seen += seen
        total_leaks += leaks
        if leaks:
            print(os.path.basename(p), "leaks", leaks, ex)
    print(f"fog test: {total_leaks} leaks among {total_seen} enemy rows in view")


if __name__ == "__main__":
    sys.exit(main())
