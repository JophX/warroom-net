"""A test copy of a map that the stock AI can play on.

    python -m bot.make_test_map "!1v1 cxn 3 oils"

The engine loads the stock AI's scripts only when a map's sides have none of their own, and only onto the Skirmish sides
the map declares (SidesList::prepareForMP_or_Skirmish). So the copy has no scripts and no player side but Civilian and the
Skirmish ones (on 3 oils `PlyrAmerica` otherwise ends the game at 8 s). Terrain and objects stay. The map's rule scripts go
(on 3 oils: Aurora and carpet bomber hidden, start cash set), so use it only for games against the stock AI.
"""
import os
import shutil
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from warroom.maps import unpack_map  # noqa: E402

MAPS = r"C:\WarRoomBot\Trainer\UserData\Maps"
SUFFIX = " test"


def read_dict(b: bytes, q: int, names: dict) -> tuple[dict, int]:
    n = struct.unpack_from("<H", b, q)[0]
    q += 2
    out = {}
    for _ in range(n):
        k = struct.unpack_from("<I", b, q)[0]
        q += 4
        kind = k & 255
        if kind == 0:
            val, q = b[q], q + 1
        elif kind in (1, 2):
            val, q = struct.unpack_from("<i" if kind == 1 else "<f", b, q)[0], q + 4
        elif kind in (3, 4):
            ln = struct.unpack_from("<H", b, q)[0] * (1 if kind == 3 else 2)
            val, q = b[q + 2:q + 2 + ln].decode("latin1" if kind == 3 else "utf-16"), q + 2 + ln
        else:
            raise ValueError(f"unknown dict value type {kind}")
        out[names[k >> 8]] = val
    return out, q


def clean_sides(b: bytes, names: dict) -> bytes:
    q, sides, teams = 4, [], []
    for _ in range(struct.unpack_from("<I", b, 0)[0]):
        d, e = read_dict(b, q, names)
        if struct.unpack_from("<I", b, e)[0]:
            raise ValueError(f"side {d.get('playerName')} has a build list")
        sides.append((d, b[q:e]))
        q = e + 4
    n = struct.unpack_from("<I", b, q)[0]
    q += 4
    for _ in range(n):
        d, e = read_dict(b, q, names)
        teams.append((d, b[q:e]))
        q = e
    keep = [s for s in sides if s[0].get("playerName", "") == "" or s[0].get("playerFaction") == "FactionCivilian"
            or s[0].get("playerName", "").startswith("Skirmish")]
    who = {s[0].get("playerName", "") for s in keep}
    kept_teams = [t for t in teams if t[0].get("teamOwner", "") in who]
    lists_id, lists_ver, lists_size = struct.unpack_from("<IHI", b, q)
    if q + 10 + lists_size != len(b):
        raise ValueError("PlayerScriptsList is not the end of SidesList")
    one_id, one_ver = struct.unpack_from("<IH", b, q + 10)
    lists = struct.pack("<IHI", one_id, one_ver, 0) * len(keep)     # each side's script list, empty
    return (struct.pack("<I", len(keep)) + b"".join(s[1] + struct.pack("<I", 0) for s in keep)
            + struct.pack("<I", len(kept_teams)) + b"".join(t[1] for t in kept_teams)
            + struct.pack("<IHI", lists_id, lists_ver, len(lists)) + lists)


def make(d: bytes) -> bytes:
    if d[:4] != b"CkMp":
        raise ValueError("not an unpacked map")
    p, names = 8, {}
    for _ in range(struct.unpack_from("<I", d, 4)[0]):
        ln = d[p]
        names[struct.unpack_from("<I", d, p + 1 + ln)[0]] = d[p + 1:p + 1 + ln].decode()
        p += 1 + ln + 4
    out = bytearray(d[:p])
    while p + 10 <= len(d):
        cid, ver, size = struct.unpack_from("<IHI", d, p)
        body = d[p + 10:p + 10 + size]
        if names[cid] == "SidesList":
            body = clean_sides(body, names)
        out += struct.pack("<IHI", cid, ver, len(body)) + body
        p += 10 + size
    return bytes(out)


def main() -> int:
    name = sys.argv[1]
    src = os.path.join(MAPS, name)
    out = make(unpack_map(open(os.path.join(src, name + ".map"), "rb").read()))
    dst = os.path.join(MAPS, name + SUFFIX)
    os.makedirs(dst, exist_ok=True)
    with open(os.path.join(dst, name + SUFFIX + ".map"), "wb") as f:
        f.write(out)
    shutil.copy(os.path.join(src, name + ".tga"), os.path.join(dst, name + SUFFIX + ".tga"))
    print(f"{dst}: {len(out)} bytes", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
