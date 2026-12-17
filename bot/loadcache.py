"""bot/loadcache.py: a pre-decoded, memory-mapped cache of imitate._file_parts (the training loader's per-file work).

One extracted game file (.npz, zlib) becomes one pack: a JSON header, then every array raw at 64-byte alignment. A chunk load reads
packs through np.memmap (file-backed pages, no inflate, no Python decode loops), so the loader thread no longer holds the GIL
against the training thread (4 Nov it09a: decode 130 ms a file, ~25 s a 32-file chunk under contention, GPU 16-46%).
The cache key holds everything _file_parts' output depends on: the data flags, the vocab sizes, the source file's size and
mtime (and its .kw.npy), and FORMAT. Bump FORMAT when _file_parts changes. A pack is written to a temp name and renamed, so a
killed writer leaves nothing half-readable. Used only when WARROOM_LOAD_CACHE names a folder (train_local sets it)."""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import struct

import numpy as np

FORMAT = 1
MAGIC = b"WRPK1\0\0\0"
ALIGN = 64


def flags_key(flags: tuple, extra: tuple = ()) -> str:
    return hashlib.sha1(repr((FORMAT, flags, extra)).encode()).hexdigest()[:12]


def source_stamp(f: str) -> list:
    st = [os.stat(f).st_size, int(os.stat(f).st_mtime)]
    kw = f + ".kw.npy"
    if os.path.isfile(kw):
        st += [os.stat(kw).st_size, int(os.stat(kw).st_mtime)]
    return st


def pack_path(root: str, key: str, f: str) -> str:
    return os.path.join(root, key, os.path.basename(f)[:-4] + ".pack")


def write_pack(path: str, result: tuple, stamp: list) -> int:
    """result = _file_parts' tuple (pp, bo, cum, keep, dropped, ent_n, n, g). Returns the bytes written."""
    pp, bo, cum, keep, dropped, ent_n, n, g = result
    arrays = {"bo": bo, "cum": cum, "keep": keep, "ent_n": ent_n}
    misc = {"dropped": dropped, "n": n, "g": g, "other": {}}
    for k, v in pp.items():
        if isinstance(v, np.ndarray) and v.dtype != object:
            arrays["pp:" + k] = v
        else:
            misc["other"][k] = v
    head, off = [], 0
    for k, v in arrays.items():
        v = np.ascontiguousarray(v)
        arrays[k] = v
        head.append([k, v.dtype.str, list(v.shape), off])
        off += -(-v.nbytes // ALIGN) * ALIGN
    blob = pickle.dumps({"stamp": stamp, "misc": misc, "head": head, "bytes": off})
    start = -(-(len(MAGIC) + 8 + len(blob)) // ALIGN) * ALIGN
    tmp = path + f".tmp{os.getpid()}"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(tmp, "wb") as fh:
        fh.write(MAGIC + struct.pack("<Q", len(blob)) + blob)
        fh.write(b"\0" * (start - fh.tell()))
        for k, dt, shp, o in head:
            fh.write(arrays[k].tobytes())
            fh.write(b"\0" * (-(-arrays[k].nbytes // ALIGN) * ALIGN - arrays[k].nbytes))
    os.replace(tmp, path)
    return start + off


def read_pack(path: str, stamp: list | None = None):
    """_file_parts' tuple again, the arrays being read-only views of the memory-mapped file; None when the pack is missing,
    unreadable or was made from another version of its source file."""
    try:
        mm = np.memmap(path, dtype=np.uint8, mode="r")
        if bytes(mm[:8]) != MAGIC:
            return None
        (ln,) = struct.unpack("<Q", bytes(mm[8:16]))
        meta = pickle.loads(bytes(mm[16:16 + ln]))
        if stamp is not None and meta["stamp"] != stamp:
            return None
        start = -(-(len(MAGIC) + 8 + ln) // ALIGN) * ALIGN
        if mm.shape[0] < start + meta["bytes"]:
            return None
        arr = {}
        for k, dt, shp, o in meta["head"]:
            dt = np.dtype(dt)
            cnt = int(np.prod(shp, dtype=np.int64))
            arr[k] = mm[start + o:start + o + cnt * dt.itemsize].view(dt).reshape(shp)
    except (OSError, ValueError, KeyError, EOFError, pickle.UnpicklingError, struct.error):
        return None
    m = meta["misc"]
    pp = {k[3:]: v for k, v in arr.items() if k.startswith("pp:")}
    pp.update(m["other"])
    return (pp, arr["bo"], arr["cum"], arr["keep"], m["dropped"], arr["ent_n"], m["n"], m["g"])


def cached_file_parts(f, root, parts_fn, flags, extra=()):
    """The cache's entry point (a module-level function: a worker pool can pickle it). A miss decodes with parts_fn(f, *flags)
    and writes the pack; a pack that cannot be written (disk full) is skipped, the decode result is still returned."""
    key = flags_key(flags, extra)
    path, stamp = pack_path(root, key, f), source_stamp(f)
    hit = read_pack(path, stamp)
    if hit is not None:
        return hit
    res = parts_fn(f, *flags)
    try:
        write_pack(path, res, stamp)
    except OSError:
        pass
    return res
