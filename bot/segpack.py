"""(6 Nov, net budget) Lossless columnar wire form of a segment body, smaller than lzma of the pickle.

A segment body is ~65 decision dicts, each with an "enc" dict of ~40 small arrays. Pickled, the same field of consecutive decisions is
~40 KB apart, so lzma sees little of it. Here every enc field is stacked across the decisions (one array per field, ragged first
axes concatenated with their lengths, an all-equal field stored once, "ent" transposed to column-major) and the rest of the body
(calls, samples, ...) stays a small pickle. One xz stream (lc0 lp2 pb2: the literal context suits 4-byte floats) with a CRC.
unpack returns a body equal to the packed one in every array (dtype, shape, bytes) and every other value; nothing is rounded,
dropped or recomputed. pack returns None for a body it does not recognise (the caller sends the plain form).
Measured on 6 real segments: 61.9 KB (lzma-1 of the pickle) -> 53.2 KB (preset 3); the float entity features are 79% of what is left
and are incompressible without changing values (temporal XOR/diff, row matching, lane splits all measured worse)."""
import json, lzma, pickle, struct

import numpy as np

RAGGED = ("ent", "valid", "umask", "etmpl", "since", "ltype")       # first axis = the decision's entity count
CM = ("ent",)                                                        # stored column-major
PRESET = 3
_F = [dict(id=lzma.FILTER_LZMA2, preset=PRESET, lc=0, lp=2, pb=2)]


def _ok(a) -> bool:
    return isinstance(a, np.ndarray) and a.dtype.kind in "biuf" and a.dtype.byteorder in "=|<"


def pack(body: dict):
    try:
        decs = body["decs"]
        if not decs:
            return None
        encs = [d["enc"] for d in decs]
        keys = list(encs[0])
        if not decs or any(list(e) != keys for e in encs) or not all(_ok(e[k]) for e in encs for k in keys):
            return None
    except (KeyError, TypeError, AttributeError):
        return None
    meta, blobs = [], []
    for k in keys:
        xs = [np.ascontiguousarray(e[k]) for e in encs]
        dt = xs[0].dtype
        if any(x.dtype != dt for x in xs) or any(x.ndim != xs[0].ndim for x in xs):
            return None
        tail = xs[0].shape[1:]
        if any(x.shape[1:] != tail for x in xs):
            return None
        if k in RAGGED and xs[0].ndim >= 1:
            lens = [int(x.shape[0]) for x in xs]
            st = np.concatenate(xs, 0)
        else:
            if any(x.shape != xs[0].shape for x in xs):
                return None
            lens = None
            st = np.stack(xs)
        const = len(xs) > 1 and all(x.shape == xs[0].shape and x.tobytes() == xs[0].tobytes() for x in xs)
        if const:
            arr = xs[0]
        else:
            arr = np.ascontiguousarray(st.T) if k in CM and st.ndim == 2 else st
        meta.append({"k": k, "dt": dt.str, "shape": list(arr.shape), "lens": lens, "const": const, "n": len(xs),
                     "cm": bool(k in CM and not const and st.ndim == 2)})
        blobs.append(arr.tobytes())
    skel = dict(body)
    skel["decs"] = [{kk: vv for kk, vv in d.items() if kk != "enc"} for d in decs]
    sk = pickle.dumps(skel, protocol=5)
    head = json.dumps(meta, separators=(",", ":")).encode()
    payload = struct.pack("<II", len(head), len(sk)) + head + sk + b"".join(blobs)
    return lzma.compress(payload, format=lzma.FORMAT_XZ, check=lzma.CHECK_CRC32, filters=_F)


def unpack(wire: bytes) -> dict:
    p = lzma.decompress(wire)
    hl, sl = struct.unpack_from("<II", p, 0)
    meta = json.loads(p[8:8 + hl])
    skel = pickle.loads(p[8 + hl:8 + hl + sl])
    off = 8 + hl + sl
    cols = {}
    for m in meta:
        dt = np.dtype(m["dt"])
        n = int(np.prod(m["shape"], dtype=np.int64)) * dt.itemsize
        arr = np.frombuffer(p, dt, n // dt.itemsize, off).reshape(m["shape"])
        off += n
        if m["cm"]:
            arr = arr.T
        cols[m["k"]] = (m, arr)
    decs = skel["decs"]
    for i, d in enumerate(decs):
        enc = {}
        for k, (m, arr) in cols.items():
            if m["const"]:
                a = arr
            elif m["lens"] is not None:
                a = arr[sum(m["lens"][:i]):sum(m["lens"][:i + 1])]
            else:
                a = arr[i]
            enc[k] = np.array(a, copy=True, order="C")
        d["enc"] = enc
    return skel
