"""Lossless per-game trace packing for the PC GPU learner (stdlib + numpy only; runs on hosta and on the PC).

A game file (online.play's g<k>.pkl) is a list of rows {obs: zlib(pickle(Observation)), trace, lp, core, f, reward[, state0]}.
The learner (bot/gpu_learner.Recorder replaying Policy._act) reads the Observation fields in KEEP, the header is kept whole, and a
field not in KEEP is shipped as None. KEEP was the fields traced by attribute access (remeasure/accessed.json, a model without the
button input), which missed buttons_line: until 4 Nov every cfg-btn model's tape read all-"absent" buttons (the header still had
BTN_TAG, imitate.live_button_codes). Since then KEEP is every field (tests/test_pack_buttons.py holds it to bridge.Observation).
The kept arrays are stored field-major, each decision XOR-ed with the previous one (over the common prefix), byte-shuffled per
item size, and compressed with lzma/zlib per field; a str (buttons_line) is stored as its utf-8 bytes, dtype STR in its shapes.
unpack() rebuilds a game pkl in the original format (obs re-pickled, every field the file lacks None)."""
from __future__ import annotations
import io, lzma, os, pickle, struct, sys, zlib
import numpy as np

KEEP = ["buildable", "buildable_by", "buttons_line", "enemy_powers", "enemy_sciences", "entities", "events", "ids", "legal_obj",
        "legal_tgt", "order_mask", "own_sciences", "pair_bits", "pair_kpow", "pair_ktype", "pair_rows", "planes", "powers", "pwr_ok",
        "queue", "scalars", "sciences", "unit_mask", "upgrades"]
STR = "utf-8"           # a str field's dtype in its shapes entry: not a numpy dtype, so a reader from before 4 Nov fails on a line
MAGIC = b"WRP1"         # (files from before 4 Nov have no buttons_line field: it unpacks as None, as it did)
DELTA = os.environ.get("WRP_DELTA", "0") == "1"
SHUF = os.environ.get("WRP_SHUF", "0") == "1"


def _comp(b: bytes, how: str) -> bytes:
    if how == "xz":
        return lzma.compress(b, format=lzma.FORMAT_RAW, filters=[{"id": lzma.FILTER_LZMA2, "preset": 6, "dict_size": 1 << 26}])
    if how == "z9":
        return zlib.compress(b, 9)
    raise ValueError(how)


def _decomp(b: bytes, how: str) -> bytes:
    if how == "xz":
        return lzma.decompress(b, format=lzma.FORMAT_RAW, filters=[{"id": lzma.FILTER_LZMA2, "preset": 6, "dict_size": 1 << 26}])
    return zlib.decompress(b)


def _shuffle(b: np.ndarray, item: int) -> np.ndarray:
    if item == 1 or b.size % item:
        return b
    return np.ascontiguousarray(b.reshape(-1, item).T).reshape(-1)


def _unshuffle(b: np.ndarray, item: int) -> np.ndarray:
    if item == 1 or b.size % item:
        return b
    return np.ascontiguousarray(b.reshape(item, -1).T).reshape(-1)


def _itemsize(dt: str) -> int:
    return 1 if dt == STR else np.dtype(dt).itemsize


def pack_obs(objs: list, how: str = "xz", shuffle: bool = True, stats: dict | None = None) -> dict:
    out = {"fields": {}, "headers": [o.header for o in objs], "n": len(objs)}
    for k in KEEP:
        shapes, parts, prev = [], [], None
        for o in objs:
            a = getattr(o, k)
            if a is None:
                shapes.append(None); continue
            if isinstance(a, str):
                b = np.frombuffer(a.encode("utf-8"), np.uint8)
                shapes.append((b.shape, STR))
            else:
                a = np.ascontiguousarray(a)
                shapes.append((a.shape, a.dtype.str))
                b = a.view(np.uint8).reshape(-1)
            if prev is not None and DELTA:
                m = min(len(prev), len(b))
                d = b.copy(); d[:m] ^= prev[:m]
            else:
                d = b
            parts.append(d); prev = b
        item = _itemsize(shapes[0][1]) if shapes and shapes[0] else 1
        raw = np.concatenate(parts) if parts else np.zeros(0, np.uint8)
        if shuffle and SHUF:
            raw = _shuffle(raw, item)
        c = _comp(raw.tobytes(), how)
        out["fields"][k] = (zlib.compress(pickle.dumps(shapes, 5), 9), item, c)
        if stats is not None:
            stats[k] = stats.get(k, 0) + len(c)
    return out


def unpack_obs(p: dict, how: str = "xz", shuffle: bool = True, cls=None) -> list:
    n = p["n"]; cols = {}
    for k, (sb, item, c) in p["fields"].items():
        shapes = pickle.loads(zlib.decompress(sb))
        raw = np.frombuffer(_decomp(c, how), np.uint8)
        if shuffle and SHUF:
            raw = _unshuffle(raw, item)
        pos, prev, col = 0, None, []
        for s in shapes:
            if s is None:
                col.append(None); continue
            shape, dt = s
            nb = int(np.prod(shape, dtype=np.int64)) * _itemsize(dt)
            b = raw[pos:pos + nb].copy(); pos += nb
            if prev is not None and DELTA:
                m = min(len(prev), len(b)); b[:m] ^= prev[:m]
            prev = b
            col.append(b.tobytes().decode("utf-8") if dt == STR else b.view(dt).reshape(shape).copy())
        cols[k] = col
    objs = []
    for i in range(n):
        kw = {f: None for f in cls.__dataclass_fields__}
        for k in cols:
            kw[k] = cols[k][i]
        kw["header"] = p["headers"][i]
        objs.append(cls(**kw))
    return objs


def pack_game(path: str, how: str = "xz", stats: dict | None = None) -> bytes:
    with open(path, "rb") as f:
        g = pickle.load(f)
    objs = [pickle.loads(zlib.decompress(x["obs"])) for x in g]
    p = pack_obs(objs, how, True, stats)
    meta = [{k: v for k, v in x.items() if k != "obs"} for x in g]
    body = pickle.dumps({"how": how, "obs": p, "meta": meta}, 5)
    return MAGIC + lzma.compress(body, preset=6) if False else MAGIC + zlib.compress(body, 6)


def unpack_game(blob: bytes, cls, level: int = 1) -> list:
    assert blob[:4] == MAGIC, "not a WRP1 game"
    d = pickle.loads(zlib.decompress(blob[4:]))
    objs = unpack_obs(d["obs"], d["how"], True, cls)
    return [dict(m, obs=zlib.compress(pickle.dumps(o, 5), level)) for m, o in zip(d["meta"], objs)]


if __name__ == "__main__":
    import time
    sys.path.insert(0, os.environ.get("WR_TREE", r"C:\Users\you\WarRoom\joint_gpu"))
    from bot import bridge
    how = sys.argv[1]
    tot0 = tot1 = 0
    for p in sys.argv[2:]:
        st = {}; t0 = time.time(); blob = pack_game(p, how, st); t1 = time.time()
        g2 = unpack_game(blob, bridge.Observation); t2 = time.time()
        n0, n1 = os.path.getsize(p), len(blob); tot0 += n0; tot1 += n1
        print(f"{os.path.basename(p)} dec {len(g2)} {n0} -> {n1} ({n1/n0:.3f}) {n1/len(g2):.0f} B/dec pack {t1-t0:.1f}s unpack {t2-t1:.1f}s", flush=True)
        if len(sys.argv) == 3:
            print({k: v for k, v in sorted(st.items(), key=lambda kv: -kv[1])[:8]})
    print("TOTAL", tot0, tot1, tot1 / tot0)
