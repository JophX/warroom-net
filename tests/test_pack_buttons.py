"""(4 Nov) bot/pack.py ships every Observation field, buttons_line included, so a cfg-btn model's tape (gpu_learner.record_rows on
pack.unpack_game, as transport runs it on the hosts and on the PC) replays the button list play read.

Until 4 Nov pack.KEEP lacked buttons_line (KEEP was traced with a model without the button input) while the header kept BTN_TAG,
so imitate.live_button_codes gave every decision of every btn-model tape "no button listed" (all "absent"). On that KEEP (a), (b)
and (c) fail.
(a) Every bridge.Observation field but the header (shipped whole) is in pack.KEEP: the guard for the class (a field the replay
    reads, dropped by the pack).
(b) A synthetic e1x game through pack_game / unpack_game, xz and z9, every WRP_DELTA / WRP_SHUF: every field comes back byte-equal
    (buttons_line the same str: lines of other lengths, one with non-ASCII text, a stale one, none), and observation_batch with the
    button input (what Policy._act gives the net) is equal on every decision, the codes not all "absent" where play's are not.
(c) A real e1x game's sidecar lines (byte-identical to the slot's line, bridge.Observation; skipped without the data): after the
    round trip the button codes equal training's (imitate.file_button_codes) on every decision.
(d) A file packed before 4 Nov (no buttons_line field) still unpacks, buttons_line None as before; the reader from before fails on
    a file with a line (np.dtype(pack.STR)) instead of dropping it.

    python tests/test_pack_buttons.py      (or: python -m pytest tests/test_pack_buttons.py)
"""
from __future__ import annotations

import gzip
import importlib.util
import json
import os
import pickle
import subprocess
import sys
import tempfile
import zlib

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from bot import bridge as B  # noqa: E402
from bot import buttons  # noqa: E402
from bot import imitate as I  # noqa: E402
from bot import obs_spec as S  # noqa: E402
from bot import pack  # noqa: E402

torch.set_num_threads(1)
X_E1X = os.environ.get("WARROOM_X_E1X", r"C:\WarRoomBot\data\x_stage23_e1x\out")
GAME = "3939234_1"
OLD_PACK = "e48282a6a3d8a430e37380f314d5d85c9dbce6f9"      # bot/pack.py before 4 Nov (the blob of 3fd0ded): KEEP without buttons_line
FIELDS = list(B.Observation.__dataclass_fields__)
NT, NU = I.vocab_sizes()
E = S.ENTITY.index


# ---------------------------------------------------------------- helpers
def _items(k: int) -> list:
    st = buttons.STATES
    return [{"kind": "thing", "idx": 5, "state": st[1 + k % (len(st) - 1)], "n_available": 1, "n_listing": 1, "cost": 500},
            {"kind": "thing", "idx": 7, "state": "no_money", "n_available": 0, "n_listing": 2, "cost": 2000},
            {"kind": "upgrade", "idx": 3, "state": "locked_prerequisite", "n_available": 0, "n_listing": 1, "cost": 800,
             "missing_tmpl": ["AmericaStrategyCenter"] * (k + 1)}]


def _lines() -> list:
    """One line per decision of syn_obs (frame 100 + 30 i): of its own frame; none (the tag with no line: nothing listed); of its
    frame, with non-ASCII text; another frame's (stale: nothing listed); a long one; an empty list."""
    fr = [100 + 30 * i for i in range(6)]
    mk = lambda f, items, **kw: json.dumps({"frame": f, "money": 5000, "items": items, "mismatch": 0}, **kw)
    return [mk(fr[0], _items(0)), None,
            mk(fr[2], _items(2) + [{"kind": "thing", "idx": 9, "state": "available", "name": "Générateur à fusion"}], ensure_ascii=False),
            mk(fr[3] - 30, _items(3)), mk(fr[4], _items(4) * 20), mk(fr[5], [])]


def _row(tmpl: int, rel: int, x: float) -> np.ndarray:
    r = np.zeros(S.ENTITY_FLOATS, np.float32)
    r[[E("template"), E("relation"), E("x"), E("y"), E("built"), E("hp")]] = [tmpl, rel, x, 0.5, 1, 1]
    return r


def syn_obs(i: int, line) -> B.Observation:
    """Decision i of a synthetic e1x game with every field set; 2 + i entity rows, so the delta runs over prefixes of other lengths."""
    rng = np.random.default_rng(i)
    n = 2 + i
    q = np.zeros((S.MAX_QUEUE, S.QUEUE_FIELDS), np.float32)
    q[0] = [1, 10, 1, 0.5]
    return B.Observation(
        header={"frame": 100 + 30 * i, "n_entities": n, "reserved1": S.BTN_TAG, "illegal": 0, "sent": i},
        entities=np.stack([_row(10 + j % 3, j % 3, (j + 1) / (n + 1)) for j in range(n)]), ids=np.arange(101, 101 + n, dtype=np.uint32),
        planes=rng.integers(0, 4, (S.PLANES, S.GRID, S.GRID), dtype=np.uint8), scalars=rng.standard_normal(S.SCALARS).astype(np.float32),
        order_mask=rng.random(len(S.ORDERS)) < 0.5, unit_mask=np.arange(n) % 2 == 0, buildable=np.array([10, 11], np.int32),
        buildable_by=np.array([0, 0], np.int32), powers=np.full(S.MAX_POWERS, -1, np.float32), sciences=rng.random(S.MAX_SCIENCES) < 0.3,
        own_sciences=np.zeros(S.MAX_SCIENCES, np.uint8), enemy_sciences=np.zeros(S.MAX_SCIENCES, np.uint8),
        upgrades=np.zeros(S.MAX_UPGRADES, np.uint8), enemy_powers=np.full(S.MAX_POWERS, -1, np.float32), queue=q,
        events=np.zeros((S.MAX_EVENTS, S.EVENT_FIELDS), np.float32),
        legal_obj=rng.integers(0, 2 ** 63, n, dtype=np.uint64), legal_tgt=rng.integers(0, 2 ** 63, n, dtype=np.uint64), buttons_line=line,
        pair_rows=np.full(B.PAIR_ACTORS, 0xFFFF, np.uint16), pair_ktype=np.zeros(B.PAIR_KINDS, np.uint8),
        pair_kpow=np.full(B.PAIR_KINDS, -1, np.int16), pair_bits=rng.integers(0, 2 ** 63, (B.PAIR_KINDS, B.PAIR_ACTORS, B.PAIR_WORDS), dtype=np.uint64),
        pwr_ok=np.zeros((2, B.PAIR_ACTORS, 3), np.uint64))


def same(a, b) -> bool:
    """Equal as the replay reads them: None, the same str, the same dict, or arrays of the same dtype, shape and bytes."""
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, (str, dict)) or isinstance(b, (str, dict)):
        return type(a) is type(b) and a == b
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def _rows(objs: list) -> list:
    """objs as online.play writes a game (the rows of g<k>.pkl)."""
    return [{"obs": zlib.compress(pickle.dumps(o, 5), 1), "trace": [], "lp": -0.5 * i, "core": False, "f": o.header["frame"],
             "reward": 0.0} for i, o in enumerate(objs)]


def _blob(objs: list, how: str = "xz", mod=None) -> bytes:
    """The game packed as bot/outbox.py packs it (pack_game on the g<k>.pkl)."""
    with tempfile.TemporaryDirectory() as t:
        p = os.path.join(t, "g1.pkl")
        with open(p, "wb") as f:
            pickle.dump(_rows(objs), f, 5)
        return (mod or pack).pack_game(p, how)


def round_trip(objs: list, how: str = "xz") -> list:
    """pack_game, then unpack_game as bot/transport.py runs it before record_rows; the rows' other keys come back as they were."""
    back = pack.unpack_game(_blob(objs, how), B.Observation)
    meta = lambda rows: [{k: v for k, v in r.items() if k != "obs"} for r in rows]
    assert meta(back) == meta(_rows(objs))
    return [pickle.loads(zlib.decompress(r["obs"])) for r in back]


def _old_pack():
    """bot/pack.py from before 4 Nov, imported under another name; None when git does not have it."""
    try:
        src = subprocess.run(["git", "-C", ROOT, "cat-file", "blob", OLD_PACK], capture_output=True, check=True).stdout.decode("utf-8")
    except (OSError, subprocess.CalledProcessError):
        return None
    d = tempfile.mkdtemp(prefix="pack_before_")
    p = os.path.join(d, "pack_before.py")
    with open(p, "w", encoding="utf-8", newline="") as f:
        f.write(src)
    spec = importlib.util.spec_from_file_location("pack_before", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- (a) the class: no Observation field is dropped
def test_every_observation_field_is_packed():
    lost = [f for f in FIELDS if f != "header" and f not in pack.KEEP]
    assert not lost, (f"pack.KEEP drops Observation field(s) {lost}: the learner replays Policy._act on what the pack keeps, so a "
                      "dropped field is None on every tape (until 4 Nov buttons_line: every btn-model tape read all-'absent' buttons)")
    assert set(pack.KEEP) <= set(FIELDS) and len(set(pack.KEEP)) == len(pack.KEEP)


# ---------------------------------------------------------------- (b) a synthetic game: lossless, the button input as play's
def test_round_trip_keeps_every_field_and_the_buttons():
    objs = [syn_obs(i, ln) for i, ln in enumerate(_lines())]
    play = [I.observation_batch(o, I.T, 0.0, "cpu", btn=(NT, NU)) for o in objs]
    lit = [bool(b["btn"].any()) for b in play]
    assert lit == [True, False, True, False, True, False], lit       # own frame: codes; none, stale, empty: nothing listed
    saved = pack.DELTA, pack.SHUF
    try:
        for how in ("xz", "z9"):
            for delta in (False, True):
                for shuf in (False, True):
                    pack.DELTA, pack.SHUF = delta, shuf
                    for i, (o, r) in enumerate(zip(objs, round_trip(objs, how))):
                        bad = [f for f in FIELDS if not same(getattr(o, f), getattr(r, f))]
                        assert not bad, (how, delta, shuf, i, bad)
                        b = I.observation_batch(r, I.T, 0.0, "cpu", btn=(NT, NU))
                        assert b.keys() == play[i].keys() and all(torch.equal(b[k], play[i][k]) for k in b), (how, delta, shuf, i)
    finally:
        pack.DELTA, pack.SHUF = saved


# ---------------------------------------------------------------- (c) a real game's lines: the tape's codes are training's
def test_real_e1x_lines_survive_the_pack():
    f = os.path.join(X_E1X, GAME + ".npz")
    side = f[:-4] + ".buttons.jsonl.gz"
    if not (os.path.isfile(f) and os.path.isfile(side)):
        print("  (skipped: no e1x data)")
        return
    d = np.load(f)
    lines = {}
    with gzip.open(side, "rt", encoding="utf-8") as fh:
        for ln in fh:
            if ln.strip():
                lines[buttons.parse_line(ln)[0]] = ln.rstrip("\r\n")      # a frame's last line wins, as buttons.load reads it
    train = I.file_button_codes(d, f, NT, NU)
    none = dict.fromkeys(FIELDS)
    objs = [B.Observation(**{**none, "header": {"frame": int(fr), "reserved1": S.BTN_TAG}, "buttons_line": lines.get(int(fr))})
            for fr in d["frame"].astype(np.int64)]
    had = sum(o.buttons_line is not None for o in objs)
    assert had > 0 and (train > 0).any()
    saved = pack.DELTA
    try:
        for delta in (False, True):
            pack.DELTA = delta
            for i, (o, r) in enumerate(zip(objs, round_trip(objs))):
                assert same(r.buttons_line, o.buttons_line), (delta, i)
                assert np.array_equal(I.live_button_codes(r, NT, NU), train[i]), (delta, i)
    finally:
        pack.DELTA = saved
    print(f"  {GAME}: {len(objs)} decisions, {had} with a line of their frame; after pack_game / unpack_game the codes equal "
          f"training's on all; codes > 0 per decision: mean {float((train > 0).sum(1).mean()):.1f}")


# ---------------------------------------------------------------- (d) files and readers from before
def test_files_from_before_read_and_readers_from_before_fail():
    objs = [syn_obs(i, ln) for i, ln in enumerate(_lines())]
    keep = pack.KEEP
    try:
        pack.KEEP = [k for k in keep if k != "buttons_line"]        # what a host packed before 4 Nov
        back = round_trip(objs)
    finally:
        pack.KEEP = keep
    for i, (o, r) in enumerate(zip(objs, back)):
        assert r.buttons_line is None and all(same(getattr(o, f), getattr(r, f)) for f in FIELDS if f != "buttons_line"), i
    try:
        np.dtype(pack.STR)
    except TypeError:
        pass
    else:
        raise AssertionError(f"np.dtype({pack.STR!r}) is a dtype: a reader from before would read a line as an array")
    old = _old_pack()
    if old is None:
        print(f"  (the reader from before not checked: git cat-file blob {OLD_PACK} failed)")
        return
    assert "buttons_line" not in old.KEEP
    try:
        old.unpack_game(_blob(objs), B.Observation)
    except TypeError:
        pass
    else:
        raise AssertionError("bot/pack.py from before 4 Nov unpacked a file with button lines (it would drop them)")
    gone = [pickle.loads(zlib.decompress(r["obs"])) for r in old.unpack_game(_blob(objs, mod=old), B.Observation)]
    assert all(r.buttons_line is None for r in gone)                 # the bug: its own files carry no line


if __name__ == "__main__":
    for k, fn in list(globals().items()):
        if k.startswith("test_") and callable(fn):
            fn()
            print("ok", k)
