"""(4 Nov) bot/gpu_learner.GpuLearner.tape refuses a cfg-btn model's tape built from a .wrp without buttons_line.

Before b56dab0 pack.KEEP lacked buttons_line: a host-packed .wrp shipped none, the header kept BTN_TAG, and every decision of a
btn-model tape read all-"absent" buttons. The tapes here carry what Stub.encode records ("btn" of imitate.observation_batch, the
net's input) for games packed with the KEEP from before (no line) and with b56dab0's (lines):
(a) btn model, packed without buttons_line: tape() raises ButtonlessTape (without the guard it returns the tapes: the test fails).
(b) btn model, packed with buttons_line: tape() returns the tapes.
(c) a model without the button input (cfg btn 0, the tapes have no "btn"): tape() returns them, as before.
(d) a real e1x game's sidecar lines (skipped without the data): with the lines it passes, without them it is refused.

    python tests/test_btn_tape_guard.py      (or: python -m pytest tests/test_btn_tape_guard.py)
"""
from __future__ import annotations

import gzip
import os
import sys
import tempfile
import types
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
from bot import bridge as B  # noqa: E402
from bot import buttons  # noqa: E402
from bot import gpu_learner as G  # noqa: E402
from bot import imitate as I  # noqa: E402
from bot import obs_spec as S  # noqa: E402
from bot import pack  # noqa: E402
import test_pack_buttons as TP  # noqa: E402

NT, NU = I.vocab_sizes()
BTN = len(buttons.STATES)


def _packed(objs: list, with_line: bool) -> list:
    """objs through pack_game / unpack_game, with b56dab0's KEEP or the KEEP from before (no buttons_line)."""
    keep = pack.KEEP
    try:
        if not with_line:
            pack.KEEP = [k for k in keep if k != "buttons_line"]
        return TP.round_trip(objs)
    finally:
        pack.KEEP = keep


def _tape(path: str, objs: list, btn: bool) -> dict:
    """A tape as record_rows leaves it, per decision the encoder input Stub.encode records (only "btn" matters here)."""
    decs = []
    for o in objs:
        b = I.observation_batch(o, I.T, 0.0, "cpu", btn=(NT, NU) if btn else None)
        enc = {k: v[0].numpy().copy() for k, v in b.items() if k in ("btn", "valid")}
        decs.append({"enc": enc, "calls": [], "subs": [], "samples": [], "units": None, "angles": [], "masses": []})
    return {"path": path, "decs": decs, "played": np.zeros(len(decs)), "reward": np.zeros(len(decs)), "init": None,
            "f": np.array([o.header["frame"] for o in objs], np.int64), "rows": len(objs), "rec_s": 0.0}


def _learner(tapes: list, btn: int, run: str) -> G.GpuLearner:
    """A GpuLearner with its tapes in hand (no net, no GPU): tape() takes them, builds none."""
    gl = object.__new__(G.GpuLearner)
    gl.a = types.SimpleNamespace(run=run, iters=1, cmd="train", model="unused.pt", remote=None)
    gl.cfg = {"btn": btn}
    gl.tapes = {t["path"]: t for t in tapes}
    gl.times, gl.procs, gl.pol_args, gl.it_now = Counter(), 1, {}, 0
    return gl


def _refused(objs_by_game: dict, btn: int, with_line: bool) -> bool:
    tapes = [_tape(p, _packed(objs, with_line), bool(btn)) for p, objs in objs_by_game.items()]
    with tempfile.TemporaryDirectory() as run:
        gl = _learner(tapes, btn, run)
        try:
            got = gl.tape(list(objs_by_game))
        except G.ButtonlessTape as e:
            assert "buttons_line" in str(e), e
            return True
    assert [t["path"] for t in got] == list(objs_by_game)
    return False


def _games() -> dict:
    return {f"g{k}.pkl": [TP.syn_obs(i, ln) for i, ln in enumerate(TP._lines())] for k in range(2)}


def test_a_btn_model_without_line_refused():
    assert _refused(_games(), BTN, with_line=False), "a btn model learned from tapes whose .wrp had no buttons_line"


def test_b_btn_model_with_line_scores():
    assert not _refused(_games(), BTN, with_line=True)


def test_c_pre_btn_model_scores():
    assert not _refused(_games(), 0, with_line=False)
    assert not _refused(_games(), 0, with_line=True)


def test_d_real_e1x_game():
    f = os.path.join(TP.X_E1X, TP.GAME + ".npz")
    side = f[:-4] + ".buttons.jsonl.gz"
    if not (os.path.isfile(f) and os.path.isfile(side)):
        print("  (skipped: no e1x data)")
        return
    lines = {}
    with gzip.open(side, "rt", encoding="utf-8") as fh:
        for ln in fh:
            if ln.strip():
                lines[buttons.parse_line(ln)[0]] = ln.rstrip("\r\n")
    none = dict.fromkeys(TP.FIELDS)
    frames = np.load(f)["frame"].astype(np.int64)
    objs = [B.Observation(**{**none, "header": {"frame": int(fr), "reserved1": S.BTN_TAG}, "buttons_line": lines.get(int(fr))})
            for fr in frames]
    # observation_batch needs the arrays: give each decision the synthetic game's, keeping the real header and line
    filler = TP.syn_obs(0, None)
    objs = [B.Observation(**{**{k: getattr(filler, k) for k in TP.FIELDS}, "header": {**filler.header, **o.header},
                             "buttons_line": o.buttons_line}) for o in objs]
    game = {"real.pkl": objs}
    assert not _refused(game, BTN, with_line=True)
    assert _refused(game, BTN, with_line=False)
    print(f"  {TP.GAME}: {len(objs)} decisions; with the lines kept, scored; packed without them, refused")


if __name__ == "__main__":
    for k, fn in list(globals().items()):
        if k.startswith("test_") and callable(fn):
            fn()
            print("ok", k)
