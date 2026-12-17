"""(4 Nov) Training labels stay inside the playable extent. Players click into the non-playable border (up to ~400 world units
past the edge on every map; 0.6 of a 500-unit-high map), so the raw replay coordinates fall outside 0..1: that is not a
normalisation bug (same overshoot in world units on every map), but the game sends the units to the nearest playable point and
the bot's orders are clamped likewise, so the label is that point. Guard: no label leaves the extent by more than one click cell.

Run: python -m pytest tests/test_label_in_map.py -q
"""
import glob
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bot import extract as X  # noqa: E402
from bot import imitate as I  # noqa: E402
from warroom.replay import ARG_LOC  # noqa: E402

CELL = (1 + 2 * I.LOC_MARGIN) / I.LOC_GRID          # one click cell, in map fractions
DATA = "C:/WarRoomBot/data/all_maps_v4"


def test_label_clamps_click_past_the_edge():
    w, h = 2000.0, 500.0
    d = {"type": "move", "units": [], "args": [(ARG_LOC, (1000.0, 650.0, 0.0))]}       # 300 units past the top edge
    lab = X.label(d, {}, w, h, {"templates": {}, "upgrades": {}, "powers": {}, "sciences": {}, "template_names": []})
    assert lab["x"] == 0.5 and lab["y"] == 1.0
    d["args"] = [(ARG_LOC, (-7.0, 100.0, 0.0))]
    lab = X.label(d, {}, w, h, {"templates": {}, "upgrades": {}, "powers": {}, "sciences": {}, "template_names": []})
    assert lab["x"] == 0.0 and lab["y"] == 0.2


def test_clamp_points_keeps_no_point_mark():
    v = I.clamp_points(np.array([-1.0, -0.007, 0.4, 1.03, 1.6]))
    assert v.tolist() == [-1.0, 0.0, np.float32(0.4), 1.0, 1.0]


def test_dataset_labels_inside_extent():
    """The arrays Data trains on, for the files of the extraction that held the largest overshoots."""
    files = [f for f in (os.path.join(DATA, n) for n in ("4111402_1.npz", "4192020_1.npz", "3590220_1.npz", "3902162_0.npz")) if os.path.isfile(f)]
    if not files:
        import pytest
        pytest.skip("extraction not present")
    for f in files:
        raw = np.load(f)
        p = I._file_parts(f, False, False, False)
        parts = p[0] if isinstance(p, tuple) else p
        for k in ("x", "y"):
            v = np.asarray(parts[k])
            v = v[v > -0.5]
            assert len(v) and v.min() >= -CELL and v.max() <= 1 + CELL, (f, k, v.min(), v.max())
        assert max(raw["y"].max(), raw["x"].max()) > 1 + CELL          # the file does hold a click past the edge (the guard is real)
