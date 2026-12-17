"""(4 Nov) Every point order stays on the map (docs/TOW_EDGE_4NOV.md sec. 2: aircraft and Chinooks landed off the playable area).
The real UI cannot point outside the map, whose extent is 0..1 in order coordinates (engine mapPoint scales by the terrain
extent). Two layers: the location mask (cells wholly in the click grid's margin are not drawn) and the order itself
(make_order and Order.pack clamp into 0..1).

Run: python -m pytest tests/test_point_in_map.py -q
"""
import os
import struct
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bot import imitate as I  # noqa: E402
from bot import bridge as B  # noqa: E402

G, M = I.LOC_GRID, I.LOC_MARGIN


def test_margin_cells_are_masked():
    ok = I.playable_cells(M).reshape(G, G)
    assert not ok.all() and ok.any()
    for gy in range(G):
        for gx in range(G):
            lo_x, hi_x = gx / G * (1 + 2 * M) - M, (gx + 1) / G * (1 + 2 * M) - M
            lo_y, hi_y = gy / G * (1 + 2 * M) - M, (gy + 1) / G * (1 + 2 * M) - M
            touches = hi_x > 0 and lo_x < 1 and hi_y > 0 and lo_y < 1
            assert ok[gy, gx] == touches
    assert I.playable_cells(0.0).all()          # a model without a margin: every cell is on the map


def test_every_drawable_cell_gives_a_point_on_the_map():
    ok = I.playable_cells(M)
    for cell in range(G * G):
        for sub in (0, I.LOC_SUB * I.LOC_SUB - 1):
            o = I.make_order(I.OT["move"], [0], -1, -1, cell, -1, 0, sub=sub, margin=M)
            assert 0.0 <= o.x <= 1.0 and 0.0 <= o.y <= 1.0
    assert not ok[0] and not ok[G * G - 1]


def test_wire_clamps_any_order():
    for x, y in [(-0.05, 1.05), (1.04, -0.03), (-0.007, 1.03), (0.4, 0.6)]:
        raw = B.Order("move", [0], target_kind="point", x=x, y=y).pack()
        vals = struct.unpack(B.ORDER_FMT, raw)
        px, py = vals[2 + B.S.MAX_UNITS + 2], vals[2 + B.S.MAX_UNITS + 3]
        assert px == np.float32(min(max(x, 0.0), 1.0)) and py == np.float32(min(max(y, 0.0), 1.0))
