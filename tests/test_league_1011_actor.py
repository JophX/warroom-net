"""league-1011 (actor side): jitter determinism and range, the jitter in the league row, the destructor camp push."""
import importlib
import json
import os

import bot.scripted_opus as O
from bot import league as LG
from bot.scripted_destructor import CAMP_PUSH_N, CAMP_PUSH_S, DestructorBot


def test_jitter_is_seeded_and_in_range():
    a, b, c = O.OpusBot(spawn=1, seed=5), O.OpusBot(spawn=1, seed=5), O.OpusBot(spawn=1, seed=6)
    assert a.jit("x", 10.0) == b.jit("x", 10.0) != c.jit("x", 10.0)
    for s in range(200):
        v = O.OpusBot(spawn=0, seed=s).jit("x", 100.0)
        assert 100 * (1 - O.JITTER) - 0.01 <= v <= 100 * (1 + O.JITTER) + 0.01


def test_vary30_flag(monkeypatch):
    monkeypatch.setenv("WARROOM_SCRIPT_VARY30", "1")
    try:
        assert importlib.reload(O).JITTER == 0.30
    finally:
        monkeypatch.delenv("WARROOM_SCRIPT_VARY30")
        assert importlib.reload(O).JITTER == 0.25


def test_row_records_jit_only_when_given(tmp_path):
    LG.record(str(tmp_path), "h", "m", True, 1)
    LG.record(str(tmp_path), "h", "m", True, 2, jit={"fort_wait_s": 301.2})
    rows = [json.loads(x) for x in open(tmp_path / "league" / "results_h.jsonl")]
    assert "jit" not in rows[0] and rows[1]["jit"] == {"fort_wait_s": 301.2}


class _W:
    def __init__(self, t):
        self.t = t


def test_destructor_camp_push():
    b = DestructorBot(spawn=1, seed=3)
    b.ahead_fighters = lambda w, rel: list(range(CAMP_PUSH_N))
    assert not b.push_now(_W(9999.0))                 # not camping
    b.camping, b.camp_t, b.ahead_now = True, 1000.0, False
    assert not b.push_now(_W(1000.0 + 0.7 * CAMP_PUSH_S))   # within the smallest jittered wait
    assert b.push_now(_W(1000.0 + 1.3 * CAMP_PUSH_S))
    b.ahead_fighters = lambda w, rel: [1, 2]
    assert not b.push_now(_W(1e6))                    # too few fighters
    b.ahead_now = True
    assert b.push_now(_W(0.0))
