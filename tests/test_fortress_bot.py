"""fortress-1011: bot/scripted_fortress.py (pure parts: tables, the defence sequence, never Bombardment, league kwargs)."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bot import league as L  # noqa: E402
from bot import scripted_fortress as F  # noqa: E402
from bot import bridge as B  # noqa: E402


def test_tables_equal_the_learner_side_copy():
    p = os.path.join(os.path.dirname(ROOT), "WarRoom_v7_rlnp", "tools", "league")
    if not os.path.isdir(p):
        return
    sys.path.insert(0, p)
    import ladders as Ld
    assert {k: dict(v) for k, v in F.FT_LEVELS.items()} == Ld.FORT_LEVELS and dict(F.FT_SLOW) == Ld.FORT_SLOW
    assert tuple(F.FT_ORDER) == tuple(Ld.FORT_ORDER)


def test_top_level_sequence_fortress_first():
    b = F.FortressBot(spawn=1, fl_level=7)
    seq = b.sequence()
    assert b.n_pre == 5 and [k for k, _ in seq[:5]].count("pat1") == 1
    assert sum(1 for _, t in seq[:5] if t == F.FIREBASE) == 4 and sum(1 for _, t in seq[:5] if t == F.PATRIOT) == 1
    assert len(seq) == 5 + 10 and b.lv["bombard"] is False and b.lv["counter"] is True
    weak = F.FortressBot(spawn=1, fl_level=1)
    assert [k for k, _ in weak.sequence()[:1]] == ["fb1"] and weak.n_pre == 1 and weak.lv["counter"] is False and weak.slow == 4.0


def test_never_bombardment():
    b = F.FortressBot(spawn=1, fl_level=7)
    assert b.want(1, B.Order("power", [0], power=F.P_BOMBARD)) is False and not b.cands
    assert b.want(1, B.Order("power", [0], power=F.P_BOMBARD + 1)) is True
    assert F.FortressBot(spawn=0, fl_level=3, knobs={"bombard": True}).lv["bombard"] is True    # a knob cannot make the order go out:
    c = F.FortressBot(spawn=0, fl_level=3, knobs={"bombard": True})
    assert c.want(1, B.Order("power", [0], power=F.P_BOMBARD)) is False


def test_league_builds_it():
    m = {"name": "fortress_L7", "path": "scripted:fortress", "level": 7, "strategy": 7, "slow": 0.0}
    k = L.scripted_kwargs(m)
    assert k == {"takeover_model": None, "fl_level": 7, "slow": 0.0}
    mod, cls, kw = L.SCRIPTED_FAMILIES["fortress"]
    assert getattr(__import__(mod, fromlist=[cls]), cls)(spawn=1, **k).fl_level == 7
