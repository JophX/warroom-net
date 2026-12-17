"""Every res.jsonl consumer reads the `adjudicated` field the same way (bot/adj_rows.py): a stalemate row is a time-out, a decided row is its result."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bot import adj_rows as R  # noqa: E402
from bot import refusal_count as RC  # noqa: E402
from bot import sprt  # noqa: E402
from bot import v7_gate as V  # noqa: E402

BASE = {"level": "hard_nocheat+oil", "sent": 100, "exit_code": 0}
WIN = dict(BASE, game=0, won=True, length_s=900.0, adjudicated=None, adj_t=None, adj_p=None)
LOSS = dict(BASE, game=1, won=False, length_s=1300.0, adjudicated=None, stats={"defeated": True})
CAP = dict(BASE, game=2, won=None, length_s=2400.0, adjudicated=None)
DEC_W = dict(BASE, game=3, won=True, length_s=1000.0, adjudicated="decided", adj_t=1000.0, adj_p=0.98)
DEC_L = dict(BASE, game=4, won=False, length_s=1200.0, adjudicated="decided", adj_t=1200.0, adj_p=0.004)
STALE = dict(BASE, game=5, won=None, length_s=1500.0, adjudicated="stalemate", adj_t=1500.0, adj_p=None)
NEVER = dict(BASE, game=6, won=None, length_s=None, sent=0, adjudicated=None)
OLD = {"game": 7, "won": True, "length_s": 800.0, "level": "hard", "sent": 5}       # a row from before adjudication: no field at all


def test_result_and_timeout():
    assert [R.result(r) for r in (WIN, LOSS, CAP, DEC_W, DEC_L, STALE, NEVER, OLD)] == ["win", "loss", "timeout", "win", "loss", "timeout", "none", "win"]
    assert [R.is_timeout(r) for r in (CAP, STALE, DEC_L, DEC_W, NEVER)] == [True, True, False, False, False]
    assert R.is_no_game(NEVER) and not R.is_no_game(STALE)
    assert R.is_decided_loss(DEC_L) and R.is_decided_loss(LOSS) and not R.is_decided_loss(STALE) and not R.is_decided_loss(DEC_W)


def test_score_matches_the_result():
    assert [RC.score(r) for r in (DEC_W, DEC_L, STALE, CAP, WIN)] == [1.0, -1.0, -1.0, -1.0, 1.0]


def test_expected_replay_end():
    assert R.expected_end_s(DEC_W) == 1000.0 and R.expected_end_s(STALE) == 1500.0 and R.expected_end_s(WIN) == 900.0 and R.expected_end_s(CAP) == 2400.0
    assert R.expected_end_s(OLD) == 800.0


def test_rung_tally_counts_stalemate_as_timeout_and_decided_as_result():
    rows = [dict(r, game=i) for i, r in enumerate((WIN, DEC_W, DEC_L, STALE, CAP, LOSS))]
    out = V.ladder_items({"easy": rows, "medium_nocheat+oil": [], "hard_nocheat+oil": []}, 6)
    e = out["win_easy"]
    assert e["wins"] == 2 and e["timeouts"] == 2 and e["n"] == 6 and "2 decided / 1 stalemate" in e["why"]
    assert out["timeouts"]["timeouts"] == 2


def test_sprt_counts_adjudicated_rows_as_normal_results():
    s1, s2 = sprt.Sprt(0.5), sprt.Sprt(0.5)
    for r in (DEC_W, DEC_L, STALE, DEC_W, DEC_L, STALE) * 4:
        s1.add(r.get("won"))
    for r in (WIN, LOSS, CAP, WIN, LOSS, CAP) * 4:       # the same results without the adjudicated field
        s2.add(r.get("won"))
    assert (s1.n, s1.wins if hasattr(s1, "wins") else None) == (s2.n, s2.wins if hasattr(s2, "wins") else None) and s1.llr == s2.llr


def test_tally_and_failed_row_rules_leave_adjudicated_rows_alone():
    t = R.tally([WIN, DEC_W, DEC_L, STALE, CAP, NEVER])
    assert t == {"n": 6, "wins": 2, "losses": 1, "timeouts": 2, "no_game": 1, "decided": 2, "stalemate": 1}
    assert not any(V.row_failed(r) for r in (DEC_W, DEC_L, STALE))        # killed at >= 300 s with orders sent: a played game


def test_adjudication_default_on_in_the_gate_and_off_with_the_flag():
    assert V.with_adjudication("", False) == "--adjudicate --adjudicate-audit 0.1"
    assert V.with_adjudication("--top-p 0.9", False) == "--top-p 0.9 --adjudicate --adjudicate-audit 0.1"
    assert V.with_adjudication("--adjudicate --adjudicate-audit 0.2", False) == "--adjudicate --adjudicate-audit 0.2"
    assert V.with_adjudication("--top-p 0.9 --adjudicate --adjudicate-audit 0.1", True) == "--top-p 0.9"
    assert V.with_adjudication("--top-p 0.9", True) == "--top-p 0.9"
    assert V.with_adjudication("--top-p 0.9", False, fresh=False) == "--top-p 0.9"        # a tag that began without keeps playing without


def test_adjudicated_rows_have_no_replay_so_bats_skip_them():
    from bot import v7_gate as V
    rows = [dict(game=1, won=True, length_s=360.0, adjudicated="decided"),
            dict(game=2, won=None, length_s=900.0, adjudicated="stalemate"),
            dict(game=3, won=True, length_s=500.0, adjudicated=None),
            dict(game=4, won=None, length_s=2400.0, adjudicated=None)]
    assert {r["game"] for r in V.pick_for_bats(rows)} == {3, 4}
