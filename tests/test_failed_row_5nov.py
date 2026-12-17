"""A game that never played must not be recorded as a loss (5 Nov: hosta v7_s3w_last hard game 57 had length_s 0, sent 0, won None, exit_code 0,
and counted toward the 60 games as a non-win). refusal_count plays such a game once more and flags it failed if it fails again; the gate's
row reader drops a failed row when a rerun played, refuses (listing it) when none did, and a resume does not count it as done."""
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bot import refusal_count as RC  # noqa: E402
from bot import v7_gate as V  # noqa: E402

GOOD = {"game": 3, "level": "hard_nocheat+oil", "length_s": 900.0, "sent": 120, "won": True, "exit_code": 0}
DEAD = {"game": 57, "level": "hard_nocheat+oil", "length_s": None, "sent": 0, "won": None, "exit_code": 0, "frames": 0}


def test_rules_agree():
    for r in (GOOD, DEAD, dict(GOOD, length_s=59.9), dict(GOOD, sent=0), dict(GOOD, length_s=2400.0, won=None), dict(GOOD, length_s=60.0)):
        assert bool(RC.failed_why(r)) == V.row_failed(r), r


def test_retry_once_then_failed(monkeypatch):
    calls = []
    seq = [dict(DEAD), dict(GOOD, game=57)]
    monkeypatch.setattr(RC, "_game_once", lambda job: calls.append(job) or seq[len(calls) - 1])
    assert not RC.game(("job",)).get("failed") and len(calls) == 2           # the second try played
    calls.clear()
    seq[:] = [dict(DEAD), dict(DEAD)]
    r = RC.game(("job",))
    assert r["failed"] and "sent 0" in r["failed_why"] or "length_s" in r["failed_why"]
    assert len(calls) == 2                                                    # retried once, not again
    calls.clear()
    seq[:] = [dict(GOOD)]
    assert not RC.game(("job",)).get("failed") and len(calls) == 1            # a game that played is not played twice


def write(p, rows):
    with open(p, "w") as f:
        f.write("".join(json.dumps(r) + "\n" for r in rows))


def test_read_rows_refuses_unreplaced_failed_row(tmp_path):
    p = str(tmp_path / "res.jsonl")
    write(p, [GOOD, DEAD])
    with pytest.raises(SystemExit) as e:
        V.read_rows(p)
    assert "game 57" in str(e.value) and "never played" in str(e.value)


def test_read_rows_takes_the_rerun(tmp_path):
    p = str(tmp_path / "res.jsonl")
    write(p, [GOOD, DEAD, dict(GOOD, game=57)])
    assert sorted(r["game"] for r in V.read_rows(p)) == [3, 57]


def test_resume_does_not_count_failed_as_done(monkeypatch):
    monkeypatch.setattr(V, "ssh", lambda *a, **k: "\n".join(json.dumps(r) for r in (GOOD, DEAD)))
    assert V.done_games("hosta", "t", "hard_nocheat+oil") == {3}
