"""(13 Nov) A league game (two bots) that --adjudicate-league 1 calls must END as a scored loss, not leave eval_games.one() as an exception.

Before the fix, one()'s two-seat branch caught only Resign. Adjudicated escaped, rl_actor recorded the game as an error (won None, reward
None, a cut segment with reward 0), and 368 league losses on 12 Nov 22:25-02:10 gave the learner no -1. The canary on 13 Nov 13:52 failed
on the same path. These tests run one() with the engine faked out: a fake process, two_seats raising, the ladder reader returning nothing."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from bot import eval_games as EG  # noqa: E402


class FakeProc:
    returncode = 0

    def poll(self):
        return 0

    def wait(self, timeout=None):
        return 0

    def kill(self):
        pass


def _fake_engine(monkeypatch, raise_in_two_seats):
    monkeypatch.setattr(EG.B, "start_trainer", lambda drill, path, tag, extra_env=None, exe=None: (FakeProc(), ["seat0", "seat1"]))
    monkeypatch.setattr(EG.B, "reap_explorers", lambda proc: None)
    monkeypatch.setattr(EG.B, "supports_quit", lambda exe: False)
    monkeypatch.setattr(EG.ladder, "result", lambda session, keep_you=False: {})
    monkeypatch.setattr(EG.ADJ, "stats_from_samples", lambda path: {})

    def two_seats(envs, policies, proc):
        raise raise_in_two_seats
    monkeypatch.setattr(EG, "two_seats", two_seats)


def test_league_adjudicated_loss_is_a_scored_loss(monkeypatch, tmp_path):
    _fake_engine(monkeypatch, EG.Adjudicated(840.0, "decided", False, 0.0154))
    r = EG.one({"session": str(tmp_path / "s")}, str(tmp_path), "t", policy=lambda o: [], policy2=lambda o: [])
    assert r["won"] is False
    assert r["adjudicated"] == "decided" and r["adj_t"] == 840.0 and r["length_s"] == 840.0
    assert r["resigned"] is None


def test_league_adjudicated_stalemate_is_a_time_out(monkeypatch, tmp_path):
    _fake_engine(monkeypatch, EG.Adjudicated(2400.0, "stalemate", None, 0.5))
    r = EG.one({"session": str(tmp_path / "s")}, str(tmp_path), "t", policy=lambda o: [], policy2=lambda o: [])
    assert r["won"] is None and r["adjudicated"] == "stalemate"


def test_league_resign_still_scores_a_loss(monkeypatch, tmp_path):
    _fake_engine(monkeypatch, EG.Resign(600.0, "broke_no_army"))
    r = EG.one({"session": str(tmp_path / "s")}, str(tmp_path), "t", policy=lambda o: [], policy2=lambda o: [])
    assert r["won"] is False and r["resigned"] == 600.0 and r["adjudicated"] is None
