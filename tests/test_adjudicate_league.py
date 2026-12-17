"""(12 Nov 2026, adj-league-1212) The league adjudicator: off by default (the live actors are unchanged), mode 2 audits only, mode 1 acts,
the shipped league model and settings load and are conservative."""
import json
import os
import re
import types

import pytest

from bot import adjudicate as A

from tests.test_adjudicate import Scripted, first_hit, frozen


def ns(**kw):
    return types.SimpleNamespace(**kw)


def test_mode_0_builds_nothing_and_missing_attr_is_off():
    assert A.from_args_league(ns(), 3, "league", 0) is None
    assert A.from_args_league(ns(adjudicate_league=0), 3, "league", 0) is None


def test_default_is_off_in_the_runner_and_online_guard():
    src = open("bot/rl_actor.py", encoding="utf-8").read()
    assert re.search(r'"--adjudicate-league", type=int, default=0', src)
    on = open("bot/online.py", encoding="utf-8").read()
    assert 'int(getattr(a, "adjudicate_league", 0) or 0)' in on          # absent or 0: a league game gets adjud None, as before
    assert "adjud is None and league_opp is not None and int(getattr(a" in on


def test_league_files_load_and_are_valid():
    p = A.Predictor(os.path.join(A.HERE, "adjudicate_model_league.json"))
    assert len(p.w) == len(p.mean) == len(p.std) == len(A.feature_names(p.vocab))
    st = json.load(open(os.path.join(A.HERE, "adjudicate_settings_league.json"), encoding="utf-8"))
    assert st["p_lo"] <= 0.05 and st["W"] >= 180 and st["t_min"] >= 300         # a loss is called only on a long, very low, sustained p
    assert st.get("stalemate_min", 0) >= 10                                      # and a stalemate only after 10+ dead minutes


def test_mode_2_is_audit_only_and_keeps_the_call(monkeypatch, tmp_path):
    monkeypatch.setattr(A, "Predictor", lambda path=None: Scripted(lambda t: 0.001))
    adj = A.from_args_league(ns(adjudicate_audit=0.0), 5, "league", 2)
    assert adj.audit is True
    tr = frozen(30)
    assert all(adj.check(tr[:k]) is None for k in range(1, len(tr) + 1))         # never ends the game
    assert adj.would is not None and adj.would["kind"] == "decided" and adj.would["won"] is False


def test_mode_1_acts_except_on_the_audit_share(monkeypatch):
    monkeypatch.setattr(A, "Predictor", lambda path=None: Scripted(lambda t: 0.001))
    tr = frozen(30)
    a = ns(adjudicate_audit=0.0)
    adj = A.from_args_league(a, 5, "league", 1)
    assert adj.audit is False and adj.wins is False
    h = first_hit(adj, tr)
    assert h is not None and h["won"] is False
    a = ns(adjudicate_audit=1.0)
    assert A.from_args_league(a, 5, "league", 1).audit is True                   # the audit share still plays to the end


def test_league_win_is_never_adjudicated(monkeypatch):
    monkeypatch.setattr(A, "Predictor", lambda path=None: Scripted(lambda t: 0.9999))
    adj = A.from_args_league(ns(adjudicate_audit=0.0), 5, "league", 1)
    h = first_hit(adj, frozen(30))
    assert h is None or h["won"] is not True


def test_missing_league_model_is_loud(tmp_path):
    with pytest.raises(OSError):
        A.from_args_league(ns(adjudicate_audit=0.0, adjudicate_league_model=str(tmp_path / "none.json")), 1, "league", 1)


def test_override_paths_are_used(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "Predictor", lambda path=None: Scripted(lambda t: 0.5))
    sj = tmp_path / "s.json"
    sj.write_text(json.dumps({"p_lo": 0.002, "t_min": 600, "W": 300}), encoding="utf-8")
    adj = A.from_args_league(ns(adjudicate_audit=0.0, adjudicate_league_settings=str(sj)), 1, "league", 1)
    assert (adj.p_lo, adj.t_min, adj.W) == (0.002, 600, 300)
