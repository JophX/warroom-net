"""bot/adjudicate.py on synthetic traces: the decided rule, the stalemate rule, audit games, flag off."""
import types

from bot import adjudicate as A


def side(t, cash=1000, spent=0, units=5, structs=((206, 2),), utypes=((217, 5),), name="x"):
    return {"t": t, "cash": cash, "spent": spent, "buildings": sum(n for _, n in structs), "units": units, "unit_types": [list(u) for u in utypes],
            "structures": [list(s) for s in structs], "upgrades": [], "power_made": 5, "power_used": 0, "name": name}


def frozen(minutes, income=None):
    """Nothing happens; income (per 30 s sample) may be a function of the sample index."""
    tr, earned = [], 0
    for k in range(int(minutes * 2) + 1):
        earned += income(k) if income else 100
        tr.append((k * 30.0, side(k * 30.0, cash=earned, name="own"), side(k * 30.0, cash=earned, name="foe")))
    return tr


class Scripted:
    """A predictor that returns f(t)."""
    def __init__(self, f):
        self.f = f

    def p(self, trace, i=-1, level="hard"):
        return self.f(trace[i][0])


def first_hit(adj, tr):
    for k in range(1, len(tr) + 1):
        h = adj.check(tr[:k])
        if h:
            return h
    return None


def test_decided_sustained_window_and_tmin():
    adj = A.Adjudicator(Scripted(lambda t: 0.995), wins=True, win_p_hi=0.99, win_t_min=600, win_W=180, t_min=99999)
    h = first_hit(adj, frozen(30))
    assert h["kind"] == "decided" and h["won"] is True and h["t"] == 600      # t_min binds (the 180 s window is full long before)
    adj = A.Adjudicator(Scripted(lambda t: 0.995 if t >= 500 else 0.5), wins=True, win_p_hi=0.98, win_t_min=0, win_W=180)
    assert first_hit(adj, frozen(30))["t"] == 690


def test_decided_interrupted_window_resets_and_loss_side():
    f = lambda t: 0.5 if 700 <= t < 730 else 0.995      # one dip
    h = first_hit(A.Adjudicator(Scripted(f), wins=True, win_t_min=0, win_W=120), frozen(30))
    assert h["t"] == 120 or h["t"] < 700               # fires before the dip
    f = lambda t: 0.5 if t < 900 else 0.002
    h = first_hit(A.Adjudicator(Scripted(f), t_min=0, W=120), frozen(30))
    assert h["won"] is False and h["t"] == 1020
    f = lambda t: 0.995 if (t // 30) % 4 else 0.5      # never W long
    assert first_hit(A.Adjudicator(Scripted(f), wins=True, win_t_min=0, win_W=120, t_min=0, W=120), frozen(30)) is None


def test_decided_uses_only_state_not_a_cap():
    adj = A.Adjudicator(Scripted(lambda t: 0.995 if t > 4000 else 0.5), wins=True, win_p_hi=0.98, win_t_min=0, win_W=120)
    assert first_hit(adj, frozen(120))["t"] == 4140                            # a 2 h game: no cap anywhere


def test_stalemate_fires_and_is_a_time_out():
    adj = A.Adjudicator(None, stalemate_min=5)
    h = first_hit(adj, frozen(60))
    assert h["kind"] == "stalemate" and h["won"] is None and h["t"] == 300


def test_stalemate_broken_by_loss_new_structure_or_income():
    base = first_hit(A.Adjudicator(None, stalemate_min=5), frozen(20))
    assert base["t"] == 300
    tr = frozen(20)
    for k in range(4, len(tr)):
        tr[k][1]["unit_types"] = [[217, 4]]                                    # a unit lost at 120 s
    h = first_hit(A.Adjudicator(None, stalemate_min=5), tr)
    assert h is None or h["t"] >= 420
    tr = frozen(20)
    for k in range(4, len(tr)):
        tr[k][2]["structures"] = [[206, 3]]                                    # the foe builds at 120 s
    h = first_hit(A.Adjudicator(None, stalemate_min=5), tr)
    assert h is None or h["t"] >= 420


def test_stalemate_income_wobble_needs_the_second_tier():
    wob = lambda k: 400 if (k // 5) % 2 else 40                              # income jumps 10x every 2.5 min
    tr = frozen(40, income=wob)
    assert first_hit(A.Adjudicator(None, stalemate_min=5), tr) is None
    h = first_hit(A.Adjudicator(None, stalemate_min=5, stalemate_hard_min=10), tr)
    assert h["kind"] == "stalemate" and h["t"] == 600                         # nothing lost, nothing built: it terminates anyway


def test_dead_needs_a_full_window():
    tr = frozen(10)
    assert not A.dead(tr, 4, 5) and A.dead(tr, 10, 5)


def test_audit_games_are_never_adjudicated():
    adj = A.Adjudicator(Scripted(lambda t: 0.001), t_min=0, W=60, stalemate_min=3, audit=True)
    tr = frozen(30)
    assert all(adj.check(tr[:k]) is None for k in range(1, len(tr) + 1))
    assert adj.would is not None and adj.would["kind"] == "decided"           # but what it would have done is kept, to measure the error
    n = sum(A.is_audit(g, 0.1) for g in range(2000))
    assert 140 < n < 260
    assert A.is_audit(7, 0.1) == A.is_audit(7, 0.1) and not any(A.is_audit(g, 0.0) for g in range(100))


def test_flag_off_builds_nothing():
    assert A.from_args(types.SimpleNamespace(adjudicate=False), 3, "hard") is None
    assert A.from_args(types.SimpleNamespace(), 3, "hard") is None


def test_default_flag_is_off_in_the_runner():
    import re
    src = open("bot/refusal_count.py", encoding="utf-8").read()
    assert re.search(r'"--adjudicate", action="store_true", default=False', src)


def test_predictor_importable_and_bounded_beyond_the_data():
    P = A.Predictor()
    tr = frozen(80)
    ps = [P.p(tr, i, "hard_nocheat+oil") for i in range(len(tr))]
    assert all(0 <= p <= 1 for p in ps)
    assert abs(ps[-1] - ps[len(tr) - 1]) == 0
    # the time terms are clamped at 40 min: a 2 h and a 40 min game with the same state give the same time features
    a, b = A.features(tr, 80, P.vocab, "hard"), A.features(tr, 160, P.vocab, "hard")
    assert a[-5:] == b[-5:]


def test_wins_are_never_adjudicated_by_default_but_the_strict_win_rule_is_measured():
    sc = Scripted(lambda t: 0.999)
    adj = A.Adjudicator(sc, win_t_min=0, win_W=60, t_min=0, W=60)                       # default: wins off
    assert first_hit(adj, frozen(30)) is None
    assert adj.would_win is not None and adj.would_win["won"] is True and adj.would_win["t"] == 60     # measured, not acted on
    adj = A.Adjudicator(sc, wins=True, win_t_min=0, win_W=60, t_min=0, W=60)
    h = first_hit(adj, frozen(30))
    assert h["won"] is True and h["t"] == 60
    # a loss is still called with wins off
    h = first_hit(A.Adjudicator(Scripted(lambda t: 0.001), t_min=0, W=60), frozen(30))
    assert h["won"] is False


def test_default_settings_keep_wins_off_and_strict():
    import json
    st = json.load(open("bot/adjudicate_settings.json"))
    assert st["win_p_hi"] >= 0.98 and st["win_W"] >= 240 and "wins" not in st
    src = open("bot/refusal_count.py", encoding="utf-8").read()
    assert '"--adjudicate-wins", action="store_true", default=False' in src


def test_hold_is_honoured_240():
    """(5 Nov, ADJUDICATION_AUDIT.md) the default hold is 240 s: p below 0.01 for 210 s must not fire, for 240 s or more must."""
    f = lambda t: 0.001 if t >= 600 else 0.5                   # first low sample at 600 s
    tr = frozen(30)
    adj = A.Adjudicator(Scripted(f), t_min=0)
    assert adj.W == 240.0
    assert first_hit(adj, [x for x in tr if x[0] <= 810]) is None            # low for 210 s: no call
    assert first_hit(A.Adjudicator(Scripted(f), t_min=0), [x for x in tr if x[0] <= 810 + 60]) ["t"] == 840      # low for 240 s: call at 840
    h = first_hit(A.Adjudicator(Scripted(f), t_min=0), [x for x in tr if x[0] <= 870])      # 270 s of low samples
    assert h["won"] is False and h["t"] == 840
    # the exact wording of the check: 200 s below does not fire, 250 s does (the window is whole 30 s samples: 210 s and 270 s)
    short = [x for x in tr if x[0] <= 600 + 200]
    long_ = [x for x in tr if x[0] <= 600 + 250]
    assert first_hit(A.Adjudicator(Scripted(f), t_min=0), short) is None
    assert first_hit(A.Adjudicator(Scripted(f), t_min=0), long_)["t"] == 840


def test_hold_flag_and_default_settings():
    import json
    st = json.load(open("bot/adjudicate_settings.json"))
    assert st["W"] == 240 and st["p_lo"] == 0.01
    ns = types.SimpleNamespace(adjudicate=True, adjudicate_settings="", adjudicate_model="", adjudicate_audit=0.0, adjudicate_wins=False, adjudicate_hold=None, seed_offset=0)
    assert A.from_args(ns, 1, "hard").W == 240
    ns.adjudicate_hold = 60
    assert A.from_args(ns, 1, "hard").W == 60                  # --adjudicate-hold 60 is the old protocol


def test_audit_game_logs_the_full_p_trace():
    tr = frozen(10)
    adj = A.Adjudicator(Scripted(lambda t: 0.001 if t >= 300 else 0.5), t_min=0, W=60, audit=True)
    for k in range(1, len(tr) + 1):
        assert adj.check(tr[:k]) is None                       # an audit game is never stopped
        adj.check(tr[:k])                                      # a second look at the same sample adds nothing
    assert len(adj.trace_log) == len(tr) and adj.trace_log[0] == [0.0, 0.5] and adj.trace_log[-1] == [600.0, 0.001]
    assert adj.would["won"] is False
    live = A.Adjudicator(Scripted(lambda t: 0.5), t_min=0, W=60)
    live.check(tr)
    assert live.trace_log == []                                # only audit games log it


def _write_samples(path, rows):
    import json
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def test_stats_from_samples_earned_is_cash_plus_spent_difference(tmp_path):
    p = str(tmp_path / "s.samples.jsonl")
    _write_samples(p, [{"t": 30.0, "name": "WarRoom Bot", "cash": 1000, "spent": 0}, {"t": 30.0, "name": "Hard AI", "cash": 500, "spent": 100},
                       {"t": 90.0, "name": "WarRoom Bot", "cash": 400, "spent": 1800}, {"t": 90.0, "name": "Hard AI", "cash": 900, "spent": 700}])
    st = A.stats_from_samples(p)
    assert st["money_earned"] == 1200 and st["foe_money_earned"] == 1000 and st["stats_t"] == 90.0
    assert A.stats_from_samples(str(tmp_path / "none")) == {}


def test_row_problems_flags_missing_and_none_never_zero():
    ok = {"game": 1, "won": None, "length_s": 10.0, "money_earned": 0, "exit_code": 0}
    assert A.row_problems(ok) == []                                  # a time-out (won None) and earned 0 are valid
    assert A.row_problems({**ok, "money_earned": None}) == ["money_earned"]
    bad = dict(ok)
    del bad["exit_code"]
    assert A.row_problems(bad) == ["exit_code"]


def test_an_adjudicated_row_always_has_money_earned(tmp_path, monkeypatch):
    """6 Nov: every adjudicated row had money_earned None (killed before the engine's stats): the writer fills it from the samples"""
    from bot import eval_games as EG
    sess = str(tmp_path / "g.session.json")
    _write_samples(sess + ".samples.jsonl", [{"t": 30.0, "name": "WarRoom Bot", "cash": 1000, "spent": 0}, {"t": 30.0, "name": "X", "cash": 0, "spent": 0},
                                              {"t": 60.0, "name": "WarRoom Bot", "cash": 500, "spent": 900}, {"t": 60.0, "name": "X", "cash": 0, "spent": 0}])

    class Proc:
        returncode = -9
        def poll(self): return None
        def kill(self): pass
        def wait(self, timeout=None): return -9

    class Env:
        def observe(self, timeout_s=0, alive=None): return {"o": 1}
        def act(self, o): pass
        def header(self): return {"frame": 3600}
    monkeypatch.setattr(EG.B, "start_trainer", lambda *a, **k: (Proc(), Env()))
    monkeypatch.setattr(EG.B, "reap_explorers", lambda p: None)
    monkeypatch.setattr(EG.B, "supports_quit", lambda exe: False)
    monkeypatch.setattr(EG.ladder, "result", lambda s, keep_you=False: {"sides": [], "winner": None})

    def pol(obs):
        raise EG.Adjudicated(60.0, "decided", False, 0.004)
    row = EG.one({"session": sess}, str(tmp_path), "t", pol)
    assert row["adjudicated"] == "decided" and row["money_earned"] == 400 and row["stats_source"] == "samples"
    assert A.row_problems({"game": 0, **row}) == []
