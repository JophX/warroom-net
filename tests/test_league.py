import json
import os

import numpy as np

from bot import league as LG


def _pool(tmp_path, members, **extra):
    (tmp_path / "LEAGUE_POOL.json").write_text(json.dumps({"members": members, **extra}))
    return str(tmp_path)


def test_pfsp_prefers_members_the_learner_loses_to(tmp_path):
    run = _pool(tmp_path, [{"name": "a", "path": "a.pt"}, {"name": "b", "path": "b.pt"}])
    for i in range(40):
        LG.record(run, "h", "a", True, i, v=1)       # always beaten
        LG.record(run, "h", "b", i % 4 == 0, i, v=1)  # beaten 25%
    wr = LG.win_rates(run, LG.load_pool(run))
    assert wr["a"] > 0.9 and wr["b"] < 0.35
    w = LG.pfsp_weights(wr)
    assert w["b"] > 0.9 and w["a"] > 0                  # floored, never dropped
    picks = [LG.pick(run, g)["name"] for g in range(300)]
    assert picks.count("b") > 250


def test_forced_member_and_default_role(tmp_path):
    run = _pool(tmp_path, [{"name": "a", "path": "a.pt"}, {"name": "b", "path": "b.pt"}])
    m = LG.pick(run, 5, "league:b")
    assert m["name"] == "b" and m["role"] == "past" and m["path"] == os.path.join(run, "b.pt")


def test_roles_and_per_version_scope(tmp_path):
    run = _pool(tmp_path, [{"name": "p", "path": "p.pt"}, {"name": "x", "path": "x.pt", "role": "exploiter"}],
                role_weights={"past": 1.0, "exploiter": 3.0})
    picks = [LG.pick(run, g, v=2)["name"] for g in range(400)]
    assert 250 < picks.count("x") < 340                 # ~75%
    for i in range(30):
        LG.record(run, "h", "x", False, i, v=1, role="exploiter")     # beat the main bot at v1
        LG.record(run, "h", "p", False, i, v=1)
    pool = LG.load_pool(run)
    scope = {"exploiter": "version"}
    assert LG.win_rates(run, pool, v=1, scope=scope)["x"] < 0.1
    assert LG.win_rates(run, pool, v=2, scope=scope)["x"] == 0.5     # a new main-bot version starts afresh against an exploiter
    assert LG.win_rates(run, pool, v=2, scope=scope)["p"] < 0.1      # past members keep their window
    assert {r["v"] for r in LG.read_results(run)} == {1}


def test_is_league():
    assert LG.is_league("league") and LG.is_league("league:s6200") and not LG.is_league("hard_aggro")


def test_scripted_member(tmp_path):
    # (8 Nov, opus-league) a scripted member has no file: its path stays "scripted:<name>", it draws like any role, and its seat is
    # bot/scripted_opus.py's OpusBot on seat 2's spawn with the take-over off
    run = _pool(tmp_path, [{"name": "p", "path": "p.pt"}, {"name": "opus_script", "path": "scripted:opus", "role": "scripted"}],
                role_weights={"past": 1.0, "scripted": 1.0})
    m = LG.pick(run, 3, "league:opus_script")
    assert m["path"] == "scripted:opus" and m["role"] == "scripted" and LG.is_scripted(m)
    picks = [LG.pick(run, g)["name"] for g in range(400)]
    assert 150 < picks.count("opus_script") < 250        # ~50%
    seat = LG.scripted_seat(m, 0)
    assert callable(seat) and seat.spawn == 0 and seat.tk_model is None


def test_scripted_ladder_group_var_and_fixed_share(tmp_path):
    # (9 Nov, the opus ladder) opus_L1..opus_L4 share the group opus_script: "league:opus_script" draws among them; the scripted role
    # draws by PFSP variance w(1 - w) (the members the main bot beats about half the time), plus a fixed share for opus_L4
    ladder = [{"name": f"opus_L{k}", "path": "scripted:opus", "role": "scripted", "group": "opus_script", "level": k} for k in (1, 2, 3, 4)]
    run = _pool(tmp_path, [{"name": "p", "path": "p.pt"}] + ladder, role_weights={"past": 1.0, "scripted": 1.0},
                pfsp={"scripted": "var"}, fixed_share={"opus_L4": 0.15})
    for i in range(60):
        LG.record(run, "h", "opus_L1", True, i, v=1, role="scripted")          # always beaten
        LG.record(run, "h", "opus_L2", i % 2 == 0, i, v=1, role="scripted")   # beaten half the time
        LG.record(run, "h", "opus_L3", i % 10 == 0, i, v=1, role="scripted")  # beaten 10%
        LG.record(run, "h", "opus_L4", False, i, v=1, role="scripted")         # never beaten
    picks = [LG.pick(run, g, "league:opus_script")["name"] for g in range(1000)]
    assert set(picks) <= {m["name"] for m in ladder}
    assert picks.count("opus_L2") > max(picks.count("opus_L1"), picks.count("opus_L3"))     # var weighting: the ~50% member most
    assert picks.count("opus_L4") >= 110                                                    # >= the 15% fixed share (minus noise)
    m = LG.pick(run, 7, "league:opus_L3")
    assert m["level"] == 3 and m["p"] == 1.0                                                # a member name still forces that member
    seat = LG.scripted_seat(m, 1)
    from bot.scripted_opus import SLOW, TOP
    assert seat.level == 3 and seat.latency == SLOW[3] > 0 and seat.tk_model is None      # (9 Nov) the level = one slowness
    top = LG.scripted_seat({"name": "opus_script", "path": "scripted:opus", "role": "scripted"}, 0)
    assert top.level == TOP and top.latency == 0.0 and top.delay == 8                       # no level: the full script
    plain = [LG.pick(run, g)["name"] for g in range(400)]
    assert 150 < plain.count("p") < 250                                                     # role weights as before


def test_scripted_superweapon_member(tmp_path):
    # (9 Nov) the super weapon rush as a member of its own (path scripted:superweapon, the scripted role): its seat is
    # bot/scripted_superweapon.py's SuperweaponBot with the take-over off; no level = L5 (the script as measured), a level = SW_LEVELS
    sw = {"name": "superweapon", "path": "scripted:superweapon", "role": "scripted"}
    run = _pool(tmp_path, [{"name": "p", "path": "p.pt"}, sw, dict(sw, name="superweapon_L2", level=2)], role_weights={"past": 1.0, "scripted": 1.0})
    m = LG.pick(run, 3, "league:superweapon")
    assert m["path"] == "scripted:superweapon" and LG.is_scripted(m)
    from bot.scripted_superweapon import SuperweaponBot, SW_DEFAULT
    seat = LG.scripted_seat(m, 1)
    assert isinstance(seat, SuperweaponBot) and seat.spawn == 1 and seat.tk_model is None and seat.sw_level == SW_DEFAULT and seat.latency == 0.0
    assert LG.scripted_seat(LG.pick(run, 4, "league:superweapon_L2"), 0).sw_level == 2
