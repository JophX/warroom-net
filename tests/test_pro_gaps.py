"""Guard (5 Nov): tools/pro_gaps.py finds the Capture Building upgrade as the top pro-universal gap of rb_v7ab139_hard_c, and refuses res.jsonl income.

The offline fixture (tests/fixtures/pro_gaps_v7ab139.json) is a trimmed copy of the real inputs of that run (166 pro player-games on the CXN 3-oil map,
180 scored bot games, events with >= 25% frequency).  PRO_GAPS_LIVE=1 re-reads the hosts and the shards (slow)."""
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import pro_gaps as PG   # noqa: E402

CAP = "upgrade:Upgrade_InfantryCaptureBuilding"
FX = json.load(open(os.path.join(ROOT, "tests", "fixtures", "pro_gaps_v7ab139.json")))


def rows():
    return PG.analyse(FX["pros"], FX["bot"], keys=FX["keys"])


def test_capture_building_is_the_top_gap():
    ranked = PG.rank(rows())
    assert ranked[0]["key"] == CAP
    r = ranked[0]
    assert r["pro"] >= 0.9 and r["top"] >= 0.95 and r["bot"] < 0.9 and r["dwin"] > 0.3 and r["dwin_ci"][0] > 0        # pros ~97% (top 100%), bot ~83%, win +50 points


def test_capture_table_matches_the_score():
    ct = PG.capture_table(FX["bot"])
    assert ct["no_capture"]["W"] == 0 and ct["no_derrick_total"]["n"] >= ct["no_capture"]["n"]
    assert sum(1 for g in FX["bot"] if g["won"]) == FX["W"]


def test_res_income_refuses_rows_without_the_field():
    adj = [g for g in FX["bot"] if g["money_res"] is None]
    assert adj and all(g["adjudicated"] for g in adj)            # the row-writer bug: every adjudicated row lacks money_earned
    with pytest.raises(ValueError):
        PG.res_income(adj[0])
    assert PG.integrity(FX["bot"])["money_none"] == len(adj)


def test_flag_rule_and_rank_need_impact_sample():
    pros = [dict(top=True, dur=900.0, ev={"unit:x": 10.0}, cnt={}) for _ in range(20)]
    bot = [dict(seed=i, won=i % 2 == 0 and i < 10, length=900.0, ev={"unit:x": 10.0} if i >= 8 else {}, sampled=True, adjudicated=False, orders={}) for i in range(20)]
    r = PG.event_row("unit:x", pros, pros, bot)
    assert r["pro"] == 1.0 and r["bot"] == 0.6 and r["flag"] is True and r["impact_ok"] is True


@pytest.mark.skipif(not os.environ.get("PRO_GAPS_LIVE"), reason="reads the hosts and the pro shards")
def test_live_capture_is_top_gap():
    pros, games, _ = PG.run("rb_v7ab139_hard_c", (), protocol="P-de71c4ae")
    assert PG.rank(PG.analyse(pros, games["rb_v7ab139_hard_c"]))[0]["key"] == CAP


def test_issue_check_hook_opens_closes_and_reopens_a_gap(tmp_path, monkeypatch):
    """flagged gap -> new metric + issue (open); passes -> fixed; fails again -> REGRESSED, issue recurred, exit 1."""
    import issue_check as IC
    import score_tag as ST
    sys.path.insert(0, os.path.dirname(__file__))
    import test_issue_check as T
    ref = tmp_path / "ref"
    T.write(ref, [T.facts(i, 0.0, spawn=i % 2, src="p") for i in range(10)])
    os.rename(ref / "facts.jsonl", ref / "pro_facts.jsonl"); os.rename(ref / "extras.jsonl", ref / "pro_extras.jsonl")
    json.dump(json.load(open(os.path.join(ROOT, "tools", "issues.json"), encoding="utf-8")), open(tmp_path / "issues.json", "w"))
    T.write(tmp_path / "g", [T.facts(i, 0.0, spawn=i % 2) for i in range(6)])
    monkeypatch.setattr(ST, "score_tag", lambda *a, **k: dict(W=3, L=3, T=0, n=6, wilson95=[0.2, 0.8], protocol="p", sprt_seed_order={}, missing={}, post_gap=[], owner={}))

    def go(bot):
        monkeypatch.setattr(PG, "issue_gaps", lambda tag, lvl, proto, exp, known=(): {"gap_upgrade_Capture": dict(key=CAP, bot=bot, pro=0.97, top=1.0, flag=False, dwin=0.5, n=180, desc="d")})
        argv = ["issue_check.py", str(tmp_path / "g"), "--model-name", "m", "--level", "hard", "--score-tag", "tg", "--history", str(tmp_path / "h.jsonl"), "--doc", str(tmp_path / "d.md"),
                "--issues", str(tmp_path / "issues.json"), "--pro-facts", str(ref / "pro_facts.jsonl"), "--pro-extras", str(ref / "pro_extras.jsonl"),
                "--iterations", str(tmp_path / "its.json"), "--iter-doc", str(tmp_path / "its.md")]
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit) as e:
            IC.main()
        return e.value.code, next(i for i in json.load(open(tmp_path / "issues.json"))["issues"] if "gap_upgrade_Capture" in i["metrics"])

    code, iss = go(0.83)
    assert code == 0 and iss["status"] == "open" and iss["source"] == "audit"
    code, iss = go(0.95)
    assert code == 0 and iss["status"] == "fixed"
    code, iss = go(0.60)
    assert code == 1 and iss["status"] == "recurred"
