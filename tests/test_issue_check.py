"""tools/issue_check.py on a fake result dir (facts.jsonl + extras.jsonl) with a fake pro set: verdicts, history, regression exit code, doc."""
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(ROOT, "tools", "issue_check.py")


def facts(i, low, spawn=0, ang=-45.0, src="m"):
    return dict(gid=f"{src}_{i}", slot="1", src=src, level="hard", won=True, dur=900.0, rep_s=900.0, spawn=spawn, me=[0.2 + spawn * 0.6, 0.2],
                construct=[dict(k="PowerPlant", ang=ang, x=0.2, y=0.2, t=10.0)] * 4, low_power_share=low,
                unfinished=[], n_derricks_own=3, sc_min_to_any_derrick=[15.0], bld={"PatriotBattery": {"done": 0, "pts": []}},
                ranger=[2] * 21, dozer_peak=2.0, pushes=[dict(start=200.0, grp=5, army=10)], n_enter=3, max_cont=4.0, bank=[1000] * 20)


def extras(f):
    return dict(gid=f["gid"], slot="1", dur=900.0, orders={"move": 50, "guard_position": 2, "rally_point": 3}, n_orders=100,
                units_per_order={"move": [120.0, 50], "attack_object": [37.0, 10]}, move_picks=100, move_picks_chinook=5, rally_d=[10.0],
                plan_search_ever=True, plan_any_ever=True, money_gain=20000.0)


def write(d, rows):
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "facts.jsonl"), "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    with open(os.path.join(d, "extras.jsonl"), "w") as f:
        f.writelines(json.dumps(extras(r)) + "\n" for r in rows)


def run(tmp, d, name, *extra):
    env = dict(os.environ, ISSUE_REF=str(tmp / "ref"))
    return subprocess.run([sys.executable, TOOL, str(d), "--model-name", name, "--level", "hard", "--history", str(tmp / "h.jsonl"),
                           "--doc", str(tmp / "doc.md"), "--issues", str(tmp / "issues.json"), "--pro-facts", str(tmp / "ref" / "pro_facts.jsonl"),
                           "--pro-extras", str(tmp / "ref" / "pro_extras.jsonl"),
                           "--iterations", str(tmp / "its.json"), "--iter-doc", str(tmp / "its.md"), *extra], capture_output=True, text=True, env=env)


def test_flow(tmp_path):
    ref = tmp_path / "ref"
    pro = [facts(i, 0.0, spawn=i % 2, src="p") for i in range(10)]
    write(ref, pro)
    os.rename(ref / "facts.jsonl", ref / "pro_facts.jsonl"); os.rename(ref / "extras.jsonl", ref / "pro_extras.jsonl")
    cfg = json.load(open(os.path.join(ROOT, "tools", "issues.json")))
    json.dump(cfg, open(tmp_path / "issues.json", "w"))
    write(tmp_path / "good", [facts(i, 0.0, spawn=i % 2) for i in range(6)])
    write(tmp_path / "bad", [facts(i, 0.6, spawn=i % 2) for i in range(6)])
    r1 = run(tmp_path, tmp_path / "good", "good")
    assert r1.returncode == 0, r1.stdout + r1.stderr
    assert "low_power_pct" in r1.stdout and "PASS" in r1.stdout
    r2 = run(tmp_path, tmp_path / "bad", "bad")                 # power was fine before, now 60% brown-out
    assert r2.returncode == 1, r2.stdout
    assert "REGRESSED" in r2.stdout
    hist = [json.loads(l) for l in open(tmp_path / "h.jsonl")]
    assert [h["model"] for h in hist] == ["good", "bad"] and hist[1]["verdicts"]["low_power_pct"] == "REGRESSED"
    doc = open(tmp_path / "doc.md", encoding="utf-8").read()
    assert "I03" in doc and "unconfirmed" in doc and "good" in doc and "bad" in doc


def test_iteration_ledger_and_recurred(tmp_path):
    ref = tmp_path / "ref"
    write(ref, [facts(i, 0.0, spawn=i % 2, src="p") for i in range(10)])
    os.rename(ref / "facts.jsonl", ref / "pro_facts.jsonl"); os.rename(ref / "extras.jsonl", ref / "pro_extras.jsonl")
    cfg = json.load(open(os.path.join(ROOT, "tools", "issues.json"), encoding="utf-8"))
    for i in cfg["issues"]:
        if i["id"] == "I05":
            i["status"] = "fixed"                              # low power was fixed earlier
    json.dump(cfg, open(tmp_path / "issues.json", "w"))
    its = json.load(open(os.path.join(ROOT, "tools", "iterations.json"), encoding="utf-8"))
    its["iterations"] = [dict(id="itX", date="2026-01-01", title="t", base=dict(model="good", md5="m", flags="f"), base_run=dict(model="good", level="hard"),
                              result_run=None, carried=[dict(issue="I05", value="0%")],
                              aims=[dict(issue="I05", metric="low_power_pct", hypothesis="h", target="t", before="", after="", verdict="")],
                              changes=["c"], side_effects=[], new_problems=[], next_aims=["I05"], notes="")]
    json.dump(its, open(tmp_path / "its.json", "w"))
    write(tmp_path / "good", [facts(i, 0.0, spawn=i % 2) for i in range(6)])
    write(tmp_path / "bad", [facts(i, 0.6, spawn=i % 2) for i in range(6)])
    assert run(tmp_path, tmp_path / "good", "good").returncode == 0
    r = run(tmp_path, tmp_path / "bad", "bad", "--iteration", "itX")
    assert r.returncode == 1 and "iteration itX" in r.stdout, r.stdout + r.stderr
    got = json.load(open(tmp_path / "its.json"))["iterations"][0]
    assert got["aims"][0]["verdict"] == "made worse" and got["aims"][0]["auto"] and got["result"]["model"] == "bad"
    iss = json.load(open(tmp_path / "issues.json"))["issues"]
    i05 = next(i for i in iss if i["id"] == "I05")
    assert i05["status"] == "recurred" and i05["history"][-1]["status"] == "recurred" and i05["history"][-1]["run"] == "bad"
    md = open(tmp_path / "its.md", encoding="utf-8").read()
    assert "## Now" in md and "made worse" in md and "Fixed, then recurred" in md and "I05" in md


def test_aim_own_threshold_wins_over_metric_line():
    """(4 Nov) it08's win aim (target > 0.53) read 'achieved' at 0.15 from the generic win line (>= 0.00): an aim's own thr must decide."""
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import issue_check as IC
    issues = {"metrics": {"win": {"kind": "ge", "thr": 0.0, "tol": 0.15, "fn": "win"}}}
    row = lambda m, v: dict(model=m, level="hard", n=40, wins=0, values={"win": v}, thr={"win": 0.0}, pro={}, verdicts={"win": "PASS"})
    hist = [row("base", 0.58), row("new", 0.15)]
    it = dict(base_run=dict(model="base", level="hard"), result_run=dict(model="new", level="hard"),
              aims=[dict(issue="I22", metric="win", thr=0.53), dict(issue="I22", metric="win")])
    assert IC.fill_iteration(it, issues, hist)
    assert it["aims"][0]["verdict"] == "made worse" and ">= 0.53" in it["aims"][0]["after"]
    assert it["aims"][1]["verdict"] == "achieved"          # without its own thr the generic line still applies


def test_timeout_metric_counts_stalemate_rows_and_decided_rows_as_their_result():
    """(adjudication) a stalemate row ends before the cap but is a time-out; a decided row is its result, not a time-out."""
    import importlib.util, types
    spec = importlib.util.spec_from_file_location("issue_check_t", TOOL)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    F = [dict(dur=2400.0, won=False), dict(dur=1500.0, won=False, adjudicated="stalemate"), dict(dur=1200.0, won=False, adjudicated="decided"),
         dict(dur=1100.0, won=True, adjudicated="decided"), dict(dur=900.0, won=True)]
    assert m.m_timeout(types.SimpleNamespace(F=F))[0] == 2 / 5


def test_game_length_alone_is_not_a_regression():
    """base-model audit 5 Nov: same per-minute behaviour, games twice as long -> per-game counts double; the rate metrics must not move
    and the per-game count metrics must give no verdict (INFO), so length can never read as a REGRESSED."""
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import issue_check as IC
    reg = json.load(open(os.path.join(ROOT, "tools", "issues.json")))["metrics"]

    def games(dur, k):          # k = enter and rally orders per game; rate = k / dur
        F, E = [], []
        for i in range(12):
            f = facts(i, 5.0)
            f.update(dur=dur, n_enter=k, max_cont=4.0)
            e = extras(f)
            e.update(dur=dur, orders={"rally_point": k, "move": 50})
            F.append(f); E.append(e)
        return IC.Data(F, E)

    short, long_ = games(600.0, 5), games(1200.0, 10)
    for mid in ("enter_rate", "rally_rate"):
        a, b = IC.FUNCS[mid](short)[0], IC.FUNCS[mid](long_)[0]
        assert a == pytest.approx(b), mid
        thr = IC.thr_of(reg[mid], None)
        v_s = IC.verdict(reg[mid], thr, a, [])[0]
        v_l = IC.adjust_verdict(reg[mid], thr, b, {}, *IC.verdict(reg[mid], thr, b, [(a, thr)]))
        assert v_l != "REGRESSED" and v_l == v_s, (mid, v_s, v_l)     # same verdict as the short games, whatever it is
    for mid in ("enter", "rally_n", "carrier_peak"):
        assert reg[mid]["info"]
        thr = IC.thr_of(reg[mid], 3.0)
        b = IC.FUNCS[mid](long_)[0]
        vd, best = IC.verdict(reg[mid], thr, b, [(IC.FUNCS[mid](short)[0], thr)])
        assert IC.adjust_verdict(reg[mid], thr, b, {}, vd, best) == "INFO"
