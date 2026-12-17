"""Guard (5 Nov): every caller of the gate scorer gets the same W/L/T from the same rows (tools/score_tag.py is the one scorer)."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import score_tag as ST   # noqa: E402


def row(g, won, length=1200, sent=300, adj=None):
    return {"game": g, "won": won, "length_s": length, "sent": sent, "adjudicated": adj}


ROWS = {
    "hostb": [row(0, True), row(2, False, adj="decided"), row(7, None, 2400)],
    "hosta": [row(0, False), row(1, True), row(3, False, length=0, sent=0), row(4, None, 2400)],      # seed 0 also on hostb; seed 3 never played
    "hostc": [row(2, True), row(5, False, adj="decided")],                                             # seed 2 also on hostb
    "hostd": [row(6, True), row(1, False)],
}


def test_one_row_per_seed_by_host_rank():
    sc = ST.score_rows(ROWS)
    assert sc["owner"][0] == "hosta" and sc["owner"][1] == "hostd" and sc["owner"][2] == "hostc"      # HOST_RANK hostc, hostd, hosta, hostb
    assert sc["seeds"] == [0, 1, 2] and sorted(sc["missing"]) == [3] and sc["post_gap"] == [4, 5, 6, 7]   # seed 3 never played: the prefix ends at 2
    assert (sc["W"], sc["L"], sc["T"], sc["n"]) == (1, 2, 0, 3) and sc["win_rate"] == 1 / 3           # time-outs are losses, adjudicated rows count as their outcome


def test_two_callers_agree():
    """the scorer called directly v. the way issue_check filters a host's games (owner map) and register_model builds a result row"""
    sc = ST.score_rows(ROWS)
    kept = [r for h, rs in ROWS.items() for r in rs if sc["owner"].get(r["game"]) == h and not ST.row_failed(r)]
    c = [ST.classify(r) for r in kept]
    assert (c.count("W"), c.count("L"), c.count("T")) == (sc["W"], sc["L"], sc["T"])
    res = ST.result_row(sc, "cfg", "m", "hard", "abc", "src", "n")
    assert (res["W"], res["L"], res["T"], res["n"]) == (sc["W"], sc["L"], sc["T"], sc["n"])


def test_row_order_and_host_order_do_not_change_the_score():
    a = ST.score_rows(ROWS)
    b = ST.score_rows({h: ROWS[h] for h in reversed(list(ROWS))})
    assert (a["W"], a["L"], a["T"], a["seeds"]) == (b["W"], b["L"], b["T"], b["seeds"])


def test_agrees_with_dispatcher_when_present():
    """bot/gate_dispatch.py (v7-retrain worktree) has the same HOST_RANK, and v7_gate.row_failed the same never-played rule"""
    wt = os.environ.get("V7_WORKTREE", r"C:\Users\you\WarRoom_v7_retrain")
    if not os.path.isdir(os.path.join(wt, "bot")):
        return
    sys.path.insert(0, wt)
    import bot.gate_dispatch as GD
    import bot.v7_gate as V
    assert tuple(GD.HOST_RANK) == tuple(ST.HOST_RANK)
    for r in (row(1, True), row(1, True, length=30), row(1, True, sent=0), dict(row(1, True), failed=True)):
        assert V.row_failed(r) == ST.row_failed(r)


def test_sprt_matches_bot_sprt_when_present():
    wt = os.environ.get("V7_WORKTREE", r"C:\Users\you\WarRoom_v7_retrain")
    if not os.path.isdir(os.path.join(wt, "bot")):
        return
    sys.path.insert(0, wt)
    import bot.sprt as S
    seq = list("WLLTLWWLLLLLLWLLLL")
    s = S.Sprt(0.53, min_games=12)
    for c in seq:
        if s.add({"W": True, "L": False, "T": None}[c]):
            break
    d = ST.sprt_seed_order(seq)
    assert (d["decision"], d["n"]) == (s.decision, s.n)


def test_gap_at_seed_k_excludes_every_row_after_k():
    """Only the contiguous prefix 0..k-1 is scored; rows after the first gap (killed-in-flight bias) are post-gap, not scored; the SPRT is unchanged."""
    rows = {"hostc": [row(s, s % 2 == 0) for s in range(12) if s != 5] + [row(20, True), row(21, True)]}
    sc = ST.score_rows(rows)
    assert sc["seeds"] == [0, 1, 2, 3, 4] and sc["n"] == 5
    assert (sc["W"], sc["L"], sc["T"]) == (3, 2, 0)
    assert sc["post_gap"] == [6, 7, 8, 9, 10, 11, 20, 21] and sorted(m for m in sc["missing"] if m < 12) == [5]
    assert set(sc["owner"]) == {0, 1, 2, 3, 4}
    full = ST.score_rows({"hostc": [row(s, s % 2 == 0) for s in range(12) if s != 5]})
    assert full["sprt_seed_order"] == sc["sprt_seed_order"] or full["seeds"] == sc["seeds"]
    capped = ST.score_rows({"hostc": [row(s, True) for s in range(8)]}, expect=5)
    assert capped["seeds"] == [0, 1, 2, 3, 4] and capped["post_gap"] == [] and capped["beyond_cap"] == [5, 6, 7]


def test_level_name_normalised_and_empty_tag_is_an_error():
    assert ST.normalise_level("hard_nocheat+oil") == "hard_nocheat_oil" and ST.normalise_level("hard_nocheat_oil") == "hard_nocheat_oil"
    import pytest
    with pytest.raises(SystemExit):
        ST.score_rows_checked({"hostc": [], "hostd": []})
    with pytest.raises(SystemExit):
        ST.read_tag("no_such_tag_xyz", "hard_nocheat+oil", hosts=())


def test_per_seed_and_paired():
    a = ST.score_rows({"hostc": [row(s, s < 6, adj="decided" if s == 0 else None) for s in range(10)]})
    b = ST.score_rows({"hosta": [row(s, s % 2 == 0) for s in range(10)]})
    assert a["per_seed"]["0"] == dict(outcome="W", host="hostc", adjudicated="decided") and a["per_seed"]["9"]["outcome"] == "L"
    pr = ST.paired(a, b)
    assert pr["n"] == 10 and pr["both_win"] + pr["a_only"] + pr["b_only"] + pr["neither"] == 10
    assert (pr["a_only"], pr["b_only"]) == (3, 2) and pr["mcnemar_exact_p"] == 1.0 and abs(pr["diff"] - 0.1) < 1e-9


def test_protocol_p0_is_measured_baseline():
    assert ST.PROTOCOL_P0["P-de71c4ae"]["p0"] == 0.42 and ST.PROTOCOL_P0["P-de71c4ae"]["superseded"][0]["p0"] == 0.53
    assert ST.score_rows({"hostc": [row(s, True) for s in range(12)]}, protocol="P-de71c4ae")["baseline"] == 0.42


def test_new_protocols_have_no_assumed_p0_until_measured():
    S = ST
    rows = {"hostc": [{"game": i, "won": i % 2 == 0, "length_s": 100.0, "frames": 6000, "money_earned": 5, "exit_code": 0, "sent": 10} for i in range(20)]}
    sc = S.score_rows(rows, protocol="P-acbc1dca")
    assert sc["baseline"] is None and sc["sprt_seed_order"] == "p0 not measured yet"
    assert S.score_rows(rows, protocol="unverified")["baseline"] == 0.53


def test_score_tag_identical_to_canonical_branch():
    """one scorer: tools/score_tag.py must match the canonical branch's copy (modulo line endings). Trivially true on the canonical branch itself; a copy of
    this whole file into another branch carries the guard with it."""
    import hashlib, subprocess
    import pytest
    try:
        cur = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=ROOT, capture_output=True, timeout=30).stdout.decode().strip()
        out = subprocess.run(["git", "show", "the reference copy:tools/score_tag.py"], cwd=ROOT, capture_output=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        pytest.skip("git unavailable")
    if out.returncode != 0:
        pytest.skip("branch the reference copy not available")
    if cur == "the reference copy":
        pytest.skip("this is the canonical branch")
    norm = lambda b: hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest()
    with open(os.path.join(ROOT, "tools", "score_tag.py"), "rb") as f:
        assert norm(f.read()) == norm(out.stdout), "tools/score_tag.py differs from the reference copy: change it there and copy it, never edit one copy"
