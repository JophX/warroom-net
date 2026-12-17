"""The gate's post coverage (4 Nov): every scored game has its engine re-simulation (npz), edge trace and re-score, or the gate stops
and says which games lack what; --partial-post goes on over the k games that have all three and says k of n. A host's post step that
failed ("post-failed: <why>" in post.done, or ended without writing post.done) stops the gate with its reason.

Before: the post step on hosta and hostb found none of the folders it read (made by hand on hostc and hostd), wrote post-done all
the same, and bot_values scored the npz and trace items over hostc's and hostd's games alone, with nothing said (the first v6_plan
and v6_tost tables). These tests fail on that code: bot_values returned, and post_level waited for a "post-done" that a failed host
never writes."""
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bot import v7_gate as V  # noqa: E402


def rung(tmp_path, hosts):
    """a pulled rung: hosts = {host: {game: (has npz, has trace, has re-score rows)}}; every game won, 600 s. The re-score rows come
    with rs_score.py's count of them (rs/scored.count.json, from 4 Nov on)."""
    dest = tmp_path / "easy"
    for h, games in hosts.items():
        d = dest / h
        (d / "rs" / "npz").mkdir(parents=True)
        (d / "trace").mkdir()
        (d / "work").mkdir()
        with open(d / "res.jsonl", "w") as f:
            for g in games:
                f.write(json.dumps({"game": g, "won": True, "length_s": 600}) + "\n")
        scored = []
        for g, (npz, trace, rescore) in games.items():
            if npz:
                (d / "rs" / "npz" / f"g{g}_1.npz").write_bytes(b"npz")
            if trace:
                (d / "trace" / f"bot_rce{g}_28294085.json").write_text("{}")
            if rescore:
                scored.append({"file": f"g{g}_1.npz", "type": "move", "tmpl": None, "units": [], "own_barracks": 0,
                               "pt1": 0.5, "pt8": 0.5, "pm1": float("nan"), "pm8": float("nan")})
        if scored:
            with open(d / "rs" / "scored.jsonl", "w") as f:
                for r in scored:
                    f.write(json.dumps(r) + "\n")
            (d / "rs" / V.COUNT).write_text(json.dumps({"rows": len(scored), "files": {r["file"]: 1 for r in scored}, "left_out": []}))
    return str(dest)


@pytest.fixture
def light(monkeypatch):
    """bot_values without the game data: each npz gives item n_item, each trace item t_item, no rotation."""
    from bot import angle_tune as A
    from bot import imitate as I
    monkeypatch.setattr(V, "vocab", lambda: [])
    monkeypatch.setattr(V, "NpzGame", lambda path, names, dur=None: path)
    monkeypatch.setattr(V, "npz_metrics", lambda ng: {"n_item": (1.0, 1.0)})
    monkeypatch.setattr(V, "trace_metrics", lambda tp, only=None: [{"t_item": (2.0, 2.0)}])
    monkeypatch.setattr(V, "rotation_metrics", lambda rp, starts, ids: [])
    monkeypatch.setattr(A, "map_starts", lambda *a, **k: ({}, None))
    monkeypatch.setattr(I, "_vocab_json", lambda name: [])


FULL = (True, True, True)


def test_missing_npz_and_trace_stop_the_gate(tmp_path, light):
    """hosta's games were never re-simulated or traced: the gate stops and names them (it scored hostc's 3 games as if they were all)."""
    dest = rung(tmp_path, {"hosta": {0: (False, False, False), 1: (False, False, False), 2: (False, False, False)},
                           "hostc": {3: FULL, 4: FULL, 5: FULL}})
    with pytest.raises(SystemExit) as e:
        V.bot_values(dest, "easy")
    msg = str(e.value)
    assert "3 of 6" in msg and "hosta" in msg and "hostc" not in msg.split("\n", 1)[1]


@pytest.mark.parametrize("lack", [(False, True, True), (True, False, True), (True, True, False)])
def test_each_kind_of_gap_stops_the_gate(tmp_path, light, lack):
    """a game without its npz, or its trace, or its re-score rows (rs_score failed) is a gap of its own."""
    dest = rung(tmp_path, {"hostc": {3: FULL, 4: lack}, "hostd": {5: FULL}})
    with pytest.raises(SystemExit) as e:
        V.bot_values(dest, "easy")
    assert "2 of 3" in str(e.value) and "hostc: 1 of 2" in str(e.value)


def test_partial_post_scores_k_of_n(tmp_path, light):
    """--partial-post: every item is over the games that have all three, and the coverage says k of n."""
    dest = rung(tmp_path, {"hosta": {0: (True, False, True), 1: FULL}, "hostc": {3: FULL, 4: FULL, 5: (False, True, False)}})
    vals, rows, cov = V.bot_values(dest, "easy", partial=True)
    assert (cov["k"], cov["n"]) == (3, 5)
    assert cov["skip"] == {"hosta": [0], "hostc": [5]}
    assert len(vals["n_item"]["strict"]) == 3 and len(vals["t_item"]["strict"]) == 3 and len(vals["lowprob_picks"]["strict"]) == 3
    assert len(rows) == 5                       # the result rows (the ladder items) are all the games


def test_full_coverage_scores_every_game(tmp_path, light):
    dest = rung(tmp_path, {"hosta": {0: FULL, 1: FULL}, "hostc": {3: FULL}})
    vals, rows, cov = V.bot_values(dest, "easy")
    assert (cov["k"], cov["n"], cov["skip"]) == (3, 3, {})
    assert len(vals["n_item"]["strict"]) == 3 and len(vals["t_item"]["strict"]) == 3


def test_a_game_counts_on_the_host_whose_row_is_read(tmp_path, light):
    """a game in two hosts' res.jsonl is the first host's (sorted): its npz, trace and re-score must be there, not on the other."""
    dest = rung(tmp_path, {"hosta": {7: (False, False, False)}, "hostc": {7: FULL}})
    with pytest.raises(SystemExit) as e:
        V.bot_values(dest, "easy")
    assert "0 of 1" in str(e.value) and "hosta" in str(e.value)


def test_unfinished_games_are_not_counted(tmp_path, light):
    """a game with neither result nor length is not scored (as before), so it needs no npz or trace."""
    dest = rung(tmp_path, {"hostc": {3: FULL}})
    with open(os.path.join(dest, "hostc", "res.jsonl"), "a") as f:
        f.write(json.dumps({"game": 9, "won": None, "length_s": None}) + "\n")
    vals, rows, cov = V.bot_values(dest, "easy")
    assert (cov["k"], cov["n"]) == (1, 1)


class Hosts:
    """ssh to fake hosts. A host's post step runs for `runs` looks after it is started, then post.done holds `done[h]` ("" for a step
    that ended without writing it); `before[h]`: post.done before the start; `busy`: a step started earlier, still running;
    `mute[h]`: looks that get no answer."""

    def __init__(self, done, before=None, busy=(), runs=1, mute=None):
        self.done, self.before, self.busy, self.runs, self.mute = done, before or {}, set(busy), runs, dict(mute or {})
        self.started, self.looks, self.cleared = [], {}, []

    def file(self, h):
        if h in self.started or h in self.busy:
            return "" if self.looks.get(h, 0) <= self.runs else self.done.get(h, "")
        return self.before.get(h, "")

    def __call__(self, h, cmd, check=True, timeout=600):
        if cmd.startswith("ls "):
            return "/scratch/user/gate/t/easy/work/rce0_1.rep\n"
        if "setsid" in cmd:
            if "post.done" in cmd.split("setsid")[0]:          # rm -f post.done before the step starts
                self.cleared.append(h)
            self.started.append(h)
            return "started\n"
        if "pgrep" in cmd:
            if self.mute.get(h, 0) > 0:
                self.mute[h] -= 1
                return ""
            if h in self.started or h in self.busy:
                self.looks[h] = self.looks.get(h, 0) + 1
            run = (h in self.started or h in self.busy) and self.looks.get(h, 0) <= self.runs
            return ("RUNNING\n" if run else "") + "STATE\n" + self.file(h)
        if "post.log" in cmd:
            return "rs_score rc=1\n"
        if "post.done" in cmd:                                 # the wait before 4 Nov: cat post.done
            if h in self.started:
                self.looks[h] = self.looks.get(h, 0) + 1
            return self.file(h)
        return ""


@pytest.fixture
def polls(monkeypatch):
    """time.sleep counted; a wait past 30 polls is a hang (the wait before 4 Nov never ended on a failed host)."""
    n = {"polls": 0}

    def sleep(s):
        n["polls"] += 1
        if n["polls"] > 30:
            raise AssertionError("post_level still waiting after 30 polls")
    monkeypatch.setattr(V.time, "sleep", sleep)
    return n


def test_failed_host_stops_the_gate_with_its_reason(monkeypatch, polls):
    hosts = Hosts({"hosta": "post-failed: hosta: /scratch/user/ex3nov/index.json is missing", "hostc": "post-done"})
    monkeypatch.setattr(V, "ssh", hosts)
    with pytest.raises(SystemExit) as e:
        V.post_level(["hosta", "hostc"], "t", "easy", 0)
    assert "ex3nov/index.json is missing" in str(e.value) and "rs_score rc=1" in str(e.value) and "hostc" not in str(e.value).split("\n")[0]


def test_step_that_ended_without_post_done_failed(monkeypatch, polls):
    hosts = Hosts({"hosta": "", "hostc": "post-done"})
    monkeypatch.setattr(V, "ssh", hosts)
    with pytest.raises(SystemExit) as e:
        V.post_level(["hosta", "hostc"], "t", "easy", 0)
    assert "ended without writing post.done" in str(e.value)


def test_partial_post_goes_on_and_returns_the_failed(monkeypatch, polls):
    """--partial-post: the gate goes on (bot_values then scores k of n); a failed host's old post.done is removed before a new start,
    so an earlier run's verdict is never read as this run's."""
    hosts = Hosts({"hosta": "post-failed: hosta: 87 replays of 87 games, 0 traces", "hostc": "post-done"},
                  before={"hosta": "post-failed: hosta: an earlier run"})
    monkeypatch.setattr(V, "ssh", hosts)
    failed = V.post_level(["hosta", "hostc"], "t", "easy", 0, partial=True)
    assert list(failed) == ["hosta"] and "0 traces" in failed["hosta"]
    assert hosts.started == hosts.cleared == ["hosta", "hostc"]


def test_done_hosts_and_silent_hosts(monkeypatch, polls):
    """a host already post-done is not started again; a host that does not answer a look is asked again, not failed."""
    hosts = Hosts({"hosta": "post-done", "hostc": "post-done"}, before={"hostc": "post-done"}, mute={"hosta": 2})
    monkeypatch.setattr(V, "ssh", hosts)
    assert V.post_level(["hosta", "hostc"], "t", "easy", 0) == {}
    assert hosts.started == ["hosta"]


def test_a_running_step_is_waited_for_not_doubled(monkeypatch, polls):
    """a gate stopped and started again finds the step running: it waits for it instead of starting a second one in the same folder."""
    hosts = Hosts({"hosta": "post-done"}, busy={"hosta"}, runs=3)
    monkeypatch.setattr(V, "ssh", hosts)
    assert V.post_level(["hosta"], "t", "easy", 0) == {}
    assert hosts.started == []


def test_partial_post_is_an_option():
    assert V.main(["--partial-post", "--list"]) == 0


def test_later_tools_go_with_the_tools_that_have_them(tmp_path):
    """mk_engine.sh (the 4 Nov post step) is pushed and md5-checked when the tools have it; an older tree's tools are complete without."""
    for f in V.GATE_TOOLS:
        (tmp_path / f).write_text(f"# {f}\n")
    assert V.gate_tools(str(tmp_path)) == V.GATE_TOOLS and "mk_engine.sh" not in V.tool_md5s(str(tmp_path))
    (tmp_path / "mk_engine.sh").write_text("#!/bin/bash\r\necho x\r\n")
    assert V.gate_tools(str(tmp_path)) == V.GATE_TOOLS + ("mk_engine.sh",)
    assert V.tool_md5s(str(tmp_path))["mk_engine.sh"] == V.lf_md5(str(tmp_path / "mk_engine.sh"))
    assert "mk_engine.sh" in V.gate_tools(V.TOOLS)          # this tree's post step runs it
