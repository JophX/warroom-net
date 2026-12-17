"""The post step's verdict (4 Nov). post.done says "post-done" only when rs_score.py exited 0 with a row for every kept decision of
every game (its rs/scored.count.json, written after its own check), every replay has its edge trace and every game its npz; else
"post-failed: <host>: <why>". The gate refuses to score a host whose rs_score raised, and rows without their count or fewer than it.

Before: host_gate.sh's post step wrote post-done whatever rs_score did (the v6_tost re-post: rs_score.py exited 1 on hosta and
hostb, wrote no rows, and post.done said post-done); the gate counted a game as re-scored on any row of it, and a pull added to
the local folder, so rows an earlier pull had left were scored after the host's re-score failed."""
import json
import os
import shutil
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GATE = os.path.join(ROOT, "tools", "gate")
sys.path.insert(0, ROOT)
sys.path.insert(0, GATE)
from bot import v7_gate as V  # noqa: E402
import post_verdict as PV  # noqa: E402
import rs_score as RS  # noqa: E402

ROW = {"type": "move", "tmpl": None, "units": [], "target": None, "own_barracks": 0, "own_firebase": 0, "money": 100.0,
       "plan": None, "pt1": 0.5, "pt8": 0.5, "pm1": float("nan"), "pm8": float("nan"), "pg1": float("nan"), "pg8": float("nan")}


def host_rung(tmp_path, games=(3, 4), rows=2, rescore=True, unfinished=()):
    """A host's rung folder after the trace and the re-simulation: a replay, trace and npz per game, a RES row per finished game
    (unfinished: replays without one, left out by rs_score); rescore: rs_score.write_scored's rows and count (`rows` per game)."""
    d = tmp_path / "host" / "v7" / "easy"
    for sub in ("work", "trace", os.path.join("rs", "npz")):
        (d / sub).mkdir(parents=True)
    with open(d / "res.jsonl", "w") as f:
        for g in games:
            if g not in unfinished:
                f.write(json.dumps({"game": g, "won": True, "length_s": 600}) + "\n")
    for g in games:
        b = f"rce{g}_28294085"
        (d / "work" / f"{b}.rep").write_bytes(b"rep")
        (d / "trace" / f"bot_{b}.json").write_text("{}")
        (d / "rs" / "npz" / f"g{g}_1.npz").write_bytes(b"npz")
    if rescore:
        scored = [g for g in games if g not in unfinished]
        RS.write_scored(str(d / "rs" / "scored.jsonl"), [dict(ROW, file=f"g{g}_1.npz", frame=i) for g in scored for i in range(rows)],
                        {f"g{g}_1.npz": rows for g in scored},
                        {"model_md5": "m5", "rs_score_md5": "r5", "left_out": [f"g{g}_1.npz" for g in unfinished], "seconds": 1.0})
    return d


def verdict(d, rc):
    """post_verdict.py as host_gate.sh runs it (python -I, the rung's folder and rs_score's rc): (its rc, post.done)."""
    p = subprocess.run([sys.executable, "-I", os.path.join(GATE, "post_verdict.py"), str(d), str(rc)], capture_output=True, text=True)
    return p.returncode, (d / "post.done").read_text() if (d / "post.done").exists() else None


@pytest.fixture
def light(monkeypatch):
    """bot_values without the game data (as in test_v7_gate_coverage_4nov)."""
    from bot import angle_tune as A
    from bot import imitate as I
    monkeypatch.setattr(V, "vocab", lambda: [])
    monkeypatch.setattr(V, "NpzGame", lambda path, names, dur=None: path)
    monkeypatch.setattr(V, "npz_metrics", lambda ng: {"n_item": (1.0, 1.0)})
    monkeypatch.setattr(V, "trace_metrics", lambda tp, only=None: [{"t_item": (2.0, 2.0)}])
    monkeypatch.setattr(V, "rotation_metrics", lambda rp, starts, ids: [])
    monkeypatch.setattr(A, "map_starts", lambda *a, **k: ({}, None))
    monkeypatch.setattr(I, "_vocab_json", lambda name: [])


def pulled(tmp_path, folders):
    """{host: rung folder} -> a pulled rung (what pull() makes of the hosts' folders)."""
    dest = tmp_path / "pulled" / "easy"
    for h, d in folders.items():
        shutil.copytree(d, dest / h)
    return str(dest)


class OneHost:
    """ssh to a host whose post step ends at once with the post.done in `d` (the step itself is not run)."""

    def __init__(self, d):
        self.d = d

    def __call__(self, h, cmd, check=True, timeout=600):
        if cmd.startswith("ls "):
            return "/scratch/user/gate/v7/easy/work/rce3_28294085.rep\n"
        if "setsid" in cmd:
            return "started\n"
        if "pgrep" in cmd:
            p = self.d / "post.done"
            return "STATE\n" + (p.read_text() if p.exists() else "")
        if "post.log" in cmd:
            return "\n".join((self.d / "post.log").read_text().splitlines()[-6:])
        return ""


# ------------------------------------------------------------------------------------------------ rs_score raises: the gate refuses

def test_rs_score_that_raises_is_post_failed_and_the_gate_refuses(tmp_path, monkeypatch, light):
    """rs_score.py exits 1 (here: its model is missing; on 4 Nov the tree lacked imitate.ZV_DT): it writes no rows, post_verdict.py
    writes post-failed with rs_score's last lines, post_level stops the gate with it, and bot_values scores none of the host's games
    (with --partial-post: 0 of 2, every item empty). On the old step post.done said post-done here."""
    d = host_rung(tmp_path, rescore=False)
    rs = subprocess.run([sys.executable, os.path.join(GATE, "rs_score.py"), str(tmp_path / "missing.pt"), str(d / "rs" / "npz"),
                         str(d / "rs" / "scored.jsonl"), str(d / "res.jsonl")], cwd=ROOT, capture_output=True, text=True,
                        env=dict(os.environ, PYTHONPATH=ROOT))
    assert rs.returncode == 1 and "Traceback" in rs.stderr
    (d / "rs" / "score.log").write_text(rs.stdout + rs.stderr)          # host_gate.sh: > $D/rs/score.log 2>&1
    assert not (d / "rs" / "scored.jsonl").exists() and not (d / "rs" / V.COUNT).exists()
    rc, done = verdict(d, rs.returncode)
    assert rc == 1 and done.startswith("post-failed: ") and "post-done" not in done
    assert "rs_score rc=1" in done and "missing.pt" in done
    assert "verdict" in (d / "post.log").read_text()
    monkeypatch.setattr(V, "ssh", OneHost(d))
    monkeypatch.setattr(V.time, "sleep", lambda s: None)
    with pytest.raises(SystemExit) as e:
        V.post_level(["hosta"], "v7", "easy", 0)
    assert "rs_score rc=1" in str(e.value)
    dest = pulled(tmp_path, {"hosta": d})
    with pytest.raises(SystemExit) as e:
        V.bot_values(dest, "easy")
    assert "0 of 2" in str(e.value) and "rescore 2" in str(e.value)
    vals, rows, cov = V.bot_values(dest, "easy", partial=True)
    assert (cov["k"], cov["n"], cov["skip"]) == (0, 2, {"hosta": [3, 4]}) and vals == {}


def test_an_rs_score_short_of_rows_raises_and_writes_nothing(tmp_path):
    """rs_score's own check: a game with a kept decision without its row stops it (rc 1) before anything is written."""
    out = tmp_path / "scored.jsonl"
    rows = [dict(ROW, file="g3_1.npz", frame=0), dict(ROW, file="g4_1.npz", frame=0)]
    with pytest.raises(SystemExit) as e:
        RS.write_scored(str(out), rows, {"g3_1.npz": 1, "g4_1.npz": 2}, {"model_md5": "m5"})
    assert "g4_1.npz', 1, 2" in str(e.value) and "nothing written" in str(e.value)
    assert sorted(os.listdir(tmp_path)) == []


@pytest.mark.parametrize("rows,expect,ok", [
    ([("g3_1.npz", 2), ("g4_1.npz", 1)], {"g3_1.npz": 2, "g4_1.npz": 1}, True),
    ([("g3_1.npz", 2)], {"g3_1.npz": 2, "g4_1.npz": 1}, False),                 # a game with no rows
    ([("g3_1.npz", 3), ("g4_1.npz", 1)], {"g3_1.npz": 2, "g4_1.npz": 1}, False),  # a decision scored twice
    ([("g3_1.npz", 2), ("g9_1.npz", 1)], {"g3_1.npz": 2}, False),               # rows of a file it was not given
    ([], {"g3_1.npz": 0}, True)])                                                # a game without kept decisions
def test_check_rows(rows, expect, ok):
    rr = [{"file": f} for f, n in rows for _ in range(n)]
    if ok:
        RS.check_rows(rr, expect)
    else:
        with pytest.raises(SystemExit):
            RS.check_rows(rr, expect)


def test_write_scored_writes_the_rows_as_before_and_their_count(tmp_path):
    """the rows' bytes are the old writer's (a json line each), the count names every file; no temporary file is left, and the count
    of an earlier run is replaced."""
    out = tmp_path / "scored.jsonl"
    (tmp_path / V.COUNT).write_text('{"files": {"g1_1.npz": 9}}')
    rows = [dict(ROW, file="g3_1.npz", frame=i) for i in range(3)]
    RS.write_scored(str(out), rows, {"g3_1.npz": 3}, {"model_md5": "m5", "left_out": ["g5_1.npz"]})
    old = tmp_path.parent / (tmp_path.name + "_old.jsonl")
    with open(old, "w") as fo:                                       # the writer before 4 Nov
        for r in rows:
            fo.write(json.dumps(r) + "\n")
    assert out.read_bytes() == old.read_bytes()
    c = json.loads((tmp_path / V.COUNT).read_text())
    assert (c["rows"], c["files"], c["left_out"], c["model_md5"]) == (3, {"g3_1.npz": 3}, ["g5_1.npz"], "m5")
    assert sorted(os.listdir(tmp_path)) == [V.COUNT, "scored.jsonl"]


def test_the_count_has_one_name():
    assert os.path.basename(RS.count_path("/scratch/x/rs/scored.jsonl")) == PV.COUNT == V.COUNT


# ------------------------------------------------------------------------------------------------ post_verdict.py: post-done only when whole

def test_whole_is_post_done(tmp_path):
    d = host_rung(tmp_path, games=(3, 4, 5), unfinished=(5,))       # g5: no RES row, left out by rs_score, still traced
    rc, done = verdict(d, 0)
    assert rc == 0 and done.splitlines()[0] == "post-done"
    info = json.loads(done.splitlines()[1])
    assert (info["replays"], info["games"], info["traces"], info["npz"], info["rows"], info["left_out"]) == (3, 3, 3, 3, 4, 1)
    assert info["rs_score_md5"] == "r5" and info["model_md5"] == "m5"


def cut_rows(d):
    p = d / "rs" / "scored.jsonl"
    p.write_bytes(p.read_bytes()[:-40])                             # a copy cut short: the last row is half a line


def drop_count(d):
    os.remove(d / "rs" / V.COUNT)                                    # rows of code before 4 Nov (no count), or a count not written


def add_npz(d):
    (d / "rs" / "npz" / "g8_1.npz").write_bytes(b"npz")              # an npz rs_score never saw


def drop_trace(d):
    os.remove(d / "trace" / "bot_rce4_28294085.json")


def drop_npz(d):
    os.remove(d / "rs" / "npz" / "g4_1.npz")


@pytest.mark.parametrize("spoil,why", [(cut_rows, "files with other rows than rs_score counted"), (drop_count, "without writing"),
                                       (add_npz, "neither scored nor left out"), (drop_trace, "without their edge trace"),
                                       (drop_npz, "without their engine re-simulation")])
def test_anything_short_is_post_failed(tmp_path, spoil, why):
    d = host_rung(tmp_path)
    spoil(d)
    rc, done = verdict(d, 0)
    assert rc == 1 and done.startswith("post-failed: ") and why in done


def test_no_replays_is_post_failed(tmp_path):
    d = host_rung(tmp_path, games=())
    assert verdict(d, 0)[1].startswith("post-failed: ") and "no replays" in verdict(d, 0)[1]


def test_host_gate_post_writes_its_verdict_with_post_verdict():
    """host_gate.sh's post step: post_verdict.py checked before the step and run with rs_score's rc after it; no post-done of its own."""
    sh = open(os.path.join(GATE, "host_gate.sh"), encoding="utf-8").read()
    post = sh.split("elif [ $CMD = post ]", 1)[1].split("elif [ $CMD = pl ]", 1)[0]
    pre, after = post.split("rs_score.py $MODEL", 1)
    assert "$HERE/post_verdict.py" in pre and "post_verdict.py $D $RC" in after
    assert "RC=$?" in after.split("post_verdict.py $D $RC")[0]
    assert "echo post-done" not in post
    assert "post_verdict.py" in V.gate_tools(V.TOOLS)


# ------------------------------------------------------------------------------------------------ the gate: whole re-scores only

def test_rows_without_their_count_are_no_rescore(tmp_path, light):
    """a host's rows of code before 4 Nov (no count) score none of its games; another host's whole re-score does."""
    a, b = host_rung(tmp_path / "a"), host_rung(tmp_path / "b", games=(6,))
    drop_count(a)
    dest = pulled(tmp_path, {"hosta": a, "hostc": b})
    with pytest.raises(SystemExit) as e:
        V.bot_values(dest, "easy")
    assert "1 of 3" in str(e.value) and "hosta: 2 of 2" in str(e.value)
    vals, rows, cov = V.bot_values(dest, "easy", partial=True)
    assert cov["skip"] == {"hosta": [3, 4]} and len(vals["lowprob_picks"]["strict"]) == 1


def test_a_cut_short_copy_is_no_rescore_of_its_last_game(tmp_path, light):
    d = host_rung(tmp_path)
    cut_rows(d)
    dest = pulled(tmp_path, {"hosta": d})
    assert V.coverage(dest)["hosta"]["no_rescore"] == [4]
    rescored, rows = V.rescore(os.path.join(dest, "hosta"))
    assert rescored == {"g3"} and len(rows) == 2


def test_a_pull_replaces_what_an_earlier_pull_left(tmp_path, light):
    """the earlier pull's whole re-score stays local; this time the host's rs_score failed (no rows): the pulled folder has none, and
    the gate refuses. A host ssh does not reach stops the pull and keeps its folder."""
    d = host_rung(tmp_path)
    dest = str(tmp_path / "pulled" / "easy")
    shutil.copytree(d, os.path.join(dest, "hosta"))                 # an earlier pull
    for f in ("scored.jsonl", V.COUNT):
        os.remove(d / "rs" / f)                                      # this run's rs_score raised

    def fetch(h, base, files, into):
        assert f"rs/{V.COUNT}" in files.split() and base.endswith("/v7/easy")
        for x in ("res.jsonl", "work", "trace", "rs"):
            src = d / x
            (shutil.copytree if src.is_dir() else shutil.copy)(src, os.path.join(into, x))
        return 2                                                     # tar: some of the files were not there
    V.pull(["hosta"], "v7", "easy", dest, fetch=fetch)
    assert not os.path.exists(os.path.join(dest, "hosta", "rs", "scored.jsonl")) and not os.path.exists(os.path.join(dest, "hosta.pull"))
    with pytest.raises(SystemExit):
        V.bot_values(dest, "easy")
    with pytest.raises(SystemExit) as e:
        V.pull(["hosta"], "v7", "easy", dest, fetch=lambda h, base, files, into: 255)
    assert "rc 255" in str(e.value) and os.path.isfile(os.path.join(dest, "hosta", "res.jsonl"))
