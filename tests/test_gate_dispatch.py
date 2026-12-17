"""bot/gate_dispatch.py: a game's tasks pick THAT game's replay (5 Nov bench: game 1 took rce11_*.rep because the glob rc[a-z]*1_ matched both)."""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bot import gate_dispatch as GD  # noqa: E402


class FakeV:
    HOME_GATE = "/scratch/user/gate"
    USER = "user"

    @staticmethod
    def level_dir(l):
        return l


def bpath(p):
    p = str(p).replace("\\", "/")
    return "/" + p[0].lower() + p[2:] if len(p) > 2 and p[1] == ":" else p


def mk(tmp_path):
    g = GD.GateDispatch(FakeV, ["h"], "t", "easy", 3, "", "", "bash tg", True, runner=object())
    g.D = bpath(tmp_path)
    g.owner = {i: "h" for i in range(30)}
    return g


def test_replay_of_game_1_is_not_game_11(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    for n in (1, 11, 21, 111, 2, 12):
        (work / f"rce{n}_5e0fea1a.rep").write_text("x")
    g = mk(tmp_path)
    for game in (1, 2, 11, 12):
        out = subprocess.run(["bash", "-c", g._rep_var("h", game) + 'echo "$REP"'], capture_output=True, text=True).stdout.strip()
        assert out.endswith(f"/work/rce{game}_5e0fea1a.rep"), (game, out)
        gl = subprocess.run(["bash", "-c", f"cd {bpath(tmp_path)} && ls {g.rep_glob(game)}"], capture_output=True, text=True).stdout.split()
        assert gl == [f"work/rce{game}_5e0fea1a.rep"], (game, gl)


def test_trace_final_check_is_per_game(tmp_path):
    (tmp_path / "trace").mkdir()
    (tmp_path / "trace" / "bot_rce11_aa.json").write_text("{}")
    g = mk(tmp_path)
    t = g.trace_task(1)
    assert subprocess.run(["bash", "-c", t.final_check("h")]).returncode != 0      # only game 11's trace is there
    (tmp_path / "trace" / "bot_rce1_aa.json").write_text("{}")
    assert subprocess.run(["bash", "-c", t.final_check("h")]).returncode == 0


# ---- --sprt: games are scored as they finish, the decision aborts the dispatcher, a never-played game is replaced and not scored
class SprtV(FakeV):
    @staticmethod
    def row_failed(r):
        return bool(r.get("failed")) or ("sent" in r and ((r.get("length_s") or 0) < 60 or not r.get("sent")))


class RowRunner:
    def __init__(self, rows):
        self.rows = rows

    def quick(self, host, script, timeout=60):
        import json, re
        if "/frag/" not in script:      # res.jsonl of a host (existing_rows): nothing played yet
            return 0, ""
        g = int(re.search(r"g(\d+)\.res\.jsonl", script).group(1))
        return 0, json.dumps(self.rows[g]) + "\n"


class FakeDisp:
    stopped = False

    def abort(self):
        self.stopped = True


def test_sprt_scores_decides_and_replaces_invalid():
    from bot import sprt as SP
    from bot import dispatch as DD
    rows = {0: {"won": True, "length_s": 900, "sent": 50}, 1: {"won": None, "length_s": 0, "sent": 0}}
    rows.update({i: {"won": False, "length_s": 900, "sent": 50} for i in range(2, 60)})
    g = GD.GateDispatch(SprtV, ["h"], "t", "hard_nocheat+oil", 68, "", "", "bash tg", False, runner=RowRunner(rows),
                        sprt=SP.Sprt(0.10, cap=60), wave=4)
    g.disp = FakeDisp()
    first = g.sprt_start()
    assert [t.id for t in first] == ["game:0", "game:1", "game:2", "game:3"]
    new = []
    for t in first[:2]:
        t.owner_host = "h"
        new += g.sprt_final(t, True)
    assert g.sprt.n == 1 and g.sprt.w == 1                        # game 1 never played: not scored
    assert [x for x, _ in g.invalid] == [1] and len(new) == 2     # and replaced by a new game
    g.owner.update({i: "h" for i in range(60)})
    i = 2
    while not g.disp.stopped and i < 60:
        t = DD.Task(id=f"game:{i}", kind="game", cls="game", root="r", script=None, check=None)
        t.owner_host = "h"
        g.sprt_final(t, True)
        i += 1
    assert g.disp.stopped and g.sprt.decision == "H0" and g.sprt.n < 40


def test_sprt_reads_games_in_seed_order_not_finishing_order():
    """(5 Nov) the short games finish first; scored as they finished, 14 quick wins decided PASS before the long time-outs (game 0 here)
    came in (v7 round 2 r2mb12: 14/3/0 of 17 with a time-out and three long games left out). In seed order nothing is scored until
    game 0 is in, and the time-out counts."""
    from bot import sprt as SP
    from bot import dispatch as DD
    rows = {0: {"won": None, "length_s": 2400, "sent": 50}}
    rows.update({i: {"won": True, "length_s": 600, "sent": 50} for i in range(1, 40)})
    g = GD.GateDispatch(SprtV, ["h"], "t", "hard_nocheat+oil", 68, "", "", "bash tg", False, runner=RowRunner(rows),
                        sprt=SP.Sprt(0.53, cap=60), wave=30)
    g.disp = FakeDisp()
    g.sprt_start()

    def fin(i):
        t = DD.Task(id=f"game:{i}", kind="game", cls="game", root="r", script=None, check=None)
        t.owner_host = "h"
        return g.sprt_final(t, True)
    for i in range(1, 30):                                         # 29 wins finish while game 0 still plays
        fin(i)
    assert g.sprt.n == 0 and g.sprt.decision is None and len(g.held) == 29 and not g.disp.stopped
    fin(0)                                                          # the time-out comes in: 0, then the held 1.. are read in order
    assert g.scored and min(g.scored) == 0 and g.sprt.t == 1
    assert list(g.scored) == list(range(len(g.scored)))            # a prefix of the seeds, nothing skipped
    assert g.disp.stopped and g.sprt.decision == "H1"


def test_game_caps_per_host():
    """(5 Nov) --host-par: a dict sizes each host; an int every host; none = CAPS_GAME."""
    assert GD.game_caps({"hosta": 44}, ["hosta", "hostc"]) == {"hosta": 44, "hostc": GD.CAPS_GAME["hostc"]}
    assert GD.game_caps(7, ["hosta", "hostc"]) == {"hosta": 7, "hostc": 7}
    assert GD.game_caps(0, ["hosta", "zz"]) == {"hosta": GD.CAPS_GAME["hosta"], "zz": 11}


class HostsRunner:
    """res.jsonl of each host; a game's fragment row for the games that are played."""
    def __init__(self, res, rows=None):
        self.res, self.rows = res, rows or {}

    def quick(self, host, script, timeout=60):
        import json
        import re
        if "res.jsonl" in script and "/frag/" not in script:
            return 0, "\n".join(json.dumps(r) for r in self.res.get(host, [])) + "\n"
        g = int(re.search(r"g(\d+)\.res\.jsonl", script).group(1))
        return 0, json.dumps(self.rows[g]) + "\n"


def test_sprt_resume_does_not_replay_played_seeds_and_picks_rows_by_a_fixed_rule():
    """(5 Nov) a restarted/resubmitted SPRT job replayed every seed from 0 (19 of 29 seeds had two rows in rb_v7ab139_hard_c).  Now the seeds
    the tag already played go straight into the test, one row per seed by HOST_RANK (not by finish order or outcome)."""
    from bot import sprt as SP
    ok = lambda won, **k: dict({"won": won, "length_s": 900, "sent": 50}, **k)
    res = {"hosta": [ok(True, game=3), ok(True, game=1), ok(True, game=21)],            # hosta finished seed 21 first and won
           "hostd": [ok(False, game=21, adjudicated="decided"), ok(True, game=0)],
           "hostc": [ok(True, game=2), ok(True, game=2)]}                               # a replay on the same host: same row twice
    g = GD.GateDispatch(SprtV, ["hosta", "hostd", "hostc"], "t", "hard_nocheat+oil", 68, "", "", "bash tg", False, runner=HostsRunner(res),
                        sprt=SP.Sprt(0.53, cap=60), wave=4)
    g.disp = FakeDisp()
    first = g.sprt_start()
    assert set(g.have) == {0, 1, 2, 3, 21}
    assert g.have[21][0] == "hostd" and g.have[21][1]["won"] is False        # fixed host order, although hosta's row is first in time
    assert [t.id for t in first] == ["game:4", "game:5", "game:6", "game:7"]   # 0-3 are held, not replayed
    assert sorted(g.held) == [0, 1, 2, 3] or g.sprt.n == 4                       # fed to the test in seed order
    assert g.sprt.n + len(g.held) == 4 and g.sprt.w == 4


def test_game_tasks_never_get_backups():
    from bot import sprt as SP
    g = GD.GateDispatch(SprtV, ["h"], "t", "hard_nocheat+oil", 68, "", "", "bash tg", False, runner=HostsRunner({}), sprt=SP.Sprt(0.53, cap=60), wave=2)
    assert g.game_task(3).backup is False
