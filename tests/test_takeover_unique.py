"""Two take-over drills of the same pro game at once (bot/takeover_rl.make_drill -> warroom.trainer.make_takeover(unique=...)) must not share
a file: the staged replay, the ghost's order file and the drill json are each their own, and cleaning up one leaves the other whole.
No game and no engine data: the trainer's data/staging calls are replaced by small stand-ins, the files are real.

    python tests/test_takeover_unique.py      (or: python -m pytest tests/test_takeover_unique.py)
"""
from __future__ import annotations

import os
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def test_parallel_drills_do_not_clash():
    from warroom import trainer as tr
    from bot import takeover as TO, takeover_rl as TK
    import bot.imitate as IM
    tmp = tempfile.mkdtemp()
    data = {"players": [{"name": "A", "slot": 0, "i": 0, "faction": "USA", "side": "USA"},
                        {"name": "B", "slot": 1, "i": 1, "faction": "USA", "side": "USA"}],
            "end": 40 * 3600, "orders": {"0": [[1, 2]], "1": [[3, 4]]}, "groups": []}
    saved = (tr.root, tr._takeover_data, tr._stage_replay, tr.takeover_real, IM.game_index, TO.gamedata)
    try:
        tr.root = lambda: tmp
        tr._takeover_data = lambda app, key, rep: data
        tr.takeover_real = lambda *a, **k: []

        def stage(rep, name):
            dst = os.path.join(tr._dir("Replays", "warroom"), name)
            with open(dst, "w") as f:
                f.write("replay")
            return dst, SimpleNamespace(map_path="maps\\x")
        tr._stage_replay = stage
        IM.game_index = lambda: {"123": {"map": "m"}}
        TO.gamedata = lambda: None
        rep = os.path.join(tmp, "123.rep.gz")
        open(rep, "w").close()
        a = SimpleNamespace(takeover_src=tmp, takeover_limit_min=30)
        rec = {"gid": 123, "F0": 60 * 600, "F": 60 * 608, "name": "A", "slot": 0}
        with ThreadPoolExecutor(2) as ex:
            d1, d2 = [f.result() for f in [ex.submit(TK.make_drill, a, rec, "s1", "u1"), ex.submit(TK.make_drill, a, rec, "s2", "u2")]]
        for key in (lambda d: d["takeover"]["replay"], lambda d: d["ghosts"][0]["file"], lambda d: d["path"], lambda d: d["id"]):
            assert key(d1) != key(d2)
        stage_dir = tr._dir("Replays", "warroom")
        for d in (d1, d2):
            assert os.path.isfile(os.path.join(stage_dir, os.path.basename(d["takeover"]["replay"].replace("\\", os.sep))))
            assert os.path.isfile(d["ghosts"][0]["file"]) and os.path.isfile(d["path"])
        TK.cleanup(d1)
        assert not os.path.exists(d1["ghosts"][0]["file"]) and not os.path.exists(d1["path"])
        assert os.path.isfile(d2["ghosts"][0]["file"]) and os.path.isfile(d2["path"])
        assert os.path.isfile(os.path.join(stage_dir, os.path.basename(d2["takeover"]["replay"].replace("\\", os.sep))))
        TK.cleanup(d2)
    finally:
        tr.root, tr._takeover_data, tr._stage_replay, tr.takeover_real, IM.game_index, TO.gamedata = saved


if __name__ == "__main__":
    test_parallel_drills_do_not_clash()
    print("ok")
