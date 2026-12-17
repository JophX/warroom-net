"""(4 Nov) train --top-cut: stage 3 under another player cut for one run (the user on Q38: "use a larger, looser set",
docs/QUESTIONS.md d51957e). bot.dataset.top_cut_stage3 must give the manifest's own stage 3 at the manifest's cut, and
the Q38 numbers at 1600 / 200 / 5, with the manifest's split kept.

    C:\\Python311\\python -m pytest tests/test_top_cut_4nov.py -q
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import types

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import dataset  # noqa: E402

DATA = r"C:\WarRoomBot\data\x_stage1_e1x\out"
INDEX_V6 = r"C:\WarRoomBot\data\x_stage1_e1x\modal_up\index_v6.json"      # the training index (Modal /data/index_v6.json)
O3 = "!1v1 cxn 3 oils"


# ------------------------------------------------------------------------------------------------ synthetic
def rec(gid, slot, player, split="train", stages=(2,), won=False, n=10):
    return {f"{gid}_{slot}.npz": {"gid": str(gid), "slot": slot, "player": player, "split": split, "stages": list(stages),
                                  "won": won, "decisions": n, "weights": {str(s): 1.0 for s in stages}}}


@pytest.fixture
def toy(tmp_path, monkeypatch):
    sk = {"1": {"rating": 1600, "rd": 199, "games": 5},      # on every boundary: in
          "2": {"rating": 1599.9, "rd": 50, "games": 50},    # rating just under: out
          "3": {"rating": 1800, "rd": 200, "games": 50},     # rd not < 200: out
          "4": {"rating": 1800, "rd": 50, "games": 4},       # too few games: out
          "5": {"rating": 2000, "rd": 50, "games": 40},      # in
          "6": {"rating": 2000, "rd": 50, "games": 40}}      # in, but held out (val_player)
    p = tmp_path / "skill.json"
    p.write_text(json.dumps({"players": sk}), encoding="utf-8")
    monkeypatch.setattr(dataset, "SKILL", str(p))
    index = {"10": {"map": O3, "players": [{"id": 1}, {"id": 5}], "dur": 600},
             "11": {"map": O3, "players": [{"id": 2}, {"id": 3}], "dur": 600},
             "12": {"map": O3, "players": [{"id": 4}, {"id": 5}], "dur": 600},
             "13": {"map": "!1v1 cxn", "players": [{"id": 5}, {"id": 1}], "dur": 600},     # CXN family, not 3 oils
             "14": {"map": O3, "players": [{"id": 5}, {"id": 1}], "dur": 600},             # 3 oils, but in stage 1 only
             "15": {"map": O3, "players": [{"id": 6}, {"id": 5}], "dur": 600},
             "16": {"map": O3, "players": [{"id": 5}, {"id": 1}], "dur": 600},             # already in stage 3
             "17": {"map": O3, "players": [{"id": 1}, {"id": 5}], "dur": 600}}
    files = {}
    files.update(rec(10, 0, 1, won=True)); files.update(rec(10, 1, 5))
    files.update(rec(11, 0, 2)); files.update(rec(11, 1, 3, won=True))
    files.update(rec(12, 0, 4)); files.update(rec(12, 1, 5, won=True))
    files.update(rec(13, 0, 5)); files.update(rec(13, 1, 1))
    files.update(rec(14, 0, 5, stages=(1,))); files.update(rec(14, 1, 1, stages=(1,)))
    files.update(rec(15, 0, 6, split="val_player")); files.update(rec(15, 1, 5, split="unused"))
    files.update(rec(16, 0, 5, stages=(2, 3), split="val_game", won=True)); files.update(rec(16, 1, 1, stages=(2, 3), split="val_game"))
    files.update(rec(17, 0, None))                                                       # no player id
    man = {"files": files, "options": {"player_cap": 0.0, "cap_by_stage": {"1": 0.0, "2": 0.0, "3": 0.05}, "by_time": False},
           "split_counts": {}, "excluded": [], "git": "toy00000", "exe_md5": "toy00000"}
    return man, index


def test_cut_boundaries_maps_and_stages(toy):
    man, index = toy
    use, w = dataset.top_cut_stage3(man, (1600, 200, 5), index)
    assert sorted(use) == ["10_0.npz", "10_1.npz", "12_1.npz", "15_0.npz", "15_1.npz", "16_0.npz", "16_1.npz"]
    assert {k: use[k]["split"] for k in use} == {k: man["files"][k]["split"] for k in use}       # the manifest's split, kept
    assert set(w) == set(use)


def test_weights_are_build_manifests(toy):
    man, index = toy
    use, w = dataset.top_cut_stage3(man, (1600, 200, 5), index)
    games = {g: {"players": [p["id"] for p in index[g]["players"]], "dur": 600} for g in ("10", "12", "15", "16")}
    ref = dataset.game_weights(games, 0.05, False)
    assert w == {k: round(ref[man["files"][k]["gid"]], 6) for k in use}


def test_apply_manifest_top_cut(toy, monkeypatch, capsys):
    man, index = toy
    monkeypatch.setattr(dataset, "check_manifest", lambda d, verify_files=True: man)
    monkeypatch.setattr(dataset, "load_index", lambda: index)
    from bot import style
    monkeypatch.setattr(style, "set_held_out_players", lambda held: None)       # no toy players in the process's style state
    files, train, vg, vp, wts = dataset.apply_manifest("D", [], stage=3, top_cut=(1600, 200, 5))
    b = lambda xs: sorted(os.path.basename(x) for x in xs)
    assert b(train) == ["10_0.npz", "10_1.npz", "12_1.npz"]
    assert b(vg) == ["16_0.npz", "16_1.npz"] and b(vp) == ["15_0.npz"]          # unused 15_1 is in no set
    out = capsys.readouterr().out
    assert "at the cut rating >= 1600, rd < 200, >= 5 games" in out and "train 3 files / 30 decisions" in out
    _, train_w, _, _, _ = dataset.apply_manifest("D", [], stage=3, winners_only=True, top_cut=(1600, 200, 5))
    assert b(train_w) == ["10_0.npz", "12_1.npz"]
    assert "stage 3 winners at the cut" in (out := capsys.readouterr().out) and "train 2 files / 20 decisions" in out
    with pytest.raises(ValueError):
        dataset.apply_manifest("D", [], stage=2, top_cut=(1600, 200, 5))


@pytest.mark.parametrize("stage,top_cut", [(2, None), (3, None), (3, (1600, 200, 5))])
@pytest.mark.parametrize("winners", [False, True])
@pytest.mark.parametrize("max_val", [200, 1])
def test_summary_line_counts_the_sets_returned(toy, monkeypatch, capsys, stage, top_cut, winners, max_val):
    """(4 Nov) The line 'stage N [winners]: manifest OK ... train F files / D decisions, val by game ..., val by player ...'
    counts the sets apply_manifest returns, after the winners filter and the held-out cap. The hosta check of --top-cut
    --won-only printed 'train 30 files / 11553 decisions' while it trained on 21 files / 8405 (the stage's whole train set:
    the manifest's split_counts, which no filter touches)."""
    man, index = toy
    man["split_counts"] = {"2": {"train": {"files": 99, "decisions": 999}}}      # stale on purpose: the line must not read it
    monkeypatch.setattr(dataset, "check_manifest", lambda d, verify_files=True: man)
    monkeypatch.setattr(dataset, "load_index", lambda: index)
    from bot import style
    monkeypatch.setattr(style, "set_held_out_players", lambda held: None)
    _, tr, vg, vp, _ = dataset.apply_manifest("D", [], max_val=max_val, stage=stage, winners_only=winners, top_cut=top_cut)
    out = capsys.readouterr().out
    dec = lambda xs: sum(man["files"][os.path.basename(x)]["decisions"] for x in xs)
    assert (f"train {len(tr)} files / {dec(tr)} decisions, val by game {len(vg)} / {dec(vg)}, val by player {len(vp)} / {dec(vp)} "
            in out), out
    assert out.startswith(f"stage {stage} winners") == winners
    assert all(man["files"][os.path.basename(x)]["won"] for x in tr) or not winners


def test_stage_23_game_missing_from_the_index_raises(toy):
    man, index = toy
    del index["13"]                    # a stage-2 game off STAGES[3]'s maps: still raises (its map is unknown)
    with pytest.raises(RuntimeError, match="not in the index"):
        dataset.top_cut_stage3(man, (1600, 200, 5), index)
    del man["files"]["13_0.npz"], man["files"]["13_1.npz"]
    dataset.top_cut_stage3(man, (1600, 200, 5), index)
    del index["14"]                    # stage 1 only: not looked up
    dataset.top_cut_stage3(man, (1600, 200, 5), index)


def test_top_cut_runs_with_bot_alone(toy, tmp_path):
    """The trainer's machines have bot/ and nothing else of the repo (bot/modal_train.py ships bot/ alone; hosta runs git
    archives). 4 Nov: the first hosta check of --top-cut stopped at start with ModuleNotFoundError: No module named
    'warroom' (load_index_players -> _online). apply_manifest(top_cut) here runs in such a process, through
    check_manifest and the index from WARROOM_INDEX, as the trainer calls it."""
    man, index = toy
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    wr, data, voc = tmp_path / "wr", tmp_path / "data", tmp_path / "vocab"
    shutil.copytree(os.path.join(root, "bot"), wr / "bot", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    data.mkdir(); voc.mkdir()
    (voc / "templates.json").write_text("{}", encoding="utf-8")
    md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()
    for k, m in man["files"].items():
        (data / k).write_bytes(k.encode())
        m["md5"] = md5(data / k)
    man.update(vocab_md5={"templates": md5(voc / "templates.json")}, split_counts={"3": {}}, stages={"3": {}})
    (data / dataset.MANIFEST).write_text(json.dumps(man), encoding="utf-8")
    (tmp_path / "index.json").write_text(json.dumps({"games": index}), encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith("WARROOM_")}
    env.update(PYTHONPATH=str(wr), PYTHONDONTWRITEBYTECODE="1", WARROOM_INDEX=str(tmp_path / "index.json"),
               WARROOM_SKILL=str(tmp_path / "skill.json"), WARROOM_VOCAB=str(voc), WARROOM_TRAINER=str(tmp_path / "trainer"))
    code = ("import importlib.util, json, os, sys\n"
            "assert importlib.util.find_spec('warroom') is None, 'warroom is importable: not a bot-alone process'\n"
            "from bot import dataset\n"
            "b = lambda xs: sorted(os.path.basename(x) for x in xs)\n"
            "_, tr, vg, vp, w = dataset.apply_manifest(sys.argv[1], [], stage=3, top_cut=(1600, 200, 5))\n"
            "_, tw, _, _, _ = dataset.apply_manifest(sys.argv[1], [], stage=3, winners_only=True, top_cut=(1600, 200, 5))\n"
            "print(json.dumps({'train': b(tr), 'vg': b(vg), 'vp': b(vp), 'won': b(tw), 'warroom': 'warroom' in sys.modules}))\n")
    r = subprocess.run([sys.executable, "-c", code, str(data)], cwd=str(wr), env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-4000:]
    assert json.loads(r.stdout.strip().splitlines()[-1]) == {"train": ["10_0.npz", "10_1.npz", "12_1.npz"], "vg": ["16_0.npz", "16_1.npz"],
                                                            "vp": ["15_0.npz"], "won": ["10_0.npz", "12_1.npz"], "warroom": False}


def test_trainer_refuses_top_cut_off_stage_3():
    from bot import imitate
    for st in (None, 1, 2):
        a = types.SimpleNamespace(stage=st, stream=True, top_cut=[1600.0, 200.0, 5.0], init="", lr=None, won_only=False)
        with pytest.raises(SystemExit, match="--top-cut"):
            imitate.check_stage(a)
    assert "top_cut" in imitate.TRAIN_RECORD and "top_cut_md5" in imitate.TRAIN_RECORD


# ------------------------------------------------------------------------------------------------ the real manifest
@pytest.fixture(scope="module")
def real():
    p = os.path.join(DATA, dataset.MANIFEST)
    if not (os.path.isfile(p) and os.path.isfile(dataset.SKILL) and os.path.isfile(INDEX_V6)):
        pytest.skip("the PC's stage-1 extraction, skill.json and index_v6.json")
    with open(p, encoding="utf-8") as f:
        man = json.load(f)
    with open(INDEX_V6, encoding="utf-8") as f:
        index = json.load(f)["games"]
    return man, index


def test_manifest_cut_is_the_manifests_stage_3(real):
    man, index = real
    use, w = dataset.top_cut_stage3(man, (dataset.TOP_RATING, dataset.TOP_RD, dataset.TOP_GAMES), index)
    s3 = {k: m for k, m in man["files"].items() if 3 in m["stages"]}
    assert sorted(use) == sorted(s3) and len(s3) == 66
    assert max(abs(w[k] - s3[k]["weights"]["3"]) for k in s3) < 2e-6


def test_q38_cut(real):
    man, index = real
    use, _ = dataset.top_cut_stage3(man, (1600, 200, 5), index)
    tr = [m for m in use.values() if m["split"] == "train"]
    won = [m for m in tr if m["won"]]
    # docs/QUESTIONS.md Q38 and docs/STAGE_MIX_4NOV.md (b2)/(c2): 86 train seats / 33,793 decisions, winners 55 / 21,599
    assert (len(tr), sum(m["decisions"] for m in tr)) == (86, 33793)
    assert (len(won), sum(m["decisions"] for m in won)) == (55, 21599)
    assert {k for k, m in man["files"].items() if 3 in m["stages"]} <= set(use)
    assert all(index[str(m["gid"])]["map"] == O3 for m in use.values())
