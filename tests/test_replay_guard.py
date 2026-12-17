"""bot/replay_guard (4 Nov): a bat is written only for a replay that plays to the recorded end with 0 CRC mismatches and its sidecar.
The first two tests fail on the 4 Nov code (v7_gate copied the .rep alone; nothing played it on the PC before the bat existed)."""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bot import replay_guard as G  # noqa: E402

BAD = 'Simulating Replay "x.rep"\nWarRoom replay setup: x.rep sidecar=1\nCRC Mismatch in Frame 3100\nElapsed Time: 00:00 Game Time: 00:51/23:33\n'
GOOD = ('Simulating Replay "x.rep"\nWarRoom replay setup: x.rep sidecar=1 oil=1 nocheat=1 fair=0\n'
        'Elapsed Time: 00:05 Game Time: 10:00/23:33\nElapsed Time: 00:13 Game Time: 23:33/23:33\n')


def test_mismatch_output_is_refused():
    r = G.parse_output(BAD)
    assert r["mismatches"] == 1 and r["first_mismatch"] == 3100
    assert "Mismatch" in G.judge(r, 1413.9, True, True)


def test_missing_sidecar_is_refused_even_if_it_played():
    assert "sidecar" in G.judge(G.parse_output(GOOD), 1413.9, True, False)


def test_good_replay_passes_and_length_must_match():
    r = G.parse_output(GOOD)
    assert G.judge(r, 1413.9, True, True) is None
    assert "recorded game" in G.judge(r, 1300.0, True, True)


def test_truncated_replay_is_refused():
    r = G.parse_output(GOOD.replace("23:33/23:33", "12:00/23:33"))
    assert "did not play to its end" in G.judge(r, None, True, True)


def test_publish_writes_no_bat_when_check_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "TRAINER", str(tmp_path / "T"))
    os.makedirs(tmp_path / "T" / "UserData" / "Replays")
    (tmp_path / "a.rep").write_bytes(b"x")
    monkeypatch.setattr(G, "exe_for", lambda rep: "WarRoomTrainer_e1x.exe")      # no exe in the fake Trainer; the choice is tested below
    monkeypatch.setattr(G, "check_replay", lambda *a, **k: ("CRC Mismatch at frame 3100", {}))
    assert G.publish(str(tmp_path / "a.rep"), "a.rep", str(tmp_path / "bats"), "1. a.bat", 10.0)
    assert not (tmp_path / "bats" / "1. a.bat").exists()
    monkeypatch.setattr(G, "check_replay", lambda *a, **k: (None, {}))
    assert G.publish(str(tmp_path / "a.rep"), "a.rep", str(tmp_path / "bats"), "1. a.bat", 10.0) is None
    assert (tmp_path / "bats" / "1. a.bat").exists()


@pytest.mark.skipif(not os.path.isfile(r"C:\WarRoomBot\Trainer\WarRoomTrainer_e1x.exe"), reason="needs the PC Trainer")
def test_real_replay_without_sidecar_fails_with_it_passes(tmp_path):
    rep = r"C:\WarRoomBot\Trainer\UserData\Replays\v6_tc_base_gate_hard_g22_win.rep"
    if not os.path.isfile(rep + ".wr.json"):
        pytest.skip("replay not here")
    import shutil
    bare = tmp_path / "bare.rep"
    shutil.copyfile(rep, bare)
    assert "sidecar" in G.check_replay(str(bare), 1413.9)[0]
    assert G.check_replay(rep, 1413.9)[0] is None


def _trainer(tmp_path, monkeypatch, names):
    """a fake Trainer folder with fake exes and a preflight table that lists them by md5"""
    import hashlib
    from bot import preflight as PF
    t = tmp_path / "T"
    os.makedirs(t / "UserData" / "Replays", exist_ok=True)
    table = {}
    for n in names:
        (t / n).write_bytes(n.encode())
        table[n] = hashlib.md5(n.encode()).hexdigest()
    monkeypatch.setattr(G, "TRAINER", str(t))
    monkeypatch.setattr(PF, "PLAY_ENGINES", {**PF.PLAY_ENGINES, **table})
    monkeypatch.setattr(PF, "AGGRO_ENGINE", "WarRoomTrainer_aggro6.exe")
    monkeypatch.delenv("WARROOM_GUARD_EXE", raising=False)
    return t


def test_exe_comes_from_the_sidecar_not_the_environment(tmp_path, monkeypatch):
    """5 Nov: a hard_aggro replay (sidecar 'aggro') is replayed with the aggro exe by default; a plain one with e1x"""
    _trainer(tmp_path, monkeypatch, ["WarRoomTrainer_e1x.exe", "WarRoomTrainer_aggro6.exe"])
    a, b = str(tmp_path / "a.rep"), str(tmp_path / "b.rep")
    (tmp_path / "a.rep.wr.json").write_text('{"aggro": [{"slot": 2, "cfg": {}}], "version": 1}')
    (tmp_path / "b.rep.wr.json").write_text('{"aggro": [], "version": 1}')
    assert G.exe_for(a) == "WarRoomTrainer_aggro6.exe"
    assert G.exe_for(b) == "WarRoomTrainer_e1x.exe"
    assert G.exe_for(str(tmp_path / "none.rep")) == "WarRoomTrainer_e1x.exe"      # no sidecar (an easy game)


def test_env_override_cannot_pick_the_wrong_engine(tmp_path, monkeypatch):
    _trainer(tmp_path, monkeypatch, ["WarRoomTrainer_e1x.exe", "WarRoomTrainer_aggro6.exe"])
    a = str(tmp_path / "a.rep")
    (tmp_path / "a.rep.wr.json").write_text('{"aggro": [{"slot": 2}]}')
    monkeypatch.setenv("WARROOM_GUARD_EXE", "WarRoomTrainer_e1x.exe")
    with pytest.raises(ValueError, match="needs"):
        G.exe_for(a)
    monkeypatch.setenv("WARROOM_GUARD_EXE", "evil.exe")
    with pytest.raises(ValueError, match="PLAY_ENGINES"):
        G.exe_for(a)


def test_exe_with_the_wrong_md5_is_refused(tmp_path, monkeypatch):
    t = _trainer(tmp_path, monkeypatch, ["WarRoomTrainer_e1x.exe", "WarRoomTrainer_aggro6.exe"])
    (t / "WarRoomTrainer_aggro6.exe").write_bytes(b"another build")
    (tmp_path / "a.rep.wr.json").write_text('{"aggro": [{"slot": 2}]}')
    with pytest.raises(ValueError, match="md5"):
        G.exe_for(str(tmp_path / "a.rep"))
