"""5 Nov: an adjudicated game has no .rep (killed before the engine writes it); the output check and final_check must accept it, and still reject a game with neither."""
import json, subprocess, sys
from bot import gate_dispatch as GD


def run(cmd):
    return subprocess.run(["bash", "-c", cmd], capture_output=True, text=True).returncode


def _ad(tmp_path, row):
    (tmp_path / "merge").mkdir()
    (tmp_path / "merge" / "res.jsonl").write_text(json.dumps(row) + "\n")
    return str(tmp_path).replace("\\", "/")


def test_adjudicated_row_without_replay_passes_when_checkgame_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(GD, "GATE_PY", sys.executable.replace("\\", "/"))
    ad = _ad(tmp_path, {"game": 3, "adjudicated": "decided", "won": False, "frames": 100, "exit_code": -9})
    assert run(GD.adj_ok_cmd(3, ad, "false")) == 0


def test_played_out_game_without_replay_still_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(GD, "GATE_PY", sys.executable.replace("\\", "/"))
    ad = _ad(tmp_path, {"game": 3, "adjudicated": None, "won": False, "frames": 100})
    assert run(GD.adj_ok_cmd(3, ad, "false")) != 0


def test_failed_or_frameless_adjudicated_row_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(GD, "GATE_PY", sys.executable.replace("\\", "/"))
    ad = _ad(tmp_path, {"game": 3, "adjudicated": "stalemate", "frames": 0})
    assert run(GD.adj_ok_cmd(3, ad, "false")) != 0


def test_a_passing_checkgame_is_enough(tmp_path, monkeypatch):
    monkeypatch.setattr(GD, "GATE_PY", sys.executable.replace("\\", "/"))
    ad = _ad(tmp_path, {"game": 4, "frames": 5})
    assert run(GD.adj_ok_cmd(3, ad, "true")) == 0


def test_clean_quit_adjudicated_row_needs_its_replay(tmp_path, monkeypatch):
    """6 Nov: a clean-quit game (exe e1x2/aggro6) is ended by the engine, which writes the .rep; no replay then means a failed game, not a killed one."""
    monkeypatch.setattr(GD, "GATE_PY", sys.executable.replace("\\", "/"))
    ad = _ad(tmp_path, {"game": 3, "adjudicated": "decided", "won": False, "frames": 100, "clean_quit": True, "quit_s": 90.0, "exit_code": 0})
    assert run(GD.adj_ok_cmd(3, ad, "false")) != 0      # checkgame (row AND replay) failed -> no fallback
    assert run(GD.adj_ok_cmd(3, ad, "true")) == 0       # replay there -> ok


def test_clean_quit_fell_back_to_kill_is_still_accepted(tmp_path, monkeypatch):
    """The quit was sent but the engine did not exit in 120 s: eval_games kills it and writes clean_quit False; that row is the old killed one."""
    monkeypatch.setattr(GD, "GATE_PY", sys.executable.replace("\\", "/"))
    ad = _ad(tmp_path, {"game": 3, "adjudicated": "decided", "won": False, "frames": 100, "clean_quit": False, "quit_s": None, "exit_code": -9})
    assert run(GD.adj_ok_cmd(3, ad, "false")) == 0
