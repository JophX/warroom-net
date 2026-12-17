"""4 Nov: the .rep.wr.json sidecar is mandatory wherever a replay is re-simulated (nocheat+oil drifts at ~frame 4200 without it)."""
import os, sys
import pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools", "gate"))
import sidecar_guard as SG


def test_levels(monkeypatch):
    monkeypatch.delenv("NEED_SIDECAR", raising=False)
    assert not SG.need_sidecar("easy")
    assert SG.need_sidecar("medium_nocheat+oil") and SG.need_sidecar("hard_nocheat+oil")
    monkeypatch.setenv("NEED_SIDECAR", "1")
    assert SG.need_sidecar("easy")


def test_missing_sidecar_fails_loudly(tmp_path):
    rep = tmp_path / "g1.rep"
    rep.write_bytes(b"x")
    dst = tmp_path / "x_g1.rep"
    with pytest.raises(SG.SidecarMissing):
        SG.stage(str(rep), str(dst), True)          # fails without the sidecar
    assert SG.stage(str(rep), str(dst), False) is False


def test_sidecar_is_copied_and_stale_one_removed(tmp_path):
    rep = tmp_path / "g1.rep"; rep.write_bytes(b"x")
    (tmp_path / "g1.rep.wr.json").write_text('{"a":1}')
    dst = tmp_path / "x_g1.rep"
    assert SG.stage(str(rep), str(dst), True)
    assert (tmp_path / "x_g1.rep.wr.json").read_text() == '{"a":1}'
    (tmp_path / "g1.rep.wr.json").unlink()
    assert SG.stage(str(rep), str(dst), False) is False and not (tmp_path / "x_g1.rep.wr.json").exists()
    gz = tmp_path / "g2.rep.gz"
    assert SG.sidecar_of(str(gz)).endswith("g2.rep.wr.json")


def test_length_rule():
    assert SG.length_problem({"game_time": [1500, 1501]}, 1500) is None
    assert "stopped" in SG.length_problem({"game_time": [60, 1500]}, 1500)      # the drifted ~60 s run
    assert "recorded" in SG.length_problem({"game_time": [60, 60]}, 1500)
    assert SG.length_problem({}, 1500)
