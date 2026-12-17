from bot import sprt as SP, v7_gate as G


def test_cancelled_sprt_does_not_claim_the_games_done_were_the_cap():
    sp = SP.Sprt(0.53, 0.15, 0.1, 0.1, 60, 60)
    sp.add(True) if hasattr(sp, "add") else None
    line = G.cancel_line(sp, 60)
    assert "of 60 games" in line and "game cap" not in line and "INCONCLUSIVE" not in line


def test_suspect_tag_reports_its_reason(tmp_path):
    assert G.suspect_reason(str(tmp_path)) == ""
    (tmp_path / "SUSPECT.txt").write_text("adjudicated losses were dropped\n")
    assert G.suspect_reason(str(tmp_path)) == "adjudicated losses were dropped"
