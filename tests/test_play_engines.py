"""(5 Nov, OPEN_WORK #17) the play-engine whitelist: e1x2 (clean quit) is accepted by name AND md5, a renamed or edited exe is not."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import preflight as PF  # noqa: E402


class FakeHasher:
    def __init__(self, md5):
        self._m = md5

    def md5(self, path):
        return self._m


def test_e1x2_listed_next_to_e1x():
    assert PF.PLAY_ENGINES["WarRoomTrainer_e1x.exe"] == "13eb14463851743286f210cf9246b355"
    assert PF.PLAY_ENGINES["WarRoomTrainer_e1x2.exe"] == "d626f172e93e76301296270b5a9829ea"
    assert set(PF.BTN_ENGINES) <= set(PF.PLAY_ENGINES)


def test_check_engine_name_and_md5(tmp_path):
    p = tmp_path / "WarRoomTrainer_e1x2.exe"
    p.write_bytes(b"x")
    assert PF.check_engine(FakeHasher(PF.BTN2_MD5), str(p), "play")[0]
    assert not PF.check_engine(FakeHasher(PF.BTN_MD5), str(p), "play")[0]        # e1x bytes under the e1x2 name
    q = tmp_path / "WarRoomTrainer_other.exe"
    q.write_bytes(b"x")
    assert not PF.check_engine(FakeHasher(PF.BTN2_MD5), str(q), "play")[0]       # right bytes, unlisted name


def test_aggro6_listed_and_e1x_unchanged():
    assert PF.PLAY_ENGINES["WarRoomTrainer_aggro6.exe"] == "2f6d6908fde402d45255bf60aa9dc909"
    assert PF.PLAY_ENGINES["WarRoomTrainer_e1x.exe"] == "13eb14463851743286f210cf9246b355" and PF.BTN_ENGINE == "WarRoomTrainer_e1x.exe"
