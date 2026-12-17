"""The clean mid-game quit (exe e1x2): the sentinel order, the exe capability scan, the fall back to kill, and how adjudicated rows read."""
import os
import struct
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bot import adj_rows as R  # noqa: E402
from bot import bridge as B  # noqa: E402
from bot import obs_spec as S  # noqa: E402


def test_quit_order_is_one_order_with_the_sentinel_type():
    raw = B.QuitOrder().pack()
    assert len(raw) == len(B.Order().pack()) == struct.calcsize(B.ORDER_FMT)
    assert struct.unpack_from("<i", raw, 0)[0] == B.QUIT_SENTINEL == 0x51554954
    assert B.QUIT_SENTINEL not in B.ORDER.values()      # no real order type can be mistaken for it


def test_supports_quit_scans_the_exe(tmp_path):
    old, new = tmp_path / "old.exe", tmp_path / "new.exe"
    old.write_bytes(b"MZ" + b"x" * 100)
    new.write_bytes(b"MZ" + b"x" * 50 + B.QUIT_MARKER + b" requested at frame %u")
    assert not B.supports_quit(str(old)) and B.supports_quit(str(new))
    assert not B.supports_quit(str(tmp_path / "missing.exe"))


class FakeEnv:
    def __init__(self, fail=False):
        self.sent, self.fail = [], fail

    def act(self, orders):
        if self.fail:
            raise ConnectionResetError()
        self.sent.append(orders)


def test_request_quit_sends_the_sentinel_and_survives_a_closed_game():
    e = FakeEnv()
    assert B.request_quit(e) and isinstance(e.sent[0][0], B.QuitOrder)
    assert B.request_quit(FakeEnv(fail=True)) is False      # the caller then kills the game as before


def test_rows_of_a_clean_quit_have_a_replay_ending_at_the_quit_frame():
    killed = {"won": False, "length_s": 1200.0, "adjudicated": "decided", "adj_t": 1200.0}
    clean = dict(killed, clean_quit=True, quit_s=1215.5)
    assert not R.has_replay(killed) and R.has_replay(clean)
    assert R.expected_end_s(killed) == 1200.0 and R.expected_end_s(clean) == 1215.5
    assert R.expected_end_s(dict(killed, clean_quit=False, quit_s=None)) == 1200.0
