"""PC-COMMIT alarm (bot/progress.py): raised only when free commit (limit less used) is under 3 GB, once per episode.

Run: python -m unittest bot.test_progress_commit  (from C:\\Users\\you\\WarRoom)
"""
import unittest
from unittest import mock

from bot import progress

GB = 2**30


def ci(free_gb: float, limit_gb: float = 56.0) -> tuple[float, float, float]:
    """(used GB, limit GB, % used) as commit_info() returns them, for a given free commit."""
    used = limit_gb - free_gb
    return used, limit_gb, 100.0 * used / limit_gb


class CommitAlarm(unittest.TestCase):
    def setUp(self):
        progress._HYST.clear()
        self.patch = mock.patch.object(progress, "top_private", return_value=["a 1 9.0 GB", "b 2 4.0 GB", "c 3 1.0 GB"])
        self.top = self.patch.start()
        self.addCleanup(self.patch.stop)
        self.addCleanup(progress._HYST.clear)

    def test_high_percent_but_enough_free_is_quiet(self):
        # 95% used on a 56 GB limit leaves 2.8 GB free: under 3 GB, so it must raise (percent alone no longer decides)
        self.assertIsNone(progress.commit_alarm(ci(3.5), 0.0))
        self.assertIsNone(progress.commit_alarm(ci(3.5), 1000.0))
        # 90% used but 5.6 GB free: no alarm
        self.assertIsNone(progress.commit_alarm(ci(5.6), 2000.0))

    def test_under_three_gb_raises_only_after_hold(self):
        self.assertIsNone(progress.commit_alarm(ci(2.5), 100.0))                  # just went under: held
        self.assertIsNone(progress.commit_alarm(ci(2.5), 100.0 + progress.HOLD_FOR - 1))
        text = progress.commit_alarm(ci(2.5), 100.0 + progress.HOLD_FOR)
        self.assertIsNotNone(text)
        self.assertIn("free 2.5 GB", text)
        self.assertIn("top private:", text)

    def test_text_names_top_three_processes(self):
        progress.commit_alarm(ci(2.0), 0.0)
        text = progress.commit_alarm(ci(2.0), progress.HOLD_FOR + 1)
        self.assertIn("a 1 9.0 GB; b 2 4.0 GB; c 3 1.0 GB", text)
        self.top.assert_called_with(3)

    def test_once_per_episode_and_clears_with_margin(self):
        progress.commit_alarm(ci(2.0), 0.0)
        self.assertIsNotNone(progress.commit_alarm(ci(2.0), progress.HOLD_FOR))
        # still under 3 GB, and back over 3 GB but not yet 3.5 GB: stays raised (no flapping)
        self.assertIsNotNone(progress.commit_alarm(ci(3.2), 500.0))
        self.assertIsNotNone(progress.commit_alarm(ci(2.9), 510.0))
        # clears at COMMIT_FREE_MIN + COMMIT_CLEAR_GB
        self.assertIsNone(progress.commit_alarm(ci(3.5), 520.0))
        # a new episode needs the hold again
        self.assertIsNone(progress.commit_alarm(ci(2.0), 600.0))
        self.assertIsNotNone(progress.commit_alarm(ci(2.0), 600.0 + progress.HOLD_FOR))

    def test_unreadable_commit_is_none(self):
        self.assertIsNone(progress.commit_alarm(None, 0.0))

class TopPrivate(unittest.TestCase):
    def test_sorts_by_private_bytes_and_skips_denied(self):
        import psutil

        def proc(name, pid, priv=None, denied=False):
            p = mock.Mock(pid=pid, info={"name": name})
            if denied:
                p.memory_info.side_effect = psutil.AccessDenied(pid)
            else:
                p.memory_info.return_value = mock.Mock(private=priv)
            return p

        procs = [proc("small", 10, GB), proc("big", 11, 9 * GB), proc("system", 4, denied=True),
                 proc("mid", 12, 4 * GB), proc("tiny", 13, GB // 2)]
        with mock.patch.object(progress.psutil, "process_iter", return_value=procs):
            rows = progress.top_private(3)
        self.assertEqual(rows, ["big 11 9.0 GB", "mid 12 4.0 GB", "small 10 1.0 GB"])


if __name__ == "__main__":
    unittest.main()
