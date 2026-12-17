"""actor-speed-1212: --tpl-cache. bridge.templates() returns the same content cached or not, re-reads when the file changes, flag off by default."""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot import bridge as B, ladder  # noqa: E402


class TplCache(unittest.TestCase):
    def setUp(self):
        self.old = (ladder.TRAINER, B.TPL_CACHE)
        self.d = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.d, "UserData", "WarRoom"))
        self.f = os.path.join(self.d, "UserData", "WarRoom", "templates.json")
        ladder.TRAINER = self.d
        B._TPL.clear()

    def tearDown(self):
        ladder.TRAINER, B.TPL_CACHE = self.old
        B._TPL.clear()

    def w(self, v):
        with open(self.f, "w", encoding="utf-8") as fh:
            json.dump(v, fh)

    def test_default_off(self):
        self.assertFalse(self.old[1])

    def test_same_content_and_one_read(self):
        v = [["A", 100], ["B", 250]]
        self.w(v)
        off = B.templates()
        B.TPL_CACHE = True
        n = [0]
        orig = B._templates_read
        B._templates_read = lambda: (n.__setitem__(0, n[0] + 1), orig())[1]
        try:
            a, b, c = B.templates(), B.templates(), B.templates()
        finally:
            B._templates_read = orig
        self.assertEqual(a, off)
        self.assertEqual(a, v)
        self.assertIs(a, c)
        self.assertEqual(n[0], 1)

    def test_rewrite_is_read_again(self):
        B.TPL_CACHE = True
        self.w([["A", 1]])
        self.assertEqual(B.templates(), [["A", 1]])
        self.w([["A", 1], ["Longer", 22]])
        self.assertEqual(B.templates(), [["A", 1], ["Longer", 22]])


if __name__ == "__main__":
    unittest.main()
