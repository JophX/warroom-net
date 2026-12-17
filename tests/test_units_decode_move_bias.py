"""(5 Nov, docs/V7_REGRESSION.md fixes A and B) the units pointer's "any" row rule and the move-only type bias.
A: the pointer may pick a row below its last pick, never a row twice, still ends; "asc" is the old rule, unchanged; the teacher
scores a drawn sequence with the rule it was drawn with (online.Scored, rs_score). B: bias 0 is the very tensor (play bit for bit)."""
import os, sys, types, unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from bot import imitate as I


def toy_net(d=4):
    """The four pointer parts unit_step_logits reads: keys = rows, query = ctx (ptr_in 0), so every step has the same logits.
    Rows: 0 = (0, 1, 0, 0), 1 = (0, 0, 1, 0), 2 = (1, 0, 0, 0); END key (0, 0, 0, 1). ctx (3, 2, 0, 1): row 2 > row 0 > END > row 1."""
    n = types.SimpleNamespace(d=d)
    n.unit_k = lambda e: e
    n.unit_q = lambda q: q
    n.ptr_in = lambda p: torch.zeros_like(p)
    n.end_key = torch.tensor([0.0, 0.0, 0.0, 1.0])
    for f in ("unit_step_logits", "unit_teacher", "unit_decode"):
        setattr(n, f, types.MethodType(getattr(I.Net, f), n))
    ents = torch.tensor([[[0.0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0]]])
    ctx = torch.tensor([[3.0, 2.0, 0.0, 1.0]]) * 2
    return n, ctx, ents


def rows(seq):
    return [int(x) for x in seq[0] if x >= 0]


class UnitsAny(unittest.TestCase):
    def setUp(self):
        self.n, self.ctx, self.ents = toy_net()
        self.um = torch.ones(1, 3, dtype=torch.bool)

    def test_asc_cuts_rows_below_the_first_pick(self):
        seq, _ = self.n.unit_decode(self.ctx, self.ents, self.um, greedy=True)
        self.assertEqual(rows(seq), [2])                  # row 2 first: rows 0 and 1 are below it, so END

    def test_any_picks_an_earlier_row_then_ends(self):
        seq, _ = self.n.unit_decode(self.ctx, self.ents, self.um, greedy=True, order="any")
        self.assertEqual(rows(seq), [2, 0])               # row 0 after row 2, then END (END > row 1)

    def test_no_row_twice_when_sampling(self):
        g = torch.Generator().manual_seed(0)
        for _ in range(300):
            seq, _ = self.n.unit_decode(self.ctx * 0.1, self.ents, self.um, gen=g, order="any")
            r = rows(seq)
            self.assertEqual(len(r), len(set(r)))
            self.assertGreaterEqual(len(r), 1)
            self.assertLessEqual(len(r), 3)

    def test_end_when_every_row_is_taken(self):
        ctx = torch.tensor([[1.0, 1.0, 1.0, -5.0]])           # END last at every step: all three rows, then END (forced)
        seq, _ = self.n.unit_decode(ctx, self.ents, self.um, greedy=True, order="any")
        self.assertEqual(sorted(rows(seq)), [0, 1, 2])

    def test_no_unit_able_gives_an_empty_order(self):
        seq, _ = self.n.unit_decode(self.ctx, self.ents, torch.zeros(1, 3, dtype=torch.bool), greedy=True, order="any")
        self.assertEqual(rows(seq), [])

    def test_asc_default_is_unchanged(self):
        g1, g2 = torch.Generator().manual_seed(3), torch.Generator().manual_seed(3)
        for _ in range(50):
            a, la = self.n.unit_decode(self.ctx * 0.2, self.ents, self.um, gen=g1)
            b, lb = self.n.unit_decode(self.ctx * 0.2, self.ents, self.um, gen=g2, order="asc")
            self.assertTrue(torch.equal(a, b) and torch.equal(la, lb))

    def test_teacher_scores_the_draw_with_its_rule(self):
        for order in ("asc", "any"):
            seq, lp = self.n.unit_decode(self.ctx, self.ents, self.um, greedy=True, order=order)
            r = rows(seq)
            lg, mk = self.n.unit_teacher(self.ctx, self.ents, self.um, seq[:, :len(r)], order=order)
            ls = torch.log_softmax(lg[0].float().masked_fill(~mk[0], -1e9), -1)
            score = ls[torch.arange(len(r) + 1), torch.tensor(r + [3])].sum()
            self.assertAlmostEqual(float(score), float(lp[0]), places=5, msg=order)
        # under "any" the teacher allows row 0 after row 2; under "asc" it does not
        _, mk_any = self.n.unit_teacher(self.ctx, self.ents, self.um, torch.tensor([[2, 0]]), order="any")
        _, mk_asc = self.n.unit_teacher(self.ctx, self.ents, self.um, torch.tensor([[2, 0]]))
        self.assertTrue(bool(mk_any[0, 1, 0]) and not bool(mk_asc[0, 1, 0]))
        self.assertFalse(bool(mk_any[0, 1, 2]))          # row 2, taken at step 0, is closed at step 1
        self.assertFalse(bool(mk_any[0, 2, 0]) or bool(mk_any[0, 2, 2]))

    def test_unknown_order_refused(self):
        with self.assertRaises(ValueError):
            self.n.unit_decode(self.ctx, self.ents, self.um, order="random")


class MoveBias(unittest.TestCase):
    def test_zero_is_the_same_tensor(self):
        tl = torch.randn(len(I.S.ORDERS))
        self.assertIs(I.move_biased(tl, 0.0), tl)

    def test_only_move_moves(self):
        tl = torch.randn(2, len(I.S.ORDERS))
        out = I.move_biased(tl, 1.39)
        d = tl - out
        mv = I.OT["move"]
        self.assertTrue(torch.allclose(d[:, mv], torch.full((2,), 1.39)))
        d[:, mv] = 0
        self.assertEqual(float(d.abs().max()), 0.0)
        self.assertFalse(torch.equal(tl, out))            # the input is not changed in place


if __name__ == "__main__":
    unittest.main()
