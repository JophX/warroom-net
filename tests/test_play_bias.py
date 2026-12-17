"""(5 Nov, docs/V7_REGRESSION.md round 2) the learned play biases: the per-type logit vector and the units pointer's END bias.
Off (None / 0) is the very tensor and the very draw (play bit for bit); on, the type vector moves only what the file says, the END
bias stops the pointer sooner (> 0) or later (< 0), the teacher scores a draw with the bias it was drawn with (online.Scored), and
bias_vectors.py pulls thin evidence toward 0 and keeps a well-measured ratio."""
import json, os, sys, tempfile, unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools", "v7_regression"))
import torch
from bot import imitate as I
from test_units_decode_move_bias import toy_net, rows


class TypeBias(unittest.TestCase):
    def test_off_is_the_same_tensor(self):
        tl = torch.randn(len(I.S.ORDERS))
        self.assertIs(I.type_biased(tl, None), tl)
        self.assertEqual(I.load_play_bias(None, "type"), (None, None))
        self.assertEqual(I.load_play_bias("", "end"), (None, None))

    def test_file_vector_lands_on_its_types(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "b.json")
            json.dump({"type": {"guard_position": 2.5, "move": -0.75}, "end": {"attack_object": 0.5}}, open(p, "w"))
            vec, src = I.load_play_bias(p, "type")
            end, _ = I.load_play_bias(p, "end")
            self.assertTrue(src.startswith("b.json md5 "))
            tl = torch.randn(3, len(I.S.ORDERS))
            out = I.type_biased(tl, vec)
            d_ = tl - out
            self.assertAlmostEqual(float(d_[0, I.OT["guard_position"]]), 2.5, places=5)
            self.assertAlmostEqual(float(d_[1, I.OT["move"]]), -0.75, places=5)
            d_[:, [I.OT["guard_position"], I.OT["move"]]] = 0
            self.assertEqual(float(d_.abs().max()), 0.0)
            self.assertEqual(end[I.OT["attack_object"]], 0.5)
            self.assertEqual(sum(1 for x in end if x), 1)

    def test_unknown_type_refused(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "b.json")
            json.dump({"type": {"guard_postion": 1.0}}, open(p, "w"))
            with self.assertRaises(ValueError):
                I.load_play_bias(p, "type")

    def test_repo_file_reads_from_the_root(self):
        vec, src = I.load_play_bias(os.path.join("tools", "v7_regression", "bias_ab139.json"), "type")
        self.assertEqual(len(vec), len(I.S.ORDERS))
        self.assertGreater(vec[I.OT["guard_position"]], 1.0)          # the bot's guard spam: lowered


class EndBias(unittest.TestCase):
    def setUp(self):
        self.n, self.ctx, self.ents = toy_net()
        self.um = torch.ones(1, 3, dtype=torch.bool)

    def test_zero_is_the_same_draw(self):
        for order in ("asc", "any"):
            g1, g2 = torch.Generator().manual_seed(5), torch.Generator().manual_seed(5)
            for _ in range(50):
                a, la = self.n.unit_decode(self.ctx * 0.2, self.ents, self.um, gen=g1, order=order)
                b, lb = self.n.unit_decode(self.ctx * 0.2, self.ents, self.um, gen=g2, order=order, end_bias=0.0)
                self.assertTrue(torch.equal(a, b) and torch.equal(la, lb))
        z = torch.zeros(1, 1, 4)
        c = torch.zeros(1, 1, dtype=torch.long)
        l0 = torch.full((1, 1), -1, dtype=torch.long)
        a, _ = self.n.unit_step_logits(self.ctx, self.ents, self.um, z, c, l0)
        b, _ = self.n.unit_step_logits(self.ctx, self.ents, self.um, z, c, l0, None, 0.0)
        self.assertTrue(torch.equal(a, b))

    def test_only_the_end_logit_moves(self):
        z = torch.zeros(1, 1, 4)
        c = torch.ones(1, 1, dtype=torch.long)
        l0 = torch.full((1, 1), -1, dtype=torch.long)
        a, ma = self.n.unit_step_logits(self.ctx, self.ents, self.um, z, c, l0)
        b, mb = self.n.unit_step_logits(self.ctx, self.ents, self.um, z, c, l0, None, 0.7)
        self.assertTrue(torch.equal(ma, mb))
        self.assertTrue(torch.allclose(b[..., 3] - a[..., 3], torch.tensor(0.7)))
        self.assertTrue(torch.equal(a[..., :3], b[..., :3]))

    def test_sign_stops_sooner_or_later(self):
        seq, _ = self.n.unit_decode(self.ctx, self.ents, self.um, greedy=True, order="any")
        self.assertEqual(rows(seq), [2, 0])
        seq, _ = self.n.unit_decode(self.ctx, self.ents, self.um, greedy=True, order="any", end_bias=50.0)
        self.assertEqual(rows(seq), [2])                  # END wins at once after the forced first unit
        seq, _ = self.n.unit_decode(self.ctx, self.ents, self.um, greedy=True, order="any", end_bias=-50.0)
        self.assertEqual(sorted(rows(seq)), [0, 1, 2])    # END last: every row, then END (forced)

    def test_teacher_scores_the_draw_with_its_bias(self):
        for order in ("asc", "any"):
            for eb in (-0.6, 0.0, 0.8):
                g = torch.Generator().manual_seed(11)
                seq, lp = self.n.unit_decode(self.ctx * 0.3, self.ents, self.um, gen=g, order=order, end_bias=eb)
                r = rows(seq)
                lg, mk = self.n.unit_teacher(self.ctx * 0.3, self.ents, self.um, seq[:, :len(r)], order=order, end_bias=eb)
                ls = torch.log_softmax(lg[0].float().masked_fill(~mk[0], -1e9), -1)
                score = ls[torch.arange(len(r) + 1), torch.tensor(r + [3])].sum()
                self.assertAlmostEqual(float(score), float(lp[0]), places=5, msg=f"{order} {eb}")


class Vectors(unittest.TestCase):
    def test_shrinks_thin_evidence_keeps_strong(self):
        import collections
        import bias_vectors as BV
        C = collections.Counter
        types = [t for t in I.S.ORDERS if t != "noop"]
        pro = C({t: 300 for t in types[:12]})
        bot = C({t: 600 for t in types[:12]})          # same shares as the pros for the first 12 types ...
        pro["guard_position"], bot["guard_position"] = 230, 7400       # ... guard 14x over-used: well measured
        pro["scatter"], bot["scatter"] = 2, 0                           # seen twice by the pros, never by the bot: thin
        pro["weapon"], bot["weapon"] = 0, 0
        typ, _ = BV.vectors((pro, C(), C()), (bot, C(), C()))
        raw_guard = __import__("math").log((7400.5 / sum(bot.values())) / (230.5 / sum(pro.values())))
        self.assertGreater(typ["guard_position"], 0.9 * raw_guard)
        raw_scatter = __import__("math").log((0.5 / sum(bot.values())) / (2.5 / sum(pro.values())))
        self.assertLess(abs(typ["scatter"]), 0.5 * abs(raw_scatter))     # thin: pulled more than half way to 0
        self.assertEqual(typ["weapon"], 0.0)


if __name__ == "__main__":
    unittest.main()
