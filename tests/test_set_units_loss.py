"""(5 Nov, fix D) the units pointer's set loss (UNITS_LOSSES "set", Welleck et al. 2018's multiset loss) and history dropout.
The set loss: one-unit orders give exactly "stop"'s loss; a hand-computed two-unit order matches term by term; every order of the
label set is scored under the "any" rule; its per-step target is uniform over the free label rows (so the minimum puts equal mass on
them, the stop rate at the label's); the shuffle is a permutation per order. History dropout blanks the four inputs at rate p only."""
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torch.nn.functional as F
from bot import imitate as I
from test_units_decode_move_bias import toy_net


def stop_loss(lg, seq, m, sel, kw):
    """The existing "stop" loss on the same masked logits (pointer_loss with its targets)."""
    B, K1, L1 = lg.shape
    L = L1 - 1
    steps = torch.arange(K1).unsqueeze(0)
    tgt = torch.cat([seq, torch.full_like(seq[:, :1], -1)], 1)
    tgt = torch.where(steps < m.unsqueeze(1), tgt, torch.where(steps == m.unsqueeze(1), L, -100))
    return I.pointer_loss(lg, tgt, m, sel, kw, "stop")


class SetLoss(unittest.TestCase):
    def test_one_unit_orders_equal_stop(self):
        g = torch.Generator().manual_seed(0)
        B, L = 5, 6
        lg = torch.randn(B, 2, L + 1, generator=g)
        seq = torch.tensor([[3], [0], [5], [2], [1]])
        m = torch.ones(B, dtype=torch.long)
        sel = torch.ones(B, dtype=torch.bool)
        kw = torch.rand(B, generator=g) + 0.5
        self.assertAlmostEqual(float(I.set_pointer_loss(lg, seq, m, sel, kw)), float(stop_loss(lg, seq, m, sel, kw)), places=5)

    def test_two_units_by_hand(self):
        L = 3
        lg = torch.tensor([[[0.5, -1.0, 2.0, 0.1], [1.5, -0.3, -1e4, 0.7], [-1e4, 0.2, -1e4, 1.1]]])   # (1, 3 steps, L+1)
        seq = torch.tensor([[2, 0]])           # the set {0, 2}, drawn 2 then 0
        m = torch.tensor([2])
        lp = torch.log_softmax(lg, -1)[0]
        p_end = lp[:, L].exp()
        want = (-(lp[0, 0] + lp[0, 2]) / 2 - torch.log1p(-p_end[0])        # step 0: free {0, 2}; continue
                - lp[1, 0] - torch.log1p(-p_end[1])                          # step 1: free {0}; continue
                - 2 * lp[2, L]) / 3                                          # step 2: END and stop; 3 steps
        got = I.set_pointer_loss(lg, seq, m, torch.tensor([True]), torch.ones(1))
        self.assertAlmostEqual(float(got), float(want), places=4)

    def test_rows_without_units_and_padding_add_nothing(self):
        L = 4
        g = torch.Generator().manual_seed(1)
        lg = torch.randn(2, 4, L + 1, generator=g)
        seq = torch.tensor([[1, 3, 0], [2, -1, -1]])
        m = torch.tensor([3, 1])
        a = I.set_pointer_loss(lg, seq, m, torch.tensor([True, False]), torch.ones(2))
        b = I.set_pointer_loss(lg[:1], seq[:1], m[:1], torch.tensor([True]), torch.ones(1))
        self.assertAlmostEqual(float(a), float(b), places=5)
        lg2 = lg.clone()
        lg2[1] = torch.randn(4, L + 1)          # the unselected row's logits do not matter
        self.assertAlmostEqual(float(I.set_pointer_loss(lg2, seq, m, torch.tensor([True, False]), torch.ones(2))), float(a), places=5)

    def test_minimum_is_uniform_over_the_free_rows(self):
        """Free logits per step for the set {1, 3, 4} of 5 rows drawn 1, 3, 4: gradient descent ends with each choose step's mass
        spread evenly over its free label rows (step 0: 1, 3, 4; step 1: 3, 4), none on the others, and END only at the end."""
        L = 5
        logits = torch.zeros(1, 4, L + 1, requires_grad=True)
        opt = torch.optim.SGD([logits], lr=2.0)
        seq = torch.tensor([[1, 3, 4]])
        mask = torch.ones(1, 4, L + 1, dtype=torch.bool)
        mask[0, 0, L] = False                   # END needs one unit
        mask[0, 1, 1] = False                   # the "any" rule: rows taken before a step are closed
        mask[0, 2, [1, 3]] = False
        mask[0, 3, [1, 3, 4]] = False
        for _ in range(1500):
            loss = I.set_pointer_loss(logits.masked_fill(~mask, -1e4), seq, torch.tensor([3]), torch.tensor([True]), torch.ones(1))
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            p = torch.softmax(logits.masked_fill(~mask, -1e4)[0], -1)
        self.assertAlmostEqual(float(p[0, 1]), 1 / 3, delta=0.02)
        self.assertAlmostEqual(float(p[0, 3]), 1 / 3, delta=0.02)
        self.assertAlmostEqual(float(p[0, 4]), 1 / 3, delta=0.02)
        self.assertAlmostEqual(float(p[1, 3]), 0.5, delta=0.02)
        self.assertAlmostEqual(float(p[1, 4]), 0.5, delta=0.02)
        self.assertLess(float(p[0, L] + p[1, L] + p[2, L]), 0.05)
        self.assertGreater(float(p[3, L]), 0.95)

    def test_teacher_any_order_scores_every_permutation(self):
        """Through the toy pointer: under unit_teacher(order="any") every order of the set is allowed at every step (mask True on
        the row it picks), and the ascending teacher refuses a descending one."""
        n, ctx, ents = toy_net()
        um = torch.ones(1, 3, dtype=torch.bool)
        for seq in ([0, 1, 2], [2, 1, 0], [1, 2, 0], [2, 0, 1]):
            s = torch.tensor([seq])
            _, mk = n.unit_teacher(ctx, ents, um, s, order="any")
            self.assertTrue(all(bool(mk[0, k, r]) for k, r in enumerate(seq)), seq)
            self.assertTrue(bool(mk[0, 3, 3]))       # END after the whole set
        _, mk = n.unit_teacher(ctx, ents, um, torch.tensor([[2, 1, 0]]))
        self.assertFalse(bool(mk[0, 1, 1]))

    def test_shuffle_is_a_permutation_per_order(self):
        torch.manual_seed(0)
        seq = torch.tensor([[0, 4, 7, -1], [3, -1, -1, -1], [1, 2, 5, 6]])
        seen = set()
        for _ in range(200):
            s = I.shuffled_rows(seq)
            for a, b in zip(seq.tolist(), s.tolist()):
                k = sum(x >= 0 for x in a)
                self.assertEqual(sorted(b[:k]), sorted(x for x in a if x >= 0))
                self.assertTrue(all(x == -1 for x in b[k:]))
            seen.add(tuple(s[2].tolist()))
        self.assertGreater(len(seen), 15)            # 24 orders of 4 rows: (nearly) all of them drawn

    def test_finite_with_masked_logits(self):
        L = 4
        lg = torch.full((1, 3, L + 1), -1e4)
        lg[0, 0, [1, 2]] = 0.0
        lg[0, 1, [1, 2, L]] = 0.0
        lg[0, 2, [L]] = 0.0
        out = I.set_pointer_loss(lg, torch.tensor([[2, 1]]), torch.tensor([2]), torch.tensor([True]), torch.ones(1))
        self.assertTrue(math.isfinite(float(out)))


class HistDrop(unittest.TestCase):
    def batch(self, n=4000, L=5):
        return {"prev": torch.randint(0, I.T, (n,)), "gap": torch.rand(n) * 500, "since": torch.rand(n, L) * 500,
                "ltype": torch.randint(0, I.T, (n, L)), "counts": torch.ones(n, 3)}

    def test_off_is_untouched(self):
        b = self.batch()
        ref = {k: v.clone() for k, v in b.items()}
        out = I.hist_dropped(b, 0.0)
        self.assertTrue(all(torch.equal(out[k], ref[k]) for k in ref))

    def test_blanks_the_four_inputs_per_decision_at_rate_p(self):
        torch.manual_seed(0)
        b = self.batch()
        ref = {k: v.clone() for k, v in b.items()}
        out = I.hist_dropped(b, 0.5)
        d = out["prev"] == I.T
        d &= out["gap"] == 600.0
        self.assertAlmostEqual(float(d.float().mean()), 0.5, delta=0.03)
        self.assertTrue(bool((out["since"][d] == 600.0).all()) and bool((out["ltype"][d] == I.T).all()))
        keep = ~d & (ref["prev"] != I.T)
        self.assertTrue(torch.equal(out["prev"][keep], ref["prev"][keep]) and torch.equal(out["since"][keep], ref["since"][keep]))
        self.assertTrue(torch.equal(out["counts"], ref["counts"]))         # counts are not history dropout's

    def test_order_fields_keep_the_timing_inputs(self):
        """(it09) --hist-drop-fields order: prev and ltype blanked, gap and since kept (the delay head's timing inputs)."""
        torch.manual_seed(0)
        b = self.batch()
        ref = {k: v.clone() for k, v in b.items()}
        old = I.HIST_DROP_FIELDS
        try:
            I.HIST_DROP_FIELDS = "order"
            out = I.hist_dropped(b, 0.5)
        finally:
            I.HIST_DROP_FIELDS = old
        d = (out["prev"] == I.T) & (ref["prev"] != I.T)
        self.assertAlmostEqual(float(d.float().mean()), 0.5, delta=0.05)
        self.assertTrue(bool((out["ltype"][d] == I.T).all()))
        self.assertTrue(torch.equal(out["gap"], ref["gap"]) and torch.equal(out["since"], ref["since"]))

    def test_play_blanking_equals_training_blanking(self):
        """(it10) Policy's blank_hist and training's --hist-drop 1.0 --hist-drop-fields F feed the net the same features."""
        import inspect
        for f in ("all", "order", "order+gap"):
            b = self.batch(200)
            play = I.blank_hist_fields({k: v.clone() for k, v in b.items()}, f)
            old = I.HIST_DROP_FIELDS
            try:
                I.HIST_DROP_FIELDS = f
                train = I.hist_dropped({k: v.clone() for k, v in b.items()}, 1.0)
            finally:
                I.HIST_DROP_FIELDS = old
            self.assertTrue(all(torch.equal(play[k], train[k]) for k in b), f)
            self.assertTrue(bool((play["prev"] == I.T).all()) and bool((play["ltype"] == I.T).all()))
            self.assertEqual(bool((play["gap"] == 600.0).all()), f != "order")
            self.assertEqual(bool((play["since"] == 600.0).all()), f == "all")
            self.assertTrue(torch.equal(play["counts"], b["counts"]))
        self.assertIn("blank_hist_fields(b, self.blank_hist)", inspect.getsource(I.Policy._act_rows))


class TypeAdjust(unittest.TestCase):
    def test_parse(self):
        self.assertIsNone(I.parse_type_adjust(None))
        self.assertEqual(I.parse_type_adjust("move=1.39,guard_position=0.5"), {"move": 1.39, "guard_position": 0.5})
        with self.assertRaises(SystemExit):
            I.parse_type_adjust("mvoe=1")

    def test_optimum_is_the_label_logit_minus_the_adjustment(self):
        """Menon et al. 2021: minimising CE(z + a, y) over z gives softmax(z + a) = label frequencies, so z_move ends a lower."""
        freq = torch.tensor([0.5, 0.3, 0.2])
        a = torch.tensor([1.39, 0.0, 0.0])
        z = torch.zeros(3, requires_grad=True)
        opt = torch.optim.SGD([z], lr=1.0)
        for _ in range(2000):
            opt.zero_grad()
            loss = -(freq * F.log_softmax(z + a, 0)).sum()
            loss.backward()
            opt.step()
        zz = z.detach() - z.detach().mean()
        ref = freq.log() - a
        ref = ref - ref.mean()
        self.assertTrue(torch.allclose(zz, ref, atol=1e-3))
        p_play = F.softmax(z.detach(), 0)
        q = freq[0] * math.exp(-1.39); self.assertAlmostEqual(float(p_play[0]), float(q / (q + 1 - freq[0])), delta=1e-3)


if __name__ == "__main__":
    unittest.main()


class Progress(unittest.TestCase):
    def test_budget_run_shows_time_not_epochs(self):
        """(5 Nov) fast_loop runs --epochs 1000 with --max-minutes: the bar is the time budget (no 'pass 1/1000', ETA 8 days)."""
        label, done, total, unit = I.train_progress("fineD", 0, 1000, 64, 574, budget_s=150.0, elapsed_s=80.0, step=95)
        self.assertEqual((done, total, unit), (80.0, 150.0, "s"))
        self.assertIn("2.5 min budget", label)
        self.assertIn("1:10 left", label)
        self.assertNotIn("/1000", label)
        _, done, total, _ = I.train_progress("fineD", 3, 1000, 10, 574, budget_s=150.0, elapsed_s=200.0)
        self.assertEqual(done, total)                      # past the budget: full, never over

    def test_no_budget_counts_files_over_passes(self):
        label, done, total, unit = I.train_progress("v7", 1, 3, 100, 574)
        self.assertEqual((done, total, unit), (674, 1722, "files"))
        self.assertIn("pass 2/3", label)
