"""CPU checks for local Cox row screening on a shared Stage 3 fit path."""

from dataclasses import replace
import unittest

import numpy as np
import torch

from trans_vfl.pruning import fit_pruning_path


class CoxPruningTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        rng = torch.Generator().manual_seed(0)

        def draw(n, p):
            return torch.randn(3, n, p, generator=rng, dtype=torch.float64)

        self.x, self.valid = draw(12, 4), draw(7, 4)
        self.sites = tuple(draw(n, p) / 2 for n, p in
                           ((4, 5), (1, 5), (5, 3), (1, 3), (3, 8), (1, 8)))
        self.mask = np.zeros((3, 8), dtype=bool)
        self.mask[0, [1, 6]] = True
        self.mask[1, [0, 2, 4, 5]] = True
        self.scores = torch.tensor([[1.65, 1.649, 0., 2.], [2., 0., 0., 2.],
                                    [2., 2., 2., 2.]], dtype=torch.float64)

    def path(self):
        return fit_pruning_path(self.x, self.valid, self.sites, self.mask,
                                torch.ones_like(self.scores), max_steps=3)

    def test_enumerate_masked_fits_against_original_teacher(self):
        path = self.path()
        before = path.weights.clone()
        fit = path.select_cox(self.valid, self.mask, self.scores)
        self.assertIs(fit.additive, path.additive)
        for m in (0, 1):
            teacher, b, a, c, d, f = (t[m] for t in self.sites)

            def outputs(x, w):
                h = (x @ w + b).relu()
                return ((h @ a + c).relu() @ d + f)[:, self.mask[m]]

            ref = outputs(self.valid[m], teacher)
            variance = (ref - outputs(self.x[m], teacher).mean(0)).square().sum().item()
            trials = []
            for lam, matrix in zip(path.grid, before[m]):
                w = matrix.clone()
                w[self.scores[m] < 1.65] = 0
                sse = (outputs(self.valid[m], w) - ref).square().sum().item()
                count = int(w.any(dim=1).sum())
                trials.append(((sse, count, -float(lam)), w))
            (sse, _, neg_lam), expected = min(trials, key=lambda trial: trial[0])
            torch.testing.assert_close(fit.sites[0][m], expected)
            np.testing.assert_array_equal(fit.selected[m], expected.any(dim=1).numpy())
            self.assertAlmostEqual(fit.penalties[m], -neg_lam)
            self.assertAlmostEqual(fit.relative_error[m], sse / variance)
        self.assertTrue(fit.selected[0, 0])  # cutoff is inclusive
        self.assertFalse(fit.selected[2].any())
        self.assertGreater(fit.relative_error[1], 0.30)  # no dense fallback
        self.assertEqual(fit.penalties[2], 0)  # empty embedding screen
        self.assertEqual(fit.sites[0][2].count_nonzero().item(), 0)
        self.assertEqual(fit.relative_error[2], 0)
        torch.testing.assert_close(path.weights, before)

    def test_selection_is_site_local(self):
        first = self.path().select_cox(self.valid, self.mask, self.scores)
        self.x[1:] *= -3
        self.valid[1:] *= 2
        self.mask[1:] = ~self.mask[1:]
        self.scores[1:] = 3
        second = self.path().select_cox(self.valid, self.mask, self.scores)
        torch.testing.assert_close(first.sites[0][0], second.sites[0][0])
        self.assertEqual(first.penalties[0], second.penalties[0])
        self.assertAlmostEqual(first.relative_error[0], second.relative_error[0])

    def test_ties_and_constant_teacher(self):
        # Both teachers are constant and only row 0 contributes on validation.
        x = torch.tensor([[[1., 0.]]], dtype=torch.float64).repeat(2, 3, 1)
        one = torch.ones(2, 1, 1, dtype=x.dtype)
        zero = torch.zeros_like(one)
        sites = (one.repeat(1, 2, 1), zero, one, zero, one.repeat(1, 1, 8), zero.repeat(1, 1, 8))
        mask = np.ones((2, 8), dtype=bool)
        activity = torch.ones(2, 2, dtype=x.dtype)
        path = fit_pruning_path(x, x, sites, mask, activity, max_steps=1)
        # In descending penalty order, the first three fits tie on error.
        # The second and third use fewer rows. The larger penalty wins.
        rows = x.new_tensor([[1., 1.], [1., 0.], [1., 0.], [0.5, 0.], [0., 0.]])
        path = replace(path, weights=rows[..., None].repeat(2, 1, 1, 1))
        activity[1].zero_()
        fit = path.select_cox(x, mask, activity, cutoff=1.)
        self.assertEqual(fit.penalties[0], path.grid[1].item())
        np.testing.assert_array_equal(fit.selected, [[True, False], [False, False]])
        self.assertEqual(fit.relative_error[0], 0.)
        self.assertTrue(np.isposinf(fit.relative_error[1]))

    def test_invalid_cutoff_or_scores(self):
        path = self.path()
        for cutoff in (-1., np.nan, np.inf):
            with self.subTest(cutoff=cutoff), self.assertRaises(ValueError):
                path.select_cox(self.valid, self.mask, self.scores, cutoff=cutoff)
        for scores in (None, self.scores[:, :-1], -self.scores, self.scores + np.nan, self.scores + np.inf):
            with self.assertRaises(ValueError):
                path.select_cox(self.valid, self.mask, scores)


if __name__ == "__main__":
    unittest.main()
