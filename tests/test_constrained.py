"""Independent checks of local ranking, error budgets and paired selection."""

import unittest
from unittest.mock import patch

import numpy as np
import torch

from trans_vfl.pretrain import embed
from trans_vfl.pruning import fit_pruning_path, prune_sites


def _scalar_sites():
    # Positive rows on one scalar path. The second site is screened out.
    w = torch.tensor([[[2.], [0.2]], [[1.], [1.]]], dtype=torch.float64)
    b = torch.zeros(2, 1, 1, dtype=w.dtype)
    return w, b, b + 1, b, b + 1, b


class ConstrainedTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.sites = _scalar_sites()
        self.x = torch.eye(2, dtype=torch.float64).repeat(2, 1, 1)
        self.mask = np.array([[True], [False]])
        self.activity = torch.ones(2, 2)

    def path(self, validation=None):
        return fit_pruning_path(
            self.x, self.x if validation is None else validation, self.sites,
            self.mask, self.activity, grid=(0.01, 0.05), max_steps=1,
        )

    def test_smallest_feasible_support_and_dense_fallback(self):
        path = self.path()
        # Teacher outputs 2 and 0.2. Keeping just the first row with a
        # 0.01 step costs (0.01^2 + 0.2^2) / (2 * 0.9^2).
        boundary = (0.01**2 + 0.2**2) / (2 * 0.9**2)
        sparse = path.select(boundary + 1e-9)
        np.testing.assert_array_equal(sparse.selected, [[True, False], [False, False]])
        self.assertAlmostEqual(sparse.penalties[0], 0.01)
        self.assertAlmostEqual(sparse.relative_error[0], boundary)
        self.assertEqual(sparse.relative_error[1], 0.)
        dense = path.select(boundary - 1e-9)
        np.testing.assert_array_equal(dense.penalties, 0)
        np.testing.assert_array_equal(dense.relative_error, 0)
        torch.testing.assert_close(dense.sites[0][0], self.sites[0][0])
        self.assertFalse(dense.selected[1].any())
        for old, new in zip(self.sites[1:], sparse.sites[1:]):
            self.assertIs(old, new)

    def test_ranking_is_fit_only_and_uses_activity(self):
        self.activity[0, 1] = 12
        np.testing.assert_array_equal(self.path().rank[0].numpy(), [1, 0])
        self.activity[0, 1] = 1
        self.assertTrue(torch.equal(self.path().rank, self.path(self.x.flip(2) * 10).rank))
        np.testing.assert_array_equal(self.path().rank[0].numpy(), [0, 1])
        # A large observation after row 1024 cannot influence ranking.
        x = self.x.repeat(1, 513, 1)
        x[0, -1, -1] = 1e3
        path = fit_pruning_path(x, self.x, self.sites, self.mask, self.activity,
                                grid=[0.01], max_steps=1)
        self.assertTrue(torch.equal(path.rank, self.path().rank))

    def test_center_uses_fit_mean_not_validation_mean(self):
        valid = torch.tensor([[[1., 0.], [2., 0.]]], dtype=torch.float64).repeat(2, 1, 1)
        path = self.path(valid)
        self.assertAlmostEqual(path.variation[0].item(), (0.9**2 + 2.9**2) / 4)
        self.assertEqual(path.variation[1].item(), 0)

    def test_constant_teacher_and_empty_screen(self):
        zeros = torch.zeros_like(self.x)
        path = fit_pruning_path(zeros, zeros, self.sites, self.mask, self.activity,
                                grid=(0.01,), max_steps=1)
        result = path.select(0.)
        self.assertFalse(result.selected.any())
        np.testing.assert_array_equal(result.relative_error, 0)
        self.assertTrue(np.isfinite(result.relative_error).all())

    def test_actual_count_before_loss_and_larger_penalty_tiebreak(self):
        # A zero fitting contribution from the leading row on validation makes
        # both candidate losses identical for that row. Count only rows that
        # survive the norm cutoff, even if their rank is within the prefix.
        sites = list(self.sites)
        sites[0] = sites[0].clone()
        sites[0][0, 0] = 0.06
        self.activity[0, 0] = 100
        valid = self.x.clone()
        valid[:, :, 0] = 0
        path = fit_pruning_path(self.x, valid, tuple(sites), self.mask, self.activity,
                                grid=(0.01, 0.05), tolerance=0.02, max_steps=1)
        self.assertEqual(path.counts[0, 0, -1].item(), 1)
        self.assertEqual(path.counts[0, 1, -1].item(), 2)
        self.assertAlmostEqual(path.select(0.5).penalties[0], 0.05)
        # Identical matrices yield a real tie on the same sparse support.
        with patch("trans_vfl.pruning._fit", return_value=(self.sites[0], 0)):
            tied = self.path().select(0.04)
        self.assertEqual(tied.penalties[0], 0.05)

    def test_explicit_enumeration_and_site_independence(self):
        gen = torch.Generator().manual_seed(819)
        def draw(n, p):
            return torch.randn(3, n, p, dtype=torch.float64, generator=gen)
        x, val = draw(16, 5), draw(13, 5)
        sites = tuple(draw(n, p) for n, p in ((5, 4), (1, 4), (4, 3), (1, 3), (3, 2), (1, 2)))
        activity = draw(1, 5).abs()[:, 0]
        mask = np.array([[True, False], [False, True], [True, True]])
        options = dict(grid=(0.1, 0.001, 0.01), max_steps=3)
        path = fit_pruning_path(x, val, sites, mask, activity, **options)
        old = prune_sites(x, val, sites, mask, rule="additive", **options)
        torch.testing.assert_close(old.sites[0], path.additive.sites[0])
        torch.testing.assert_close(old.penalties, path.additive.penalties)
        for budget in (0., 0.01, 0.05, 0.3, 1.):
            fitted = path.select(budget)
            for i in range(3):
                def output(z, w):
                    return embed(z[i:i+1], (w[None], *(h[i:i+1] for h in sites[1:])))[0][:, mask[i]]
                orig = sites[0][i]
                base = output(x, orig)
                target = output(val, orig)
                denominator = (target - base.mean(0)).square().sum().item()
                changes = []
                for j in range(5):
                    ablated = orig.clone()
                    ablated[j] = 0
                    changes.append((output(x, ablated) - base).norm().item() * activity[i, j].item())
                order = sorted(range(5), key=changes.__getitem__, reverse=True)
                best = (5, 0., 0.)
                expected = orig
                for lam, matrix in zip(path.grid, path.weights[i]):
                    for k in range(6):
                        trial = matrix.clone()
                        trial[order[k:]] = 0
                        loss = (target - output(val, trial)).square().sum().item()
                        rows = int((trial.norm(dim=1) > 0).sum())
                        key = rows, loss, -float(lam)
                        if loss <= budget * denominator and key < best:
                            best, expected = key, trial
                torch.testing.assert_close(fitted.sites[0][i], expected)
                self.assertLessEqual(fitted.relative_error[i], budget + 1e-12)
        before = path.select(0.3)
        x[1:] *= -5
        val[1:] *= 8
        mask[1:] = False
        activity[1:] *= 100
        after = fit_pruning_path(x, val, sites, mask, activity, **options).select(0.3)
        torch.testing.assert_close(before.sites[0][0], after.sites[0][0])

    def test_bad_budget_or_activity_fails(self):
        path = self.path()
        for invalid in (-1, 1.01, np.nan, np.inf):
            with self.assertRaises(ValueError):
                path.select(invalid)
        for invalid in (None, -self.activity, self.activity[:, :1], self.activity * torch.nan):
            with self.assertRaises(ValueError):
                prune_sites(self.x, self.x, self.sites, self.mask, row_activity=invalid)


if __name__ == "__main__":
    unittest.main()
