"""Independent numerical and isolation checks for Stage 3, Eq. (7)."""

import unittest

import numpy as np
import torch

from trans_vfl.pruning import _forward, _gradient, prune_sites


def _map(x, w, fixed):
    """Unbatched local map with both ReLUs, independent of the training code."""
    b, a, c, d, f = fixed
    return ((x @ w + b).relu() @ a + c).relu() @ d + f


def _autograd_fit(x, site, keep, penalty, steps):
    """Single-site reference with explicit row shrinkage and autograd."""
    w, *fixed = site
    target = _map(x, w, fixed)[:, keep]

    def reconstruction(matrix):
        error = _map(x, matrix, fixed)[:, keep] - target
        return 0.5 * error.square().sum(1).mean()

    def objective(matrix):
        return reconstruction(matrix) + penalty * matrix.norm(dim=1).sum()

    for _ in range(steps):
        current = w.clone().requires_grad_()
        grad, = torch.autograd.grad(reconstruction(current), current)
        for halving in range(31):
            step = 0.5 ** halving
            new = w - step * grad
            for row in new:
                norm = row.norm().item()
                if norm <= step * penalty:
                    row.zero_()
                else:
                    row.mul_((norm - step * penalty) / norm)
            if objective(new) <= objective(w):
                break
        else:
            raise AssertionError("reference fit failed to find a descent step")
        if (new - w).norm() < 1e-7 * max(1, w.norm()):
            return new
        w = new
    return w


def _scalar_site(count, weights=(1.0,)):
    """One positive scalar path through both ReLUs, with no biases."""
    w = torch.tensor(weights, dtype=torch.float64).reshape(1, -1, 1).repeat(count, 1, 1)
    one = torch.ones(count, 1, 1, dtype=w.dtype)
    zero = torch.zeros_like(one)
    return w, zero, one, zero, one, zero


class PruningTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        rng = torch.Generator().manual_seed(83)

        def draw(n, p):
            return torch.randn(3, n, p, dtype=torch.float64, generator=rng)

        self.x = draw(13, 4)
        self.valid = draw(9, 4)
        self.sites = tuple(0.5 * draw(a, b) for a, b in ((4, 5), (1, 5), (5, 4), (1, 4), (4, 8), (1, 8)))
        self.mask = np.zeros((3, 8), dtype=bool)
        self.mask[0, [0, 3]] = True
        self.mask[1, [1, 2, 4, 6, 7]] = True

    def test_masked_loss_and_gradient_against_autograd_and_finite_differences(self):
        w, *fixed = self.sites
        keep = torch.from_numpy(self.mask)[:, None, :]
        target = _map(self.x, w, fixed)
        trial = 0.7 * w
        value, cache = _forward(self.x, trial, fixed, target, keep)
        gradient = _gradient(self.x, fixed, cache)

        z = trial.clone().requires_grad_()
        residual = (_map(self.x, z, fixed) - target) * keep
        expected = 0.5 * residual.square().sum(-1).mean(-1)
        torch.testing.assert_close(value, expected)
        torch.testing.assert_close(gradient, torch.autograd.grad(expected.sum(), z)[0])
        self.assertTrue((gradient[:2].norm(dim=(1, 2)) > 0).all())
        self.assertEqual(gradient[2].count_nonzero(), 0)

        direction = w.flip(1)
        h = 1e-6
        plus = _forward(self.x, trial + h * direction, fixed, target, keep)[0]
        minus = _forward(self.x, trial - h * direction, fixed, target, keep)[0]
        numerical = (plus - minus) / (2 * h)
        torch.testing.assert_close((gradient * direction).sum((1, 2)), numerical, rtol=1e-6, atol=1e-9)

    def test_batched_matches_separate_autograd_fits_and_preserves_teacher(self):
        original = [p.clone() for p in self.sites]
        result = prune_sites(self.x, self.valid, self.sites, self.mask, grid=[0.06], max_steps=8)
        self.assertEqual(result.failures, 0)
        for i in (0, 1):
            site = tuple(p[i] for p in self.sites)
            expected = _autograd_fit(self.x[i], site, self.mask[i], 0.06, 8)
            expected[expected.norm(dim=1) <= 1e-6] = 0
            torch.testing.assert_close(result.sites[0][i], expected, rtol=1e-10, atol=1e-12)
        for i, before in enumerate(original):
            torch.testing.assert_close(self.sites[i], before, atol=0, rtol=0)
            if i > 0:
                torch.testing.assert_close(result.sites[i], before, atol=0, rtol=0)
        self.assertFalse(torch.equal(result.sites[0][0], self.sites[0][0]))

    def test_isolation_of_site_inputs_masks_and_validation(self):
        grid = [1e-3, 0.1, 0.02]
        base = prune_sites(self.x, self.valid, self.sites, self.mask, grid=grid, max_steps=5)
        self.x[1:] *= 30
        self.valid[1:] *= -10
        self.mask[1:] = ~self.mask[1:]
        self.sites[0][1:] += 0.5
        changed = prune_sites(self.x, self.valid, self.sites, self.mask, grid=grid, max_steps=5)
        self.assertEqual(base.penalties[0], changed.penalties[0])
        np.testing.assert_array_equal(base.selected[0], changed.selected[0])
        torch.testing.assert_close(base.sites[0][0], changed.sites[0][0], atol=0, rtol=0)

    def test_empty_screen_in_mixed_and_all_empty_batches(self):
        for mask in (self.mask, np.zeros_like(self.mask)):
            result = prune_sites(self.x, self.valid, self.sites, mask, max_steps=2)
            empty = ~mask.any(axis=1)
            self.assertFalse(result.selected[empty].any())
            self.assertEqual(result.sites[0][empty].count_nonzero(), 0)
            self.assertEqual(result.failures, 0)

    def test_step_sizes_and_failed_line_search_are_local(self):
        # Starting with w=1, lambda=1/8 and a single scalar x, the largest
        # allowed first step is min(1, 2/x**2). The third site needs >30 halvings.
        x = torch.tensor([1., 16., 2. ** 19], dtype=torch.float64).reshape(3, 1, 1)
        mask = np.ones((3, 1), dtype=bool)
        result = prune_sites(x, x, _scalar_site(3), mask, grid=[0.125], max_steps=1)
        self.assertEqual(result.failures, 1)
        np.testing.assert_array_equal(result.sites[0].flatten().numpy(), [0.875, 1 - 0.125 / 128, 1.])

    def test_threshold_before_scoring_and_larger_penalty_in_a_tie(self):
        x = torch.tensor([[[1., 0.]]], dtype=torch.float64)
        validation = x.flip(2)
        sites = _scalar_site(1, (1., 0.125))
        mask = np.ones((1, 1), dtype=bool)
        options = dict(grid=[0.125, 0.0625], max_steps=1, sparsity_weight=0.)
        low = prune_sites(x, validation, sites, mask, tolerance=0., **options)
        self.assertEqual(low.penalties[0], 0.0625)
        # The validation input sees only row 2. Its norm is exactly the
        # cutoff for the smaller penalty, so both thresholded fits score alike.
        tie = prune_sites(x, validation, sites, mask, tolerance=0.0625, **options)
        self.assertEqual(tie.penalties[0], 0.125)
        np.testing.assert_array_equal(tie.selected, [[True, False]])
        np.testing.assert_array_equal(tie.sites[0].flatten().numpy(), [0.875, 0.])

    def test_rejects_invalid_additive_inputs(self):
        args = self.x, self.valid, self.sites, self.mask
        for key in ("sparsity_weight", "tolerance"):
            for value in (-1., np.inf, np.nan):
                with self.assertRaises(ValueError):
                    prune_sites(*args, **{key: value})
        for x, val in ((self.x[:, :0], self.valid), (self.x, self.valid[:, :0])):
            with self.assertRaises(ValueError):
                prune_sites(x, val, self.sites, self.mask)

    def test_validation_sparsity_cost_uses_reference_energy_and_support_fraction(self):
        x = torch.tensor([[[1., 0.]]], dtype=torch.float64)
        sites = _scalar_site(1, (1., 0.05))
        mask = np.ones((1, 1), dtype=bool)
        # Costs on x: 0.00005 + gamma vs 0.00125 + gamma/2.
        # Equalizing them gives gamma = 0.0024, i.e. weight = 0.0048.
        for weight, winner in ((0., 0.01), (0.0047, 0.01), (0.0049, 0.05), (0.01, 0.05)):
            fit = prune_sites(x, x, sites, mask, grid=[0.01, 0.05], max_steps=1, sparsity_weight=weight)
            self.assertEqual(fit.penalties[0], winner)


if __name__ == "__main__":
    unittest.main()
