"""Numerical checks for the Stage 2 protocol, independent of the model trainer."""

import unittest
from dataclasses import FrozenInstanceError

import numpy as np

import torch

from trans_vfl.screening import DEFAULT_GRID, loss_gradient, screen_embeddings


def reference_loss(scores, y, times):
    """Tiny, explicit risk sets for checking the vectorized implementation."""
    if times is None:
        prob = 1.0 / (1.0 + np.exp(-scores))
        value = -np.mean(y * np.log(prob) + (1 - y) * np.log1p(-prob))
        return value, (prob - y) / len(y)

    value = 0.0
    grad = -y.copy()
    for i in np.flatnonzero(y):
        risk = times >= times[i]
        mass = np.exp(scores[risk])
        value += np.log(mass.sum()) - scores[i]
        grad[risk] += mass / mass.sum()
    return value / y.sum(), grad / y.sum()


class ScoreLossTests(unittest.TestCase):
    def test_binary_and_cox_gradients_with_ties_and_censoring(self):
        scores = np.array([0.5, -0.9, 0.1, 0.4, -0.3, 0.6])
        y = np.array([1., 0., 1., 1., 0., 1.])
        for times in (None, np.array([3., 3., 2., 3., 1., 5.])):
            with self.subTest(times=times):
                loss, grad = loss_gradient(scores, y, times)
                value, expected = reference_loss(scores, y, times)
                self.assertAlmostEqual(loss, value, places=13)
                np.testing.assert_allclose(grad, expected, atol=1e-14)
                numerical = [
                    (loss_gradient(scores + h, y, times)[0] - loss_gradient(scores - h, y, times)[0]) / 2e-6
                    for h in 1e-6 * np.eye(len(y))
                ]
                np.testing.assert_allclose(grad, numerical, atol=1e-9)

    def test_extreme_scores_and_shift_invariance(self):
        scores = np.array([-2000., 2000., -1000., 1000.])
        y = np.array([1., 0., 0., 1.])
        value, grad = loss_gradient(scores, y)
        self.assertAlmostEqual(value, 1000.)
        np.testing.assert_allclose(grad, [-0.25, 0.25, 0., 0.])
        times = np.array([4., 1., 3., 2.])
        value, grad = loss_gradient(scores, y, times)
        self.assertTrue(np.isfinite(value))
        self.assertAlmostEqual(grad.sum(), 0.0)
        other_value, other_grad = loss_gradient(scores + 10000., y, times)
        self.assertAlmostEqual(other_value, value)
        np.testing.assert_allclose(other_grad, grad, atol=1e-10)

    def test_invalid_outcomes(self):
        with self.assertRaisesRegex(ValueError, "observed event"):
            loss_gradient([1, 2], [0, 0], [1, 2])
        with self.assertRaisesRegex(ValueError, "binary"):
            loss_gradient([0, 0], [1, -1])
        with self.assertRaisesRegex(ValueError, "times"):
            loss_gradient([0, 0], [1, 0], [1, np.nan])


class ScreeningTests(unittest.TestCase):
    def test_stratified_cv_and_refit_against_independent_single_step(self):
        rng = np.random.default_rng(2)
        e = rng.normal(0, 0.3, size=(2, 128, 8))
        y = (e[0, :, 1] + 0.8 * rng.normal(0, 0.5, size=128) > 0).astype(float)
        observed = np.round(rng.exponential(np.exp(-e[0, :, 1])))
        w = rng.normal(0, 0.01, size=(2, 8))
        initial = np.append(w.ravel(), 0.08)
        grid = (0.025, 0.005, 0.04, 0.015, 0.08)
        sample = np.random.default_rng(4).choice(128, size=120, replace=False)
        ordered = np.concatenate([sample[y[sample] == status] for status in (0, 1)])

        for times in (None, observed):
            with self.subTest(survival=times is not None):
                result = screen_embeddings(e, y, w, 0.08, times=times, grid=grid, max_steps=1, seed=4)
                self.assertEqual(result.failures, 0)
                np.testing.assert_array_equal(result.sample_indices, sample)
                x = np.column_stack([*e, np.ones(y.size)])

                def loss(rows, theta):
                    t = None if times is None else times[rows]
                    return reference_loss(x[rows] @ theta, y[rows], t)

                def step(rows, penalty):
                    _, grad = loss(rows, initial)
                    new = initial - x[rows].T @ grad
                    slopes = new[:-1]
                    new[:-1] = np.sign(slopes) * np.maximum(0, np.abs(slopes) - penalty)
                    return new

                def criterion(penalty):
                    values = []
                    for k in range(3):
                        valid = ordered[k::3]
                        train = np.setdiff1d(sample, valid)
                        candidate = step(train, penalty)
                        values.append(loss(valid, candidate)[0])
                    return np.mean(values), -penalty

                best = min(grid, key=criterion)
                self.assertEqual(result.penalty, best)
                expected = step(sample, best)
                np.testing.assert_allclose(result.weights.ravel(), expected[:-1], atol=1e-13)
                self.assertAlmostEqual(result.bias, expected[-1])
                np.testing.assert_allclose(result.predict(e), x @ expected, atol=1e-13)
                np.testing.assert_array_equal(w.ravel(), initial[:-1])

    def test_ties_favor_largest_penalty_and_allow_empty_sites(self):
        e = np.zeros((2, 12, 8))
        y = np.tile([0, 1], 6)
        result = screen_embeddings(e, y, np.full((2, 8), 0.01), 0., grid=(0.1, 0.01, 0.001))
        self.assertEqual(result.penalty, max(DEFAULT_GRID))
        self.assertFalse(result.mask.any())
        np.testing.assert_array_equal(result.weights, 0.)
        self.assertEqual(result.failures, 0)

    def test_strict_threshold_and_fixed_server_for_both_predictors(self):
        w = np.zeros((2, 8))
        w[0, :4] = [1e-6, -1e-6, 2e-6, -0.5]
        result = screen_embeddings(np.zeros((2, 12, 8)), np.tile([0, 1], 6), w, 0., grid=(0.,))
        np.testing.assert_array_equal(np.argwhere(result.mask), [[0, 2], [0, 3]])
        np.testing.assert_array_equal(result.weights[~result.mask], 0)
        before = np.ones((2, 5, 8))
        after = before.copy()
        after[1] = 1e10
        after[0, :, :2] = -1e8
        np.testing.assert_array_equal(result.predict(before), result.predict(after))
        after[0, :, 3] += 4.
        np.testing.assert_allclose(result.predict(after) - result.predict(before), -2.)
        for item in (result.weights, result.mask, result.sample_indices):
            with self.assertRaises(ValueError):
                item.setflags(write=True)
        with self.assertRaises(FrozenInstanceError):
            result.bias = 17.

    def test_sample_size_and_no_influence_from_unsampled_rows(self):
        for n, size in ((9, 9), (200, 120), (1201, 121)):
            rng = np.random.default_rng(n)
            e = rng.normal(size=(1, n, 8))
            y = rng.integers(2, size=n)
            w = np.zeros((1, 8))
            first = screen_embeddings(e, y, w, 0., seed=42, max_steps=2)
            idx = first.sample_indices
            self.assertEqual(len(idx), size)
            self.assertEqual(len(np.unique(idx)), size)
            other = np.setdiff1d(np.arange(n), idx)
            e[:, other] = 1e6
            y[other] = 1 - y[other]
            second = screen_embeddings(e, y, w, 0., seed=42, max_steps=2)
            np.testing.assert_array_equal(idx, second.sample_indices)
            np.testing.assert_array_equal(first.weights, second.weights)
            self.assertEqual(first.bias, second.bias)
            self.assertEqual(first.penalty, second.penalty)

    def test_only_aligned_sample_reaches_server(self):
        rng = np.random.default_rng(123)
        e = rng.standard_normal((2, 200, 8), dtype=np.float32)
        w = rng.standard_normal((2, 8))
        y = rng.integers(2, size=200)
        first = screen_embeddings(e, y, w, 0., seed=31, max_steps=3)
        e[:, np.setdiff1d(np.arange(200), first.sample_indices), :] = np.nan
        same = screen_embeddings(torch.from_numpy(e), y, w, 0., seed=31, max_steps=3)
        np.testing.assert_array_equal(same.weights, first.weights)
        self.assertEqual(same.penalty, first.penalty)

    def test_backtracking_and_failure_accounting(self):
        # For constant x and prevalence 3/4 the unit step overshoots. The
        # second scale cannot improve even with the smallest permitted step.
        y = np.tile([1, 1, 1, 0], 6)
        e = np.zeros((1, len(y), 8))
        e[0, :, 0] = 10.0
        fit = screen_embeddings(e, y, np.zeros((1, 8)), 0., grid=(0.,), max_steps=1)
        self.assertLess(fit.bias, 0.25)
        self.assertLess(loss_gradient(fit.predict(e), y)[0], np.log(2.0))
        self.assertEqual(fit.failures, 0)
        e[0, :, 0] = 1e7
        fit = screen_embeddings(e, y, np.zeros((1, 8)), 0., grid=(0., 0.1))
        self.assertEqual(fit.failures, 2 * 3 + 1)
        np.testing.assert_array_equal(fit.weights, 0.)

    def test_undefined_survival_folds_and_bad_inputs_raise(self):
        e = np.zeros((1, 10, 8))
        w = np.zeros((1, 8))
        y = np.array([1, 1] + [0] * 8)
        with self.assertRaisesRegex(ValueError, "three sampled events"):
            screen_embeddings(e, y, w, 0., times=np.arange(10))
        with self.assertRaisesRegex(ValueError, "shape"):
            screen_embeddings(e.transpose(1, 0, 2), y, w, 0.)
        for kwargs in (dict(grid=[]), dict(grid=[-1]), dict(tolerance=-1), dict(max_steps=0)):
            with self.assertRaises(ValueError):
                screen_embeddings(e, y, w, 0., **kwargs)


if __name__ == "__main__":
    unittest.main()
