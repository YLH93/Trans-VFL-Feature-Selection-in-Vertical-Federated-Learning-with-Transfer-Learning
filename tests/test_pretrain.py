from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np
import torch

from trans_vfl.pretrain import _cox_loss, embed, pretrain


class PretrainTests(unittest.TestCase):
    def setUp(self):
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        self.x = torch.randn((3, 273, 5), generator=torch.Generator().manual_seed(18))
        self.y = (self.x[0, :, 0] > 0).numpy().astype(float)

    def test_shapes_seed_and_site_isolation(self):
        fit = pretrain(self.x, self.y, epochs=2, seed=1)
        repeated = pretrain(self.x, self.y, epochs=2, seed=1)
        self.assertEqual(fit.weights.shape, (3, 8))
        np.testing.assert_array_equal(fit.weights, repeated.weights)
        self.assertEqual(fit.bias, repeated.bias)
        self.assertEqual(fit.row_activity.shape, (3, 5))
        self.assertEqual(fit.row_activity.device, self.x.device)
        self.assertFalse(fit.row_activity.requires_grad)
        torch.testing.assert_close(fit.row_activity, repeated.row_activity, rtol=0, atol=0)
        self.assertEqual(
            [tuple(t.shape) for t in fit.sites],
            [(3, 5, 32), (3, 1, 32), (3, 32, 16), (3, 1, 16), (3, 16, 8), (3, 1, 8)],
        )
        self.assertFalse(any(t.requires_grad for t in fit.sites))
        changed = self.x.clone()
        changed[1] += 10
        e = embed(self.x, fit.sites)
        self.assertEqual(e.shape, (3, 273, 8))
        torch.testing.assert_close(e[[0, 2]], embed(changed, fit.sites)[[0, 2]])

    def test_row_activity_from_unadjusted_gradient_second_moments(self):
        # Independently accumulate the row sums from each gradient, including
        # the smaller last batch, without reading the optimizer state.
        expected = torch.zeros(3, 5)

        class TrackingAdam(torch.optim.Adam):
            def step(self, closure=None):
                group = self.param_groups[0]
                beta2 = group["betas"][1]
                grad = group["params"][0].grad
                expected.mul_(beta2).add_(grad.square().sum(dim=2), alpha=1 - beta2)
                return super().step(closure)

        x = self.x.clone()
        x[0, :, 2] = 0  # One completely inactive row at one site.
        with patch("torch.optim.Adam", TrackingAdam):
            fit = pretrain(x, self.y, epochs=2)
        self.assertEqual(fit.row_activity[0, 2].item(), 0.0)
        self.assertGreater(fit.row_activity[1, 2].item(), 0.0)
        torch.testing.assert_close(fit.row_activity, expected.sqrt(), rtol=1e-6, atol=0)

    def test_cox_loss_with_censoring_and_tied_times(self):
        times = torch.tensor([3.0, 1.0, 3.0, 2.0, 5.0])
        events = torch.tensor([1.0, 0.0, 1.0, 1.0, 0.0])
        scores = torch.tensor([-0.8, 0.3, 0.7, 1.4, 2.5], dtype=torch.float64, requires_grad=True)
        observed = _cox_loss(scores, events, times)
        expected = sum(
            torch.logsumexp(scores[times >= times[i]], dim=0) - scores[i]
            for i in [0, 2, 3]
        ) / 3
        torch.testing.assert_close(observed, expected)
        torch.testing.assert_close(
            torch.autograd.grad(observed, scores)[0],
            torch.autograd.grad(expected, scores)[0],
        )

    def test_cox_without_intercept(self):
        times = np.arange(1, 274, dtype=float)
        fit = pretrain(self.x, self.y, times, epochs=2)
        self.assertEqual(fit.bias, 0.0)
        self.assertTrue(torch.isfinite(fit.row_activity).all())
        self.assertTrue(np.isfinite(fit.weights).all())
        with self.assertRaises(ValueError):
            pretrain(self.x, np.zeros_like(self.y), times, epochs=2)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_graph_matches_eager_including_partial_batches(self):
        x = self.x.repeat(1, 5, 1).cuda()
        y = np.tile(self.y, 5)
        graph = pretrain(x, y, seed=3, epochs=3)
        eager = pretrain(x, y, seed=3, epochs=3, cuda_graph=False)
        for left, right in zip(graph.sites, eager.sites):
            torch.testing.assert_close(left, right)
        np.testing.assert_allclose(graph.weights, eager.weights, atol=1e-6)
        self.assertAlmostEqual(graph.bias, eager.bias, places=6)
        torch.testing.assert_close(graph.row_activity, eager.row_activity, rtol=1e-6, atol=0)
