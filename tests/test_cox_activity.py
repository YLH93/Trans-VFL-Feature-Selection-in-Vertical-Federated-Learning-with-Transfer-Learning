import unittest
from unittest.mock import patch

import numpy as np
import torch

from trans_vfl.pretrain import _cox_loss, _cox_row_activity, pretrain


class CoxActivityTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.x = torch.randn((2, 8, 3), generator=torch.Generator().manual_seed(19))
        self.times = np.array([3, 3, 1, 7, 2, 4, 5, 6], dtype=float)
        self.events = np.array([1, 0, 1, 0, 1, 1, 0, 1], dtype=float)

    def test_first_backward_matches_direct_risk_set_calculation(self):
        # A linear fusion server makes each site's embedding gradient an outer
        # product of the loss derivative and that site's server weights. The
        # latter cancel in this normalized association for nonzero weights.
        with patch("trans_vfl.pretrain._cox_loss", wraps=_cox_loss) as losses:
            with patch("trans_vfl.pretrain._cox_row_activity", wraps=_cox_row_activity) as activity:
                fit = pretrain(self.x, self.events, self.times, epochs=4)
        self.assertEqual(losses.call_count, 4)
        self.assertEqual(activity.call_count, 1)
        scores = losses.call_args_list[0].args[0].detach().numpy()
        hazard = np.exp(scores.astype(float))
        derivative = -self.events.copy()
        for i in np.flatnonzero(self.events):
            risk_set = self.times >= self.times[i]
            derivative[risk_set] += hazard[risk_set] / hazard[risk_set].sum()
        expected = np.array([
            [abs(np.corrcoef(column, derivative)[0, 1]) for column in site.T]
            for site in self.x.numpy()
        ]) * np.sqrt(len(self.times) - 1)
        np.testing.assert_allclose(fit.cox_activity.numpy(), expected, rtol=1e-6, atol=1e-7)
        self.assertFalse(fit.cox_activity.requires_grad)

    def test_scale_invariance_and_zero_denominators(self):
        x = self.x.double()
        gradient = torch.randn((2, 8, 4), generator=torch.Generator().manual_seed(12)).double()
        activity = _cox_row_activity(x, gradient)
        transformed = _cox_row_activity(
            x * torch.tensor([1.0, -2.0, 0.5]) + 3,
            gradient * torch.tensor([4.0, -0.5])[:, None, None] - 5,
        )
        torch.testing.assert_close(activity, transformed)
        x[0, :, 1] = 0.25
        gradient[1] = 2.0
        result = _cox_row_activity(x, gradient)
        self.assertTrue(torch.isfinite(result).all())
        self.assertEqual(result[0, 1].item(), 0.0)
        self.assertEqual(result[1].count_nonzero().item(), 0)
        torch.testing.assert_close(result[0, [0, 2]], activity[0, [0, 2]])

    def test_observation_does_not_change_training(self):
        observed = pretrain(self.x, self.events, self.times, epochs=3)
        with patch.object(torch.Tensor, "register_hook", return_value=None):
            baseline = pretrain(self.x, self.events, self.times, epochs=3)
        self.assertIsNone(baseline.cox_activity)
        for left, right in zip(observed.sites, baseline.sites):
            torch.testing.assert_close(left, right, atol=0, rtol=0)
        torch.testing.assert_close(observed.row_activity, baseline.row_activity, atol=0, rtol=0)
        np.testing.assert_array_equal(observed.weights, baseline.weights)
        self.assertEqual(observed.bias, baseline.bias)
        with patch("trans_vfl.pretrain._cox_row_activity") as activity:
            binary = pretrain(self.x, self.events, epochs=2)
        self.assertIsNone(binary.cox_activity)
        activity.assert_not_called()
