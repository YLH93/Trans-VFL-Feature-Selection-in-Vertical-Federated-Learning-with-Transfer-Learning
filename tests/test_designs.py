import unittest

import numpy as np

from trans_vfl.designs import _standardize, make_design, prediction_metric, recovery_metrics


class DesignTests(unittest.TestCase):
    def test_ehr_splits_and_permutations(self):
        data = make_design("ehr", 500, seed=37)
        self.assertEqual(data.truth.shape, (20, 50))
        np.testing.assert_array_equal(data.truth.sum(axis=1), 20)
        self.assertEqual(len(np.unique(data.truth, axis=0)), 20)
        for part, n in zip((data.train, data.validation, data.test), (300, 100, 100)):
            self.assertEqual(part.x.shape, (20, n, 50))
            self.assertEqual(part.x.dtype, np.float32)
            self.assertTrue(part.x.flags.c_contiguous)
            self.assertEqual(part.y.shape, (n,))
            self.assertTrue(np.isin(part.y, [0, 1]).all())
            self.assertIsNone(part.times)
        np.testing.assert_allclose(data.train.x.mean(1, dtype=np.float64), 0, atol=1e-6)
        np.testing.assert_allclose(data.train.x.std(1, dtype=np.float64), 1, atol=1e-6)
        self.assertGreater(np.std(data.test.x.mean(axis=1)), 0.05)

    def test_genomic_pathways_and_events(self):
        a = make_design("genomic", 200, seed=42)
        b = make_design("genomic", 200, seed=42)
        self.assertEqual(a.truth.shape, (10, 25))
        self.assertEqual(a.truth.sum(), 25)
        np.testing.assert_array_equal(a.truth, b.truth)
        for name, n in (("train", 120), ("validation", 40), ("test", 40)):
            part = getattr(a, name)
            self.assertEqual(part.x.shape, (10, n, 25))
            self.assertTrue(part.x.flags.c_contiguous)
            self.assertEqual(part.times.shape, (n,))
            self.assertTrue((part.times > 0).all())
            self.assertEqual(set(part.y), {0, 1})
            for field in ("x", "y", "times"):
                np.testing.assert_array_equal(getattr(part, field), getattr(getattr(b, name), field))
        self.assertFalse(np.array_equal(a.truth, make_design("genomic", 200, seed=41).truth))

    def test_standardization_uses_only_fitting_rows(self):
        x = np.array([[2, 4, 20, 30], [2, 2, 4, 9]], dtype=np.float32)
        _standardize(x, 2)
        np.testing.assert_array_equal(x, [[-1, 1, 17, 27], [0, 0, 0, 0]])

    def test_invalid_design(self):
        with self.assertRaises(ValueError):
            make_design("unknown", 200, seed=0)
        with self.assertRaises(ValueError):
            make_design("ehr", 4, seed=0)


class EvaluationTests(unittest.TestCase):
    def test_accuracy_uses_zero_logit_including_ties(self):
        self.assertEqual(prediction_metric([-1, 0, 0.1, 3], [0, 1, 1, 0]), 0.75)

    def test_ipcw_concordance_uses_risk_direction_ties_and_strict_cutoff(self):
        # The two time-1 subjects cannot be compared. Only the first is an
        # event. It wins against time 3 and ties both later subjects.
        # The time-3 event loses twice. Time 5 is outside the event window.
        c = prediction_metric([2, 0, 1, 2, 2], [1, 0, 1, 1, 1], [1, 1, 3, 5, 6])
        expected = 2 * np.exp(0.1) / (3 * np.exp(0.1) + 2 * np.exp(0.3))
        self.assertAlmostEqual(c, expected)
        self.assertEqual(prediction_metric([1, 0], [1, 0], [1, 2]), 1)
        self.assertEqual(prediction_metric([0, 1], [1, 0], [1, 2]), 0)

    def test_no_comparable_pairs(self):
        for times, y in (([1, 2], [0, 1]), ([5, 6], [1, 1]), ([1, 1], [1, 1])):
            self.assertTrue(np.isnan(prediction_metric([0, 1], y, times)))

    def test_pooled_support_metrics(self):
        truth = np.array([[1, 1, 1], [0, 0, 0]], dtype=bool)
        selected = [[1, 1, 0], [0, 1, 0]]
        metrics = recovery_metrics(selected, truth)
        self.assertEqual(metrics, {
            "tp": 2, "fp": 1, "tn": 2, "fn": 1, "tpr": 2 / 3, "tnr": 2 / 3,
            "fdp": 1 / 3, "exact": 0, "selected": 3, "rows_per_site": 1.5,
        })
        self.assertEqual(recovery_metrics(truth, truth)["exact"], 1)
        self.assertEqual(recovery_metrics(np.zeros_like(truth), truth)["fdp"], 0)

    def test_manuscript_count_identities(self):
        rng = np.random.default_rng(1)
        for kind in ("ehr", "genomic"):
            truth = make_design(kind, 200, seed=9).truth
            m = recovery_metrics(rng.random(truth.shape) < 0.3, truth)
            if kind == "ehr":
                self.assertAlmostEqual(m["rows_per_site"], 20 * m["tpr"] + 30 * (1 - m["tnr"]))
            else:
                self.assertAlmostEqual(m["selected"], 25 * m["tpr"] + 225 * (1 - m["tnr"]))


if __name__ == "__main__":
    unittest.main()
