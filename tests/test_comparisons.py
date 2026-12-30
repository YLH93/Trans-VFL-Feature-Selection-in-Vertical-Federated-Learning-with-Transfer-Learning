import unittest

from scripts.compare_rules import comparisons


class ComparisonTests(unittest.TestCase):
    def test_mcse_is_paired_on_common_replicates(self):
        # Identical deltas vs f2 despite variation in each arm. Undefined
        # concordance for any arm drops the replicate from both comparisons.
        scores = [(0.5, 0.25, 0.6), (0.75, 0.5, 0.65), (0.9, None, 0.)]
        study = {
            "config": {"kind": "genomic", "replications": 3, "protocol": "trans-vfl-2"},
            "replicates": [{"metrics": dict(zip(("f3", "f2", "f3_additive"), row))}
                           for row in scores],
        }
        values = comparisons(study)
        self.assertEqual(values["f2"]["mcse"], 0.)
        self.assertEqual(values["f2"]["lower"], 0.25)
        self.assertTrue(values["f2"]["within_limit"])
        self.assertEqual(values["f3_additive"]["n"], 2)
        self.assertAlmostEqual(values["f3_additive"]["lower"], -0.22414027276)
        self.assertFalse(values["f3_additive"]["within_limit"])
        study["replicates"].pop()
        with self.assertRaises(ValueError):
            comparisons(study)
