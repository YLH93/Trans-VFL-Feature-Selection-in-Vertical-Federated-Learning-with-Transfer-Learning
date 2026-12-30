import json
import unittest
from unittest.mock import patch

from scripts.compare_rules import comparisons, main, validate_plan


def toy_v3():
    keys = ("f3", "f3_previous", "f2", "f3_additive", "previous_fdp", "fdp")
    rows = [
        (0.75, 0.50, 0.74, 0.50, 0.75, 0.625),
        (0.50, 0.25, 0.49, 0.625, 0.375, 0.25),
        (0.25, None, 0.25, 0.25, 0.50, 0.625),
        (0.50, 0.40, None, 0.50, 0.50, 0.375),
    ]
    return {
        "config": dict(protocol="trans-vfl-3", kind="genomic", replications=4, seed=42, cox_cutoff=0.5),
        "replicates": [{"metrics": dict(zip(keys, row))} for row in rows],
    }


def planned(kind, v3=False):
    cfg = dict(protocol="trans-vfl-3" if v3 else "trans-vfl-2", kind=kind, cutoff=1e-6,
               seed=202702 if v3 else 202701, replications=500 if v3 else 100)
    if kind == "ehr":
        cfg.update(n_patients=100000, sites=20, n_fit=60000, n_screen=6000,
                   error_budget=0.05, metric="accuracy")
    else:
        cfg.update(n_patients=200, sites=10, n_fit=120, n_screen=120,
                   error_budget=0.30, metric="ipcw_concordance_tau5")
    metrics = dict(f3=0.6, f2=0.59, f3_additive=0.58, screening_failures=0, pruning_failures=0)
    if v3:
        cfg["cox_cutoff"] = 1.65
        metrics.update(f3_previous=0.6, previous_fdp=0.9, fdp=0.8)
    return {"config": cfg, "replicates": [
        {"index": i, "metrics": metrics.copy()} for i in range(cfg["replications"])
    ]}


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

    def test_v3_common_predictions_and_all_fdp_rows(self):
        values = comparisons(toy_v3())
        self.assertEqual(set(values), {"f3_previous", "f2", "f3_additive", "fdr_reduction"})
        for key in ("f3_previous", "f2", "f3_additive"):
            self.assertEqual(values[key]["n"], 2)
            self.assertEqual(values[key]["loss_limit"], 0.01)
        self.assertEqual(values["f3_previous"]["lower"], 0.25)
        self.assertTrue(values["f2"]["within_limit"])
        self.assertAlmostEqual(values["f3_additive"]["mcse"], 0.1875)
        self.assertFalse(values["f3_additive"]["within_limit"])
        reduction = values["fdr_reduction"]
        self.assertEqual(reduction["n"], 4)
        self.assertEqual(reduction["loss_limit"], 0.0)
        self.assertEqual(reduction["difference"], 0.0625)
        self.assertAlmostEqual(reduction["mcse"], 0.0625)
        self.assertAlmostEqual(reduction["lower"], 0.0625 * (1 - 2.2414027276049464))
        self.assertFalse(reduction["within_limit"])

    def test_bounds_must_strictly_exceed_margin(self):
        study = toy_v3()
        for r in study["replicates"]:
            r["metrics"].update(f3=0., f2=0.01, previous_fdp=0.25, fdp=0.25)
        values = comparisons(study)
        self.assertFalse(values["f2"]["within_limit"])
        self.assertFalse(values["fdr_reduction"]["within_limit"])

    def test_bad_metrics_and_insufficient_pairs(self):
        for key, value in (("f3", None), ("f2", float("inf")), ("fdp", None), ("previous_fdp", 1.1)):
            with self.subTest(key=key):
                study = toy_v3()
                study["replicates"][0]["metrics"][key] = value
                with self.assertRaises(ValueError):
                    comparisons(study)

    def test_cli_accepts_historical_and_revised_plans(self):
        for v3 in (False, True):
            files = [json.dumps(planned("ehr")), json.dumps(planned("genomic", v3))]
            with patch("sys.argv", ["compare_rules", "ehr.json", "genomic.json"]), \
                    patch("pathlib.Path.read_text", side_effect=files), patch("builtins.print") as output:
                main()
            result = json.loads(output.call_args.args[0])
            self.assertEqual(result["ehr"]["f2"]["n"], 100)
            self.assertEqual(result["genomic"]["f2"]["n"], 500 if v3 else 100)
            self.assertEqual("fdr_reduction" in result["genomic"], v3)

    def test_plan_rejects_wrong_config_duplicate_indices_and_flags(self):
        for key in ("cox_cutoff", "seed", "n_patients", "error_budget", "replications", "cutoff"):
            study = planned("genomic", True)
            study["config"][key] = 0
            with self.assertRaisesRegex(ValueError, key):
                validate_plan(study, "genomic")
        study = planned("ehr")
        study["replicates"][-1]["index"] = 0
        with self.assertRaisesRegex(ValueError, "indices"):
            validate_plan(study, "ehr")
        for key in ("screening_failures", "pruning_failures"):
            study = planned("genomic", True)
            study["replicates"][3]["metrics"][key] = 1
            with self.assertRaisesRegex(ValueError, key):
                validate_plan(study, "genomic")
