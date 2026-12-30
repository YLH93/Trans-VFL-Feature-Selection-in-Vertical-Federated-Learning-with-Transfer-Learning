"""End-to-end checks of the shared server, the two designs and saved results."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

from trans_vfl import fit_trans_vfl, screen_embeddings, select_embedding_components
from trans_vfl.cli import main
from trans_vfl.designs import make_design, prediction_metric
from trans_vfl.simulations import _replace_checkpoint, _replicate, _support_metrics, run_study, summarize


class SimulationTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_same_screened_server_predicts_before_and_after_pruning(self):
        self.assertIs(select_embedding_components, screen_embeddings)
        design = make_design("genomic", 200, 7)
        train = design.train
        x = torch.from_numpy(train.x)
        with patch("trans_vfl.core.screen_embeddings", wraps=screen_embeddings) as screen:
            fit = fit_trans_vfl(x, train.y, torch.from_numpy(design.validation.x),
                                times=train.times, stage1_seed=1, stage2_seed=3)
            test = torch.from_numpy(design.test.x)
            f1, f2, f3 = fit.predict_three(test)
            np.testing.assert_array_equal(f3, fit.predict(test))
            screen.assert_called_once()

        def independent_score(sites, weights, bias):
            w, b, a1, b1, a2, b2 = [t.numpy() for t in sites]
            selected = np.maximum(test.numpy() @ w + b, 0)
            embedding = np.maximum(selected @ a1 + b1, 0) @ a2 + b2
            return sum(embedding[m].astype(float) @ weights[m] for m in range(len(w))) + bias

        np.testing.assert_allclose(f1, independent_score(fit.dense.sites, fit.dense.weights,
                                                        fit.dense.bias), atol=1e-6)
        for actual, sites in ((f2, fit.dense.sites), (f3, fit.pruned.sites)):
            np.testing.assert_allclose(actual, independent_score(sites, fit.screen.weights,
                                                               fit.screen.bias), atol=1e-6)
        np.testing.assert_array_equal(fit.screen.weights[~fit.screen.mask], 0.0)
        self.assertFalse(fit.screen.weights.flags.writeable)

        # The comparator must reuse the same fit and the same screened server.
        old = independent_score(fit.pruned.additive.sites, fit.screen.weights, fit.screen.bias)
        with patch("trans_vfl.simulations.make_design", return_value=design), \
                patch("trans_vfl.simulations.fit_trans_vfl", return_value=fit) as trainer:
            record = _replicate("genomic", 200, 100, 0, "cpu", 0.3)
        trainer.assert_called_once()
        self.assertEqual(trainer.call_args.kwargs["error_budget"], 0.3)
        metric = record["metrics"]
        previous = independent_score(fit.pruned.previous.sites, fit.screen.weights, fit.screen.bias)
        self.assertAlmostEqual(metric["f3_previous"], prediction_metric(previous, design.test.y, design.test.times))
        self.assertAlmostEqual(metric["f3_minus_previous"], metric["f3"] - metric["f3_previous"])
        self.assertAlmostEqual(metric["fdp_minus_previous"], metric["fdp"] - metric["previous_fdp"])
        self.assertLessEqual(max(record["previous_relative_errors"]), .30)
        for prefix in ("", "previous_"):
            indices = record[prefix + "selected_indices"]
            self.assertEqual(list(map(len, indices)), record[prefix + "rows_selected"])
            self.assertEqual(sum(map(len, indices)), metric[prefix + "selected"])
        scores = fit.dense.cox_activity.numpy()
        self.assertFalse(np.any(fit.pruned.selected & (scores < 1.65)))
        expected = prediction_metric(old, design.test.y, design.test.times)
        self.assertAlmostEqual(metric["f3_additive"], expected)
        self.assertAlmostEqual(metric["f3_minus_additive"], metric["f3"] - expected)

    def test_matched_random_baseline_conditions_on_counts_at_each_site(self):
        truth = np.array([[1, 1, 1, 0], [0, 0, 0, 1]], dtype=bool)
        selected = np.array([[1, 1, 0, 1], [0, 0, 0, 1]], dtype=bool)
        stats = _support_metrics(selected, truth)
        self.assertEqual(stats["tp"], 3)
        # Site counts (3, 1) yield an expectation of 2.5, vs 2 if pooled.
        self.assertEqual(stats["expected_tp"], 2.5)
        self.assertEqual(stats["excess_tp"], 0.5)
        self.assertEqual(stats["youden_j"], 0.5)
        for value in (False, True):
            stats = _support_metrics(np.full_like(selected, value), truth)
            self.assertEqual(stats["excess_tp"], 0)
            self.assertEqual(stats["youden_j"], 0)
            self.assertEqual(stats["fully_kept_site_fraction"], float(value))
            self.assertEqual(stats["fully_pruned_site_fraction"], float(not value))

    def test_ehr_size_payload_seeds_and_recovery(self):
        study = run_study("ehr", n_patients=250, replications=1, device="cpu")
        cfg = study["config"]
        self.assertEqual(cfg["protocol"], "trans-vfl-2")
        self.assertEqual(cfg["seed"], 202701)
        self.assertEqual(cfg["error_budget"], 0.05)
        self.assertEqual(cfg["ranking_rows"], 1024)
        self.assertEqual(cfg["cutoff"], 1e-6)
        self.assertEqual(cfg["n_screen"], 120)
        self.assertEqual(cfg["n_fit"], 150)
        self.assertEqual(cfg["protocol_bytes"]["f1"], 2 * 4 * 20 * 150 * 160)
        self.assertEqual(cfg["protocol_bytes"]["f3"] - cfg["protocol_bytes"]["f1"], 76820)
        self.assertEqual(cfg["protocol_bytes"]["f2"], cfg["protocol_bytes"]["f3"])
        record = study["replicates"][0]
        self.assertEqual(len(set(record["seeds"].values())), 3)
        m = record["metrics"]
        self.assertLessEqual(0, m["f3"])
        self.assertLessEqual(m["f3"], 1)
        self.assertAlmostEqual(m["f3_minus_f2"], m["f3"] - m["f2"])
        self.assertAlmostEqual(m["rows_per_site"], 20 * m["tpr"] + 30 * (1 - m["tnr"]))
        self.assertIsNone(study["summary"]["f3"]["mcse"])
        self.assertEqual(len(record["relative_errors"]), 20)
        self.assertAlmostEqual(m["mean_relative_error"], np.mean(record["relative_errors"]))
        self.assertEqual(m["max_relative_error"], max(record["relative_errors"]))
        self.assertLessEqual(m["max_relative_error"], cfg["error_budget"] + 1e-7)
        fallback = sum(p == 0 and k > 0 for p, k in zip(record["local_penalties"], record["components_per_site"]))
        self.assertAlmostEqual(m["dense_fallback_rate"], fallback / 20)
        for prefix in ("", "additive_"):
            counts = np.asarray(record[prefix + "rows_selected"])
            self.assertEqual(len(record[prefix + "local_penalties"]), 20)
            self.assertEqual(m[prefix + "selected"], counts.sum())
            self.assertAlmostEqual(m[prefix + "fully_kept_site_fraction"], np.mean(counts == 50))
            self.assertAlmostEqual(m[prefix + "fully_pruned_site_fraction"], np.mean(counts == 0))
            self.assertAlmostEqual(m[prefix + "expected_tp"], 0.4 * counts.sum())
            self.assertAlmostEqual(m[prefix + "youden_j"], m[prefix + "tpr"] + m[prefix + "tnr"] - 1)
        for key in ("selected", "tpr", "tnr", "fdp", "excess_tp", "youden_j"):
            self.assertAlmostEqual(m[key + "_minus_additive"], m[key] - m["additive_" + key])

    @patch("trans_vfl.simulations.sleep")
    def test_atomic_checkpoint_waits_for_reader_and_reports_persistent_lock(self, pause):
        temp, dest = Mock(), Path("results.json")
        temp.replace.side_effect = [PermissionError(), None]
        _replace_checkpoint(temp, dest)
        temp.replace.assert_called_with(dest)
        self.assertEqual(temp.replace.call_count, 2)
        pause.assert_called_once()
        temp.replace.side_effect = PermissionError()
        with self.assertRaises(PermissionError):
            _replace_checkpoint(temp, dest)

    def test_checkpoint_resume_and_survival(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.json"
            opts = dict(replications=2, checkpoint=path, device="cpu", seed=22)
            result = run_study("genomic", **opts)
            saved = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(result, saved)
            self.assertEqual(saved["config"]["protocol"], "trans-vfl-3")
            self.assertEqual(saved["config"]["error_budget"], 0.3)
            self.assertEqual(saved["config"]["cox_cutoff"], 1.65)
            self.assertEqual(saved["config"]["error_budget_applies_to"], "previous")
            self.assertEqual(saved["config"]["metric"], "ipcw_concordance_tau5")
            self.assertEqual(saved["config"]["protocol_bytes"]["f3"], 1_574_410)
            self.assertEqual(saved["summary"]["censored"]["n"], 2)
            self.assertNotEqual(saved["replicates"][0]["seeds"], saved["replicates"][1]["seeds"])
            with patch("trans_vfl.simulations.fit_trans_vfl") as train:
                self.assertEqual(run_study("genomic", **opts), result)
                train.assert_not_called()
            saved["replicates"].pop()
            path.write_text(json.dumps(saved), encoding="utf-8")
            resumed = run_study("genomic", **opts)
            for key in ("f1", "f2", "f3", "f3_minus_f2", "fdp", "selected",
                        "f3_additive", "f3_minus_additive", "additive_fdp", "excess_tp"):
                self.assertEqual(resumed["summary"][key], result["summary"][key])
            with self.assertRaisesRegex(ValueError, "configuration"):
                run_study("genomic", **{**opts, "seed": 1})
            with self.assertRaisesRegex(ValueError, "configuration"):
                run_study("genomic", error_budget=0.2, **opts)
            with self.assertRaisesRegex(ValueError, "configuration"):
                run_study("genomic", cox_cutoff=1.25, **opts)
            saved["config"]["protocol"] = "trans-vfl-2"
            path.write_text(json.dumps(saved), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "configuration"):
                run_study("genomic", **opts)

    def test_cli_forwards_explicit_budget_and_uses_fresh_seed(self):
        with patch("sys.argv", ["run_genomic_simulation.py", "--error-budget", "0.12"]), \
                patch("trans_vfl.simulations.run_study") as run, patch("builtins.print"):
            run.return_value = {"config": {"error_budget": 0.12}, "summary": {}, "replicates": []}
            main("genomic")
        self.assertEqual(run.call_args.kwargs["seed"], 202702)
        self.assertEqual(run.call_args.kwargs["replications"], 500)
        self.assertEqual(run.call_args.kwargs["cox_cutoff"], 1.65)
        self.assertEqual(run.call_args.kwargs["error_budget"], 0.12)

    def test_invalid_error_budgets_fail_before_training(self):
        for budget in (-0.01, 1.01, np.nan, np.inf):
            with self.assertRaisesRegex(ValueError, "error_budget"):
                run_study("genomic", replications=1, device="cpu", error_budget=budget)

    def test_cutoff_validation_and_isolation_from_previous_rule(self):
        for kind, cutoff in (("ehr", 1.5), ("genomic", -1.), ("genomic", np.inf), ("genomic", np.nan)):
            with self.assertRaisesRegex(ValueError, "cox_cutoff"):
                run_study(kind, cox_cutoff=cutoff, seed=0, replications=1)
        opts = dict(seed=0, replications=1, device="cpu")
        before = run_study("genomic", **opts)["replicates"][0]
        strict = run_study("genomic", cox_cutoff=1e6, **opts)["replicates"][0]
        self.assertGreater(before["metrics"]["selected"], 0)
        self.assertEqual(strict["metrics"]["selected"], 0)
        self.assertEqual(strict["metrics"]["empty_selection"], 1)
        for k in ("f1", "f2", "f3_previous", "f3_additive", "previous_fdp", "previous_selected"):
            self.assertEqual(before["metrics"][k], strict["metrics"][k])

    def test_mcse_skips_undefined_concordance(self):
        s = summarize([{"metrics": {"f3": x}} for x in (0.25, None, 0.75)])["f3"]
        self.assertEqual(s["n"], 2)
        self.assertEqual(s["mean"], 0.5)
        self.assertAlmostEqual(s["mcse"], 0.25)
        self.assertIsNone(summarize([{"metrics": {"f3": None}}])["f3"]["mean"])


if __name__ == "__main__":
    unittest.main()
