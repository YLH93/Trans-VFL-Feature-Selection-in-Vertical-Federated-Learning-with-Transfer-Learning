"""End-to-end checks of the shared server, the two designs and saved results."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

from trans_vfl import fit_trans_vfl, screen_embeddings, select_embedding_components
from scripts.check_pruning import validate_grid
from trans_vfl.cli import main
from trans_vfl.designs import make_design
from trans_vfl.simulations import _replace_checkpoint, run_study, summarize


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

    def test_both_outcomes_use_the_section_four_additive_choice(self):
        for kind in ("ehr", "genomic"):
            with self.subTest(kind=kind):
                d = make_design(kind, 200, 11)
                train = d.train
                x, validation = torch.from_numpy(train.x), torch.from_numpy(d.validation.x)
                fit = fit_trans_vfl(x, train.y, validation, times=train.times)
                # Re-score the unthresholded fits independently in the diagnostic.
                reports = validate_grid(x, validation, fit.dense.sites, fit.screen.mask)
                self.assertEqual([(v["weight_multiplier"], v["row_cutoff"]) for v in reports],
                                 [(.01, 1e-6), (0., 1e-6), (.1, 1e-6), (.01, 1e-7), (.01, 1e-5)])
                np.testing.assert_array_equal(fit.pruned.penalties, reports[0]["local_penalties"])
                np.testing.assert_array_equal(fit.pruned.selected.sum(1), reports[0]["rows_by_site"])
                for before, after in zip(fit.dense.sites[1:], fit.pruned.sites[1:]):
                    self.assertIs(before, after)

    def test_default_cli_uses_100_draws_and_no_tuning_experiment(self):
        for kind in ("ehr", "genomic"):
            with self.subTest(kind=kind), patch("sys.argv", ["runner"]), \
                    patch("trans_vfl.simulations.run_study") as run, patch("builtins.print"):
                run.return_value = {"summary": {}, "replicates": []}
                main(kind)
                run.assert_called_once_with(kind, replications=100, seed=0, n_patients=None,
                                            device="auto", checkpoint=None, progress=True)

    def test_ehr_size_payload_seeds_and_recovery(self):
        study = run_study("ehr", n_patients=250, replications=1, device="cpu")
        cfg = study["config"]
        self.assertEqual(cfg["protocol"], "trans-vfl-manuscript-1")
        self.assertEqual(cfg["stage3_rule"], "additive")
        self.assertEqual(cfg["sparsity_weight"], 0.01)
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
            opts = dict(replications=2, checkpoint=path, device="cpu")
            result = run_study("genomic", **opts)
            saved = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(result, saved)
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
            for key in ("f1", "f2", "f3", "f3_minus_f2", "fdp", "selected"):
                self.assertEqual(resumed["summary"][key], result["summary"][key])
            with self.assertRaisesRegex(ValueError, "configuration"):
                run_study("genomic", seed=1, **opts)

    def test_experimental_checkpoints_cannot_resume_as_manuscript_results(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.json"
            for kind, protocol in (("ehr", "trans-vfl-2"), ("genomic", "trans-vfl-3")):
                archive = json.dumps({"config": {"protocol": protocol, "kind": kind}})
                path.write_text(archive, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "configuration"):
                    run_study(kind, checkpoint=path, device="cpu")
                self.assertEqual(path.read_text(encoding="utf-8"), archive)

    def test_mcse_skips_undefined_concordance(self):
        s = summarize([{"metrics": {"f3": x}} for x in (0.25, None, 0.75)])["f3"]
        self.assertEqual(s["n"], 2)
        self.assertEqual(s["mean"], 0.5)
        self.assertAlmostEqual(s["mcse"], 0.25)
        self.assertIsNone(summarize([{"metrics": {"f3": None}}])["f3"]["mean"])


if __name__ == "__main__":
    unittest.main()
