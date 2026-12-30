"""End-to-end checks of the shared server, the two designs and saved results."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from trans_vfl import fit_trans_vfl, screen_embeddings, select_embedding_components
from trans_vfl.designs import make_design
from trans_vfl.simulations import run_study, summarize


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

    def test_ehr_size_payload_seeds_and_recovery(self):
        study = run_study("ehr", n_patients=250, replications=1, device="cpu")
        cfg = study["config"]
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

    def test_mcse_skips_undefined_concordance(self):
        s = summarize([{"metrics": {"f3": x}} for x in (0.25, None, 0.75)])["f3"]
        self.assertEqual(s["n"], 2)
        self.assertEqual(s["mean"], 0.5)
        self.assertAlmostEqual(s["mcse"], 0.25)
        self.assertIsNone(summarize([{"metrics": {"f3": None}}])["f3"]["mean"])


if __name__ == "__main__":
    unittest.main()
