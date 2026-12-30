"""Paired bounds for the historical v2 plan or the new v3 genomic study."""

from __future__ import annotations

import argparse
import json
from math import isfinite, sqrt
from pathlib import Path
from statistics import NormalDist, fmean, stdev

# The four historical v2 contrasts and four new v3 contrasts are separate families.
LOSS_LIMIT = {"ehr": 0.005, "genomic": 0.01}
CRITICAL = NormalDist().inv_cdf(1 - 0.05 / 4)


def _bound(differences, limit):
    n = len(differences)
    if n < 2:
        raise ValueError("paired MCSE requires at least two evaluable replicates")
    mean = fmean(differences)
    mcse = stdev(differences) / sqrt(n)
    lower = mean - CRITICAL * mcse
    return {
        "n": n, "difference": mean, "mcse": mcse, "lower": lower,
        "loss_limit": limit, "within_limit": lower > -limit,
    }


def comparisons(study):
    """Compute paired bounds. Only prediction contrasts omit undefined scores."""
    cfg, records = study["config"], study["replicates"]
    v3 = cfg["protocol"] == "trans-vfl-3"
    if cfg["kind"] not in LOSS_LIMIT or (v3 and cfg["kind"] != "genomic"):
        raise ValueError("unexpected study kind for this protocol")
    if cfg["protocol"] not in ("trans-vfl-2", "trans-vfl-3") or len(records) != cfg["replications"]:
        raise ValueError("expected a complete trans-vfl-2 or trans-vfl-3 checkpoint")
    rows = [r["metrics"] for r in records]
    references = ("f3_previous", "f2", "f3_additive") if v3 else ("f2", "f3_additive")
    scores = ("f3", *references)
    for row in rows:
        if any(key not in row or (row[key] is not None and not isfinite(row[key])) for key in scores):
            raise ValueError("expected finite prediction metrics or explicit null values")
    evaluable = [r for r in rows if all(r[key] is not None for key in scores)]
    results = {
        ref: _bound([r["f3"] - r[ref] for r in evaluable], LOSS_LIMIT[cfg["kind"]])
        for ref in references
    }
    if v3:
        # Positive means a lower mean FDP. Support is known even without comparable pairs.
        if any(r.get(k) is None or not 0 <= r[k] <= 1 for r in rows for k in ("previous_fdp", "fdp")):
            raise ValueError("each replicate must have both FDPs in [0, 1]")
        results["fdr_reduction"] = _bound([r["previous_fdp"] - r["fdp"] for r in rows], 0.0)
    return results


def validate_plan(study, kind):
    """Keep development runs and incomplete or flagged checkpoints out of the CLI."""
    cfg, records = study["config"], study["replicates"]
    v3 = cfg["protocol"] == "trans-vfl-3"
    if cfg["kind"] != kind or (v3 and kind != "genomic") or cfg["protocol"] not in ("trans-vfl-2", "trans-vfl-3"):
        raise ValueError(f"unexpected {kind} checkpoint or protocol")
    expected = dict(seed=202702 if v3 else 202701, replications=500 if v3 else 100, cutoff=1e-6)
    if kind == "ehr":
        expected.update(n_patients=100_000, sites=20, n_fit=60_000, n_screen=6000,
                        error_budget=0.05, metric="accuracy")
    else:
        expected.update(n_patients=200, sites=10, n_fit=120, n_screen=120,
                        error_budget=0.30, metric="ipcw_concordance_tau5")
    if v3:
        expected["cox_cutoff"] = 1.65
    for key, value in expected.items():
        if cfg.get(key) != value:
            raise ValueError(f"{kind} plan requires {key}={value}")
    if [r.get("index") for r in records] != list(range(expected["replications"])):
        raise ValueError(f"expected complete, ordered {kind} replicate indices")
    for r in records:
        for flag in ("screening_failures", "pruning_failures"):
            if r["metrics"].get(flag) != 0:
                raise ValueError(f"{kind} replicate {r['index']} requires review of {flag}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ehr", type=Path)
    parser.add_argument("genomic", type=Path)
    args = parser.parse_args()
    results = {}
    for kind in LOSS_LIMIT:
        data = json.loads(getattr(args, kind).read_text(encoding="utf-8"))
        validate_plan(data, kind)
        results[kind] = comparisons(data)
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
