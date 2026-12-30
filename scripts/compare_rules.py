"""Compute the four paired comparisons specified in evaluation.md."""

from __future__ import annotations

import argparse
import json
from math import sqrt
from pathlib import Path
from statistics import NormalDist, fmean, stdev

# Margins on the unit scale. These are simulation sensitivity thresholds.
LOSS_LIMIT = {"ehr": 0.005, "genomic": 0.01}
CRITICAL = NormalDist().inv_cdf(1 - 0.05 / 4)


def comparisons(study):
    """Compute lower bounds from paired scores, skipping undefined replicates."""
    cfg, records = study["config"], study["replicates"]
    if cfg["protocol"] != "trans-vfl-2" or len(records) != cfg["replications"]:
        raise ValueError("expected a complete trans-vfl-2 checkpoint")
    rows = [r["metrics"] for r in records]
    scores = ("f3", "f2", "f3_additive")
    evaluable = [r for r in rows if all(r[key] is not None for key in scores)]
    n = len(evaluable)
    if n < 2:
        raise ValueError("paired MCSE requires at least two evaluable replicates")
    limit = LOSS_LIMIT[cfg["kind"]]
    results = {}
    for reference in scores[1:]:
        differences = [r["f3"] - r[reference] for r in evaluable]
        mean = fmean(differences)
        mcse = stdev(differences) / sqrt(n)
        lower = mean - CRITICAL * mcse
        results[reference] = {
            "n": n, "difference": mean, "mcse": mcse, "lower": lower,
            "loss_limit": limit, "within_limit": lower > -limit,
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ehr", type=Path)
    parser.add_argument("genomic", type=Path)
    args = parser.parse_args()
    results = {}
    for kind in LOSS_LIMIT:
        data = json.loads(getattr(args, kind).read_text(encoding="utf-8"))
        if data["config"]["kind"] != kind:
            raise ValueError(f"expected the {kind} checkpoint")
        results[kind] = comparisons(data)
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
