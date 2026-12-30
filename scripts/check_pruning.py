"""Check the revised validation criterion without evaluating test outcomes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trans_vfl.designs import make_design
from trans_vfl.pretrain import embed, pretrain
from trans_vfl.pruning import default_budget, fit_pruning_path
from trans_vfl.screening import screen_embeddings


def check_budgets(kind, seed, index, device):
    """Evaluate multiple local error budgets on exactly the same fitted path."""
    seeds = np.random.SeedSequence([seed, index]).generate_state(3).tolist()
    design = make_design(kind, 100_000 if kind == "ehr" else 200, seeds[0])
    train = design.train
    x = torch.as_tensor(train.x, device=device)
    validation = torch.as_tensor(design.validation.x, device=device)
    dense = pretrain(x, train.y, train.times, seed=seeds[1])
    screen = screen_embeddings(embed(x, dense.sites), train.y, dense.weights, dense.bias,
                               times=train.times, seed=seeds[2])
    path = fit_pruning_path(x, validation, dense.sites, screen.mask, dense.row_activity)
    primary = default_budget(kind == "genomic")
    settings = []
    for budget in sorted({0., primary / 2, primary, 1.5 * primary}):
        fit = path.select(budget)
        settings.append({
            "error_budget": budget,
            "rows_selected": int(fit.selected.sum()),
            "rows_by_site": fit.selected.sum(1).tolist(),
            "local_penalties": fit.penalties.tolist(),
            "relative_errors": fit.relative_error.tolist(),
        })
    return {
        "kind": kind, "index": index, "seed": seed, "device": device,
        "primary_budget": primary, "server_penalty": screen.penalty,
        "components_per_site": screen.mask.sum(axis=1).tolist(),
        "additive_rows_by_site": path.additive.selected.sum(axis=1).tolist(),
        "pruning_failures": path.additive.failures, "settings": settings,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["ehr", "genomic"])
    parser.add_argument("--index", type=int, default=0, help="zero-based replicate index")
    parser.add_argument("--seed", type=int, default=202701)
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    device = args.device or ("cuda" if args.kind == "ehr" and torch.cuda.is_available() else "cpu")
    report = check_budgets(args.kind, args.seed, args.index, device)
    content = json.dumps(report, allow_nan=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(content + "\n", encoding="utf-8")
    print(content)


if __name__ == "__main__":
    main()
