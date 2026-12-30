"""Inspect Stage 3 validation choices in a single replicate without test labels."""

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
from trans_vfl.pruning import ROW_CUTOFF, SPARSITY_WEIGHT, prune_sites
from trans_vfl.screening import DEFAULT_GRID, screen_embeddings


@torch.no_grad()
def validate_grid(x, validation, sites, mask):
    """Fit each penalty once. Apply the Section 4 sensitivity settings separately."""
    keep = torch.tensor(mask, device=x.device)[:, None, :]
    reference = embed(validation, sites) * keep
    reference_energy = 0.5 * reference.square().sum((1, 2), dtype=torch.float64) / validation.shape[1]
    settings = [(SPARSITY_WEIGHT, ROW_CUTOFF), (0., ROW_CUTOFF), (0.1, ROW_CUTOFF),
                (SPARSITY_WEIGHT, 1e-7), (SPARSITY_WEIGHT, 1e-5)]
    candidates = []
    for penalty in DEFAULT_GRID:
        # A one-element grid returns that fit. Zero threshold keeps every
        # nonzero row until the individual sensitivity cutoffs are applied.
        fit = prune_sites(x, validation, sites, mask, grid=[penalty], tolerance=0.)
        if fit.failures:
            raise RuntimeError("line search failed in a diagnostic fit")
        w, *fixed = fit.sites
        norms = torch.linalg.vector_norm(w, dim=2)
        values = {}
        for cutoff in sorted({s[1] for s in settings}):
            retained = norms > cutoff
            candidate = (w * retained[:, :, None], *fixed)
            residual = embed(validation, candidate) * keep - reference
            loss = 0.5 * residual.square().sum((1, 2), dtype=torch.float64) / validation.shape[1]
            values[cutoff] = (loss.cpu().numpy(), retained.sum(1).cpu().numpy())
        candidates.append(values)

    energy = reference_energy.cpu().numpy()
    output = []
    for multiplier, cutoff in settings:
        losses = np.stack([c[cutoff][0] for c in candidates])
        rows = np.stack([c[cutoff][1] for c in candidates])
        scores = losses + multiplier * energy * (rows / x.shape[2])
        # Reverse the grid to prefer the largest minimizer, site by site.
        winners = len(DEFAULT_GRID) - 1 - scores[::-1].argmin(axis=0)
        nonempty = mask.any(axis=1)
        output.append({
            "weight_multiplier": multiplier, "row_cutoff": cutoff,
            "rows_selected": int(rows[winners, np.arange(len(winners))].sum()),
            "empty_sites": int((~nonempty).sum()),
            "local_penalties": np.where(nonempty, np.asarray(DEFAULT_GRID)[winners], 0.).tolist(),
            "rows_by_site": rows[winners, np.arange(len(winners))].tolist(),
            "candidates": [
                {"penalty": penalty, "rows_if_used_everywhere": int(rows[i].sum()),
                 "mean_validation_loss": float(losses[i].mean()),
                 "mean_penalized_score": float(scores[i].mean()),
                 "sites_choosing": int(((winners == i) & nonempty).sum())}
                for i, penalty in enumerate(DEFAULT_GRID)
            ],
        })
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["ehr", "genomic"])
    parser.add_argument("--index", type=int, default=0, help="zero-based replicate index")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    device = args.device or ("cuda" if args.kind == "ehr" and torch.cuda.is_available() else "cpu")
    seeds = np.random.SeedSequence([args.seed, args.index]).generate_state(3).tolist()
    design = make_design(args.kind, 100_000 if args.kind == "ehr" else 200, seeds[0])
    train = design.train
    x = torch.as_tensor(train.x, device=device)
    validation = torch.as_tensor(design.validation.x, device=device)
    dense = pretrain(x, train.y, train.times, seed=seeds[1])
    screen = screen_embeddings(embed(x, dense.sites), train.y, dense.weights, dense.bias,
                               times=train.times, seed=seeds[2])
    results = validate_grid(x, validation, dense.sites, screen.mask)
    report = {"kind": args.kind, "index": args.index, "seed": args.seed, "device": device,
              "server_penalty": screen.penalty, "settings": results}
    content = json.dumps(report, allow_nan=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(content + "\n", encoding="utf-8")
    print(content)


if __name__ == "__main__":
    main()
