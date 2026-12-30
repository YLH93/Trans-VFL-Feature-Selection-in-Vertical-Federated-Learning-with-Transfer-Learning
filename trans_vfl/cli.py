"""Command-line interface shared by the two manuscript simulations."""

from __future__ import annotations

import argparse
from pathlib import Path

from .pruning import COX_CUTOFF
from .simulations import STUDY_SEEDS, STUDY_SIZES


def print_summary(summary: dict) -> None:
    """Display replicate statistics without treating undefined values as zero."""
    def fmt(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.6f}"

    width = max(map(len, ("Metric", *summary)))
    print(f"{'Metric':<{width}}  {'Mean':>13}  {'SD':>13}  {'MCSE':>13}  {'N':>5}")
    for name, stats in summary.items():
        print(f"{name:<{width}}  {fmt(stats['mean']):>13}  {fmt(stats['sd']):>13}  "
              f"{fmt(stats['mcse']):>13}  {stats['n']:>5}")


def main(kind: str) -> None:
    if kind == "ehr":
        title, patients, metric = "EHR", 100_000, "test accuracy"
    elif kind == "genomic":
        title, patients, metric = "Genomic", 200, "IPCW concordance through time 5"
    else:
        raise ValueError("expected 'ehr' or 'genomic'")

    parser = argparse.ArgumentParser(description=f"{title} simulation with Trans-VFL.")
    parser.add_argument("--patients", type=int, help=f"subjects per replicate (default {patients})")
    parser.add_argument("--replications", type=int, default=STUDY_SIZES[kind],
                        help="independent replicates (default %(default)s)")
    parser.add_argument("--seed", type=int, default=STUDY_SEEDS[kind], help="study seed (default %(default)s)")
    parser.add_argument(
        "--error-budget", type=float,
        help=("EHR validation error limit (default 0.05)" if kind == "ehr" else
              "validation error limit for the v0.3 comparator only (default 0.30)"),
    )
    if kind == "genomic":
        parser.add_argument("--cox-cutoff", type=float, default=COX_CUTOFF,
                            help="minimum standardized gradient association (default %(default)s)")
    parser.add_argument("--device", default="auto", help="training device, e.g. auto, cpu, cuda (default auto)")
    parser.add_argument("--output", type=Path, help="JSON checkpoint to save or resume")
    args = parser.parse_args()

    from .simulations import run_study

    result = run_study(
        kind,
        replications=args.replications,
        n_patients=args.patients,
        seed=args.seed,
        error_budget=args.error_budget,
        cox_cutoff=getattr(args, "cox_cutoff", None),
        device=args.device,
        checkpoint=args.output,
        progress=True,
    )
    print(f"\n{title} simulation | Replicates = {len(result['replicates'])} | "
          f"{patients if args.patients is None else args.patients} subjects per replicate")
    print(f"f1 (dense), f2 (screened), f3 (pruned) report {metric} on the unit scale.")
    if kind == "genomic":
        print(f"Stage 3 Cox cutoff = {args.cox_cutoff:g}. "
              f"f3_previous uses the v0.3 budget of {result['config']['error_budget']:g}.")
    else:
        print(f"Stage 3 error budget = {result['config']['error_budget']:g}.")
    print("Metrics ending in _minus_additive subtract the original additive rule.")
    print("Mean fdp estimates FDR. N counts evaluable replicates.")
    print_summary(result["summary"])
    if args.output is not None:
        print(f"Results saved to {args.output}")
