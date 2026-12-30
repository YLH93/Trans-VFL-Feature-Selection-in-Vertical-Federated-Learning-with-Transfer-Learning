"""Command-line interface shared by the two manuscript simulations."""

from __future__ import annotations

import argparse
from pathlib import Path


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

    parser = argparse.ArgumentParser(description=f"{title} simulation with the Trans-VFL manuscript protocol.")
    parser.add_argument("--patients", type=int, help=f"subjects per replicate (default {patients})")
    parser.add_argument("--replications", type=int, default=100, help="independent replicates (default 100)")
    parser.add_argument("--seed", type=int, default=0, help="study seed (default 0)")
    parser.add_argument("--device", default="auto", help="training device, e.g. auto, cpu, cuda (default auto)")
    parser.add_argument("--output", type=Path, help="JSON checkpoint to save or resume")
    args = parser.parse_args()

    from .simulations import run_study

    result = run_study(
        kind,
        replications=args.replications,
        n_patients=args.patients,
        seed=args.seed,
        device=args.device,
        checkpoint=args.output,
        progress=True,
    )
    print(f"\n{title} simulation | Replicates = {len(result['replicates'])} | "
          f"{patients if args.patients is None else args.patients} subjects per replicate")
    print(f"f1 (dense), f2 (screened), f3 (pruned) report {metric} on the unit scale.")
    print("Stage 3 uses the manuscript's additive validation criterion (Section 4).")
    print("Mean fdp estimates FDR. N counts evaluable replicates.")
    print_summary(result["summary"])
    if args.output is not None:
        print(f"Results saved to {args.output}")
