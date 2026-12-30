"""Paired Trans-VFL replications for Sections 4.1 and 4.2.

The Stage 3 selection rules share the data draw, Stage 1 fit, frozen
Stage 2 server and local penalty fits. Truth enters only after fitting.
"""

from __future__ import annotations

import json
import platform
from pathlib import Path
from time import sleep

import numpy as np
import torch

from .designs import make_design, prediction_metric, recovery_metrics
from .core import fit_trans_vfl
from .pretrain import embed
from .pruning import COX_CUTOFF, RANKING_ROWS, default_budget
from .screening import DEFAULT_GRID


STUDY_SEEDS = {"ehr": 202701, "genomic": 202702}
STUDY_SIZES = {"ehr": 100, "genomic": 500}


def _support_metrics(selected, truth):
    """Compare recovery with uniform random selection of the same count at each site."""
    metrics = recovery_metrics(selected, truth)
    counts = selected.sum(axis=1)
    width = truth.shape[1]
    # Each active feature at site m has inclusion probability counts[m] / width.
    expected = float(counts @ truth.sum(axis=1)) / width
    metrics.update(
        expected_tp=expected,
        excess_tp=metrics["tp"] - expected,
        youden_j=metrics["tpr"] + metrics["tnr"] - 1.0,
        fully_kept_site_fraction=float(np.mean(counts == width)),
        fully_pruned_site_fraction=float(np.mean(counts == 0)),
    )
    return metrics


def _replicate(kind, n_patients, seed, index, device, error_budget, cox_cutoff=None):
    seeds = np.random.SeedSequence([seed, index]).generate_state(3).tolist()
    design = make_design(kind, n_patients, seeds[0])
    train = design.train
    x = torch.as_tensor(train.x, device=device)
    validation = torch.as_tensor(design.validation.x, device=device)
    fit = fit_trans_vfl(x, train.y, validation, times=train.times,
                        stage1_seed=seeds[1], stage2_seed=seeds[2], error_budget=error_budget,
                        cox_cutoff=cox_cutoff)
    screen, pruned = fit.screen, fit.pruned
    additive = pruned.additive
    test = design.test
    test_x = torch.as_tensor(test.x, device=device)
    additive_scores = screen.predict(embed(test_x, additive.sites).cpu().numpy())
    scores = (*fit.predict_three(test_x), additive_scores)
    if not np.isfinite(scores).all():
        raise FloatingPointError(f"non-finite prediction in replicate {index}")
    f1, f2, f3, f3_additive = [prediction_metric(s, test.y, test.times) for s in scores]

    metrics = _support_metrics(pruned.selected, design.truth)
    old = _support_metrics(additive.selected, design.truth)
    metrics.update({f"additive_{k}": v for k, v in old.items()})
    for k in ("tpr", "tnr", "fdp", "selected", "excess_tp", "youden_j"):
        metrics[f"{k}_minus_additive"] = metrics[k] - old[k]

    # Zero penalty identifies a fallback only when the site's screen is nonempty.
    nonempty = screen.mask.any(axis=1)
    metrics.update(
        f1=f1, f2=f2, f3=f3, f3_minus_f1=f3 - f1, f3_minus_f2=f3 - f2,
        f3_additive=f3_additive, f3_minus_additive=f3 - f3_additive,
        mean_relative_error=float(pruned.relative_error.mean()),
        max_relative_error=float(pruned.relative_error.max()),
        dense_fallback_rate=float(np.mean((pruned.penalties == 0) & nonempty)),
        screened_components=int(screen.mask.sum()),
        empty_sites=int((~nonempty).sum()),
        screening_failures=screen.failures, pruning_failures=pruned.failures,
        f1_seconds=fit.cumulative_seconds[0], f2_seconds=fit.cumulative_seconds[1],
        f3_seconds=fit.cumulative_seconds[2],
    )
    paired = {}
    if test.times is not None:
        previous = pruned.previous
        previous_scores = screen.predict(embed(test_x, previous.sites).cpu().numpy())
        if not np.isfinite(previous_scores).all():
            raise FloatingPointError(f"non-finite reference prediction in replicate {index}")
        reference = _support_metrics(previous.selected, design.truth)
        metrics.update({f"previous_{key}": value for key, value in reference.items()})
        for key in ("tpr", "tnr", "fdp", "selected", "tp", "fp", "excess_tp", "youden_j"):
            metrics[f"{key}_minus_previous"] = metrics[key] - reference[key]
        prior = prediction_metric(previous_scores, test.y, test.times)
        metrics.update(
            censored=float(1 - test.y.mean()), f3_previous=prior, f3_minus_previous=f3 - prior,
            empty_selection=int(not pruned.selected.any()),
            previous_empty_selection=int(not previous.selected.any()),
            previous_dense_fallback_rate=float(np.mean((previous.penalties == 0) & nonempty)),
        )
        paired = {
            "previous_local_penalties": previous.penalties.tolist(),
            "previous_rows_selected": previous.selected.sum(axis=1).tolist(),
            "previous_relative_errors": previous.relative_error.tolist(),
            "selected_indices": [np.flatnonzero(row).tolist() for row in pruned.selected],
            "previous_selected_indices": [np.flatnonzero(row).tolist() for row in previous.selected],
        }
    return {
        **paired,
        "index": index, "seeds": dict(zip(("data", "stage1", "stage2"), seeds)),
        "server_penalty": screen.penalty,
        "components_per_site": screen.mask.sum(axis=1).tolist(),
        "local_penalties": pruned.penalties.tolist(),
        "rows_selected": pruned.selected.sum(axis=1).tolist(),
        "relative_errors": [float(e) if np.isfinite(e) else None for e in pruned.relative_error],
        "additive_local_penalties": additive.penalties.tolist(),
        "additive_rows_selected": additive.selected.sum(axis=1).tolist(),
        "metrics": {k: v if np.isfinite(v) else None for k, v in metrics.items()},
    }


def summarize(records):
    """Sample SD and Monte Carlo SE over evaluable replicates only."""
    summary = {}
    for key in records[0]["metrics"]:
        values = [r["metrics"][key] for r in records if r["metrics"][key] is not None]
        n = len(values)
        sd = float(np.std(values, ddof=1)) if n > 1 else None
        summary[key] = {
            "n": n, "mean": float(np.mean(values)) if n else None, "sd": sd,
            "mcse": float(sd / np.sqrt(n)) if n > 1 else None,
        }
    return summary


def _replace_checkpoint(temp, path):
    # On Windows a concurrent progress reader can briefly block atomic replace.
    for delay in (0.05, 0.1, 0.2, 0.4, 0.8):
        try:
            temp.replace(path)
            return
        except PermissionError:
            sleep(delay)
    temp.replace(path)  # Propagate persistent failures without deleting either file.


def run_study(kind, *, replications=None, n_patients=None, seed=None, device="auto",
              checkpoint=None, progress=False, error_budget=None, cox_cutoff=None):
    """Run or resume a seeded study with the design in evaluation.md."""
    if kind not in STUDY_SEEDS:
        raise ValueError("expected ehr or genomic")
    if seed is None:
        seed = STUDY_SEEDS[kind]
    if replications is None:
        replications = STUDY_SIZES[kind]
    if replications < 1 or seed < 0:
        raise ValueError("expected positive replications and a nonnegative seed")
    if kind == "genomic":
        cox_cutoff = COX_CUTOFF if cox_cutoff is None else float(cox_cutoff)
        if not np.isfinite(cox_cutoff) or cox_cutoff < 0:
            raise ValueError("cox_cutoff must be finite and nonnegative")
    elif cox_cutoff is not None:
        raise ValueError("cox_cutoff applies only to the genomic study")
    if error_budget is None:
        error_budget = default_budget(kind == "genomic")
    error_budget = float(error_budget)
    if not np.isfinite(error_budget) or not 0 <= error_budget <= 1:
        raise ValueError("error_budget must be finite and in [0, 1]")
    if n_patients is None:
        n_patients = 100_000 if kind == "ehr" else 200
    if device == "auto":
        device = "cuda" if kind == "ehr" and torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    m = 20 if kind == "ehr" else 10
    n = 3 * n_patients // 5
    n2 = min(n, max(120, (n + 9) // 10))
    dense_bytes = 2 * 4 * 20 * n * m * 8
    extra = 4 * n2 * m * 8 + m
    config = {
        "protocol": "trans-vfl-2", "kind": kind, "n_patients": n_patients, "sites": m,
        "n_fit": n, "n_screen": n2, "seed": seed, "replications": replications,
        "metric": "accuracy" if kind == "ehr" else "ipcw_concordance_tau5",
        "epochs": 20, "grid": list(DEFAULT_GRID), "max_steps": 100, "cutoff": 1e-6,
        "error_budget": error_budget, "ranking_rows": RANKING_ROWS,
        "protocol_bytes": {"f1": dense_bytes, "f2": dense_bytes + extra, "f3": dense_bytes + extra},
        "device": str(device), "torch": str(torch.__version__), "numpy": np.__version__,
        "python": platform.python_version(),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    }
    if kind == "genomic":
        config.update(protocol="trans-vfl-3", cox_cutoff=cox_cutoff,
                      criterion="first_cox_gradient", error_budget_applies_to="previous")
    path = Path(checkpoint) if checkpoint is not None else None
    records = []
    if path is not None and path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["config"] != config:
            raise ValueError("checkpoint configuration differs, choose a new output path")
        records = saved["replicates"]
        if len(records) > replications or [r["index"] for r in records] != list(range(len(records))):
            raise ValueError("invalid replicate indices")
    for index in range(len(records), replications):
        record = _replicate(kind, n_patients, seed, index, device, error_budget, cox_cutoff)
        records.append(record)
        if path is not None:
            path.parent.mkdir(exist_ok=True, parents=True)
            temp = path.with_suffix(path.suffix + ".partial")
            payload = {"config": config, "summary": summarize(records), "replicates": records}
            temp.write_text(json.dumps(payload, allow_nan=False, indent=2) + "\n", encoding="utf-8")
            _replace_checkpoint(temp, path)
        if progress:
            row = record["metrics"]
            print(f"{kind} {index + 1}/{replications}  f3={row['f3']}  "
                  f"selected={int(row['selected'])}  fit={row['f3_seconds']:.2f}s", flush=True)
    return {"config": config, "summary": summarize(records), "replicates": records}
