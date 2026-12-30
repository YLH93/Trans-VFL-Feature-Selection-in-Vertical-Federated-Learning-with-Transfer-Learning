"""Paired Trans-VFL replications for Sections 4.1 and 4.2.

Each replicate starts from a new data draw. The same Stage 1 fit supplies
all three predictors. The generator's support is used only for evaluation.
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
from .pruning import ROW_CUTOFF, SPARSITY_WEIGHT
from .screening import DEFAULT_GRID

PROTOCOL = "trans-vfl-manuscript-1"


def _replicate(kind, n_patients, seed, index, device):
    seeds = np.random.SeedSequence([seed, index]).generate_state(3).tolist()
    design = make_design(kind, n_patients, seeds[0])
    train = design.train
    x = torch.as_tensor(train.x, device=device)
    validation = torch.as_tensor(design.validation.x, device=device)
    fit = fit_trans_vfl(x, train.y, validation, times=train.times,
                        stage1_seed=seeds[1], stage2_seed=seeds[2])
    screen, pruned = fit.screen, fit.pruned
    test = design.test
    scores = fit.predict_three(torch.as_tensor(test.x, device=device))
    if not np.isfinite(scores).all():
        raise FloatingPointError(f"non-finite prediction in replicate {index}")
    f1, f2, f3 = [prediction_metric(s, test.y, test.times) for s in scores]
    metrics = recovery_metrics(pruned.selected, design.truth)
    metrics.update(
        f1=f1, f2=f2, f3=f3, f3_minus_f1=f3 - f1, f3_minus_f2=f3 - f2,
        screened_components=int(screen.mask.sum()),
        empty_sites=int((~screen.mask.any(axis=1)).sum()),
        screening_failures=screen.failures, pruning_failures=pruned.failures,
        f1_seconds=fit.cumulative_seconds[0], f2_seconds=fit.cumulative_seconds[1],
        f3_seconds=fit.cumulative_seconds[2],
    )
    if test.times is not None:
        metrics["censored"] = float(1 - test.y.mean())
    return {
        "index": index, "seeds": dict(zip(("data", "stage1", "stage2"), seeds)),
        "server_penalty": screen.penalty,
        "components_per_site": screen.mask.sum(axis=1).tolist(),
        "local_penalties": pruned.penalties.tolist(),
        "rows_selected": pruned.selected.sum(axis=1).tolist(),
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


def run_study(kind, *, replications=100, n_patients=None, seed=0, device="auto",
              checkpoint=None, progress=False):
    """Run or resume a seeded study. Defaults are the manuscript designs."""
    if kind not in ("ehr", "genomic") or replications < 1 or seed < 0:
        raise ValueError("expected ehr or genomic, positive replications and a nonnegative seed")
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
        "protocol": PROTOCOL, "kind": kind, "n_patients": n_patients, "sites": m,
        "n_fit": n, "n_screen": n2, "seed": seed, "replications": replications,
        "metric": "accuracy" if kind == "ehr" else "ipcw_concordance_tau5",
        "epochs": 20, "grid": list(DEFAULT_GRID), "max_steps": 100, "cutoff": ROW_CUTOFF,
        "stage3_rule": "additive", "sparsity_weight": SPARSITY_WEIGHT,
        "protocol_bytes": {"f1": dense_bytes, "f2": dense_bytes + extra, "f3": dense_bytes + extra},
        "device": str(device), "torch": str(torch.__version__), "numpy": np.__version__,
        "python": platform.python_version(),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    }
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
        record = _replicate(kind, n_patients, seed, index, device)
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
