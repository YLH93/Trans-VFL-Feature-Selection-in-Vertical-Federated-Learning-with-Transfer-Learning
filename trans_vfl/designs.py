"""Data generators and held-out evaluation for manuscript Sections 4.1 and 4.2."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Split:
    """Aligned site blocks (sites, subjects, features) and server-side outcomes."""

    x: np.ndarray
    y: np.ndarray  # binary response or event indicator
    times: np.ndarray | None


@dataclass(frozen=True)
class Design:
    train: Split
    validation: Split
    test: Split
    truth: np.ndarray  # evaluation only, indexed by (site, local coordinate)


def _standardize(block: np.ndarray, n_fit: int) -> None:
    """Scale a (features, subjects) block in place, using only fitting subjects."""
    fit = block[:, :n_fit]
    mean = fit.mean(axis=1, dtype=np.float64, keepdims=True)
    sd = fit.std(axis=1, dtype=np.float64, keepdims=True)
    block -= mean
    np.divide(block, sd, out=block, where=sd > 0)
    block[sd[:, 0] == 0] = 0


def make_design(kind: str, n_patients: int, seed: int) -> Design:
    """Generate i.i.d. subjects in aligned 60/20/20 split order.

    Only one raw site is held in memory at a time. The response is generated
    from the raw coordinates before fitting-set standardization. No generator
    coefficients are returned to the fitting or prediction code.
    """
    if kind not in ("ehr", "genomic"):
        raise ValueError("kind must be 'ehr' or 'genomic'")
    if n_patients < 5:
        raise ValueError("at least five subjects are required for three splits")
    rng = np.random.default_rng(seed)
    n_sites, width = (20, 50) if kind == "ehr" else (10, 25)
    n_fit, n_val = 3 * n_patients // 5, n_patients // 5
    bounds = (0, n_fit, n_fit + n_val, n_patients)
    rows = [slice(a, b) for a, b in zip(bounds, bounds[1:])]
    x = [np.empty((n_sites, r.stop - r.start, width), dtype=np.float32) for r in rows]
    truth = np.zeros((n_sites, width), dtype=bool)
    eta = np.zeros(n_patients, dtype=np.float64)

    if kind == "genomic":
        # Uniform support over all 250 pathways, not 25 at every laboratory.
        truth.flat[rng.choice(truth.size, size=25, replace=False)] = True

    for m in range(n_sites):
        # A standard normal is the exact marginal of the normalized gene sum
        # in Section 4.2. Disjoint pathways have independent scores.
        z = rng.standard_normal((width, n_patients), dtype=np.float32)
        if kind == "ehr":
            t = m / 19
            rho = 0.1 + 0.5 * t
            # Stationary Gaussian AR(1) gives covariance rho**abs(j-k).
            z[1:20] *= np.sqrt(1 - rho**2)
            for j in range(1, 20):
                z[j] += rho * z[j - 1]
            z[:20] += 0.2 * (2 * t - 1)
            beta = rng.uniform(-1, 1, size=20)
            eta += np.einsum("j,ji->i", beta, z[:20], dtype=np.float64)
            perm = rng.permutation(width)
            truth[m] = perm < 20
        else:
            perm = np.arange(width)
            active = truth[m]
            beta = rng.choice([-0.2, 0.2], size=active.sum())
            eta += np.einsum("j,ji->i", beta, z[active], dtype=np.float64)

        _standardize(z, n_fit)
        for output, r in zip(x, rows):
            output[m] = z[perm, r].T

    if kind == "ehr":
        eta += rng.standard_normal(n_patients)
        prob = np.exp(-np.logaddexp(0, -eta))
        y = rng.binomial(1, prob).astype(np.float64)
        times = None
    else:
        event = rng.exponential(size=n_patients) / (0.1 * np.exp(eta))
        censor = rng.exponential(scale=1 / 0.05, size=n_patients)
        times = np.minimum(event, censor)
        y = (event <= censor).astype(np.float64)

    parts = [Split(block, y[r], None if times is None else times[r]) for block, r in zip(x, rows)]
    return Design(*parts, truth=truth)


def prediction_metric(scores: np.ndarray, y: np.ndarray, times: np.ndarray | None = None) -> float:
    """Accuracy for logits or IPCW concordance through 5 for log-hazard scores.

    The censoring survival exp(-0.05*t) is known only for evaluation. Only
    strict time comparisons count. A tied risk score earns half credit.
    """
    scores = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y)
    if scores.ndim != 1 or scores.shape != y.shape:
        raise ValueError("scores and y must be aligned vectors")
    if not scores.size or not np.isfinite(scores).all():
        return float("nan")
    if times is None:
        return float(np.mean((scores >= 0) == y))

    times = np.asarray(times, dtype=np.float64)
    if times.shape != y.shape:
        raise ValueError("times must match y")
    numerator = denominator = 0.0
    for i in np.flatnonzero((y == 1) & (times < 5)):
        later = scores[times > times[i]]
        weight = np.exp(2 * 0.05 * times[i])
        numerator += weight * (np.count_nonzero(scores[i] > later)
                               + 0.5 * np.count_nonzero(scores[i] == later))
        denominator += weight * later.size
    return float(numerator / denominator) if denominator else float("nan")


def recovery_metrics(selected: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    """Pool site-coordinate counts within a replicate before computing rates."""
    selected = np.asarray(selected, dtype=bool)
    truth = np.asarray(truth, dtype=bool)
    if truth.ndim != 2 or truth.shape != selected.shape or not truth.size:
        raise ValueError("expected matching nonempty (sites, features) masks")
    count = int(selected.sum())
    active = int(truth.sum())
    inactive = truth.size - active
    tp = int(np.count_nonzero(selected & truth))
    fp = count - tp
    tn = inactive - fp
    fn = active - tp
    return {
        "tp": float(tp), "fp": float(fp), "tn": float(tn), "fn": float(fn),
        "tpr": tp / active if active else float("nan"),
        "tnr": tn / inactive if inactive else float("nan"),
        "fdp": fp / max(1, count),
        "exact": float(fp == fn == 0),
        "selected": float(count),
        "rows_per_site": count / truth.shape[0],
    }
