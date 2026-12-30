"""Stage 2 of Trans-VFL, Sections 2.4 and 4 of the revised manuscript.

The server receives a single, aligned sample of Stage 1 embeddings. Its
scalar linear score makes each input group a single lasso coefficient.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import torch


DEFAULT_GRID = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
Loss = Callable[[np.ndarray], tuple[float, np.ndarray]]


def _readonly(a: np.ndarray) -> np.ndarray:
    """Copy onto an immutable buffer, without changing the caller's arrays."""
    return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)


@dataclass(frozen=True)
class ScreeningResult:
    """Use this same fixed server for the screened and pruned predictors."""

    weights: np.ndarray  # (sites, 8) with excluded coordinates set to zero
    bias: float
    mask: np.ndarray
    penalty: float
    sample_indices: np.ndarray
    failures: int  # failed line searches across the CV fits and final refit

    def predict(self, embeddings: np.ndarray) -> np.ndarray:
        """Return one logit or Cox risk score per subject, without refitting."""
        e = np.asarray(embeddings, dtype=np.float64)
        if e.ndim != 3 or e.shape[::2] != self.weights.shape:
            raise ValueError("embeddings must have shape (sites, subjects, 8) matching the server")
        return np.einsum("mnk,mk->n", e, self.weights) + self.bias


def _outcomes(y, times):
    y = np.asarray(y, dtype=np.float64)
    if y.ndim != 1 or not y.size or not ((y == 0) | (y == 1)).all():
        raise ValueError("y must contain a nonempty vector of binary labels or event indicators")
    if times is not None:
        times = np.asarray(times, dtype=np.float64)
        if times.shape != y.shape or not np.isfinite(times).all() or (times < 0).any():
            raise ValueError("times must be finite, nonnegative and aligned with y")
    return y, times


def _row_loss(y: np.ndarray, times: np.ndarray | None) -> Loss:
    """Prepare the objective for one partition, keeping risk sets local to it."""
    if times is None:
        sign = 1.0 - 2.0 * y

        def binary(scores):
            losses = np.logaddexp(0.0, sign * scores)
            # 1 - exp(-softplus(x)) = sigmoid(x), even for extreme logits.
            return float(losses.mean()), -sign * np.expm1(-losses) / y.size

        return binary

    n_events = y.sum()
    if not n_events:
        raise ValueError("Cox loss requires at least one observed event")
    order = np.argsort(-times, kind="stable")
    events = y[order]
    # In descending order, all subjects at a tied time share the risk set
    # ending at the last member of the tie (Breslow convention).
    _, first, counts = np.unique(-times[order], return_index=True, return_counts=True)
    left = np.repeat(first, counts)
    right = np.repeat(first + counts - 1, counts)

    def cox(scores):
        s = scores[order]
        log_risk = np.logaddexp.accumulate(s)[right]
        value = events @ (log_risk - s) / n_events
        # Each subject contributes to the denominator of every event at an
        # equal or earlier time. Sum inverse risk totals in log space.
        inverse = np.where(events == 1, -log_risk, -np.inf)
        log_total = np.logaddexp.accumulate(inverse[::-1])[::-1]
        gradient = np.empty_like(s)
        gradient[order] = (np.exp(s + log_total[left]) - events) / n_events
        return float(value), gradient

    return cox


def loss_gradient(scores, y, times=None) -> tuple[float, np.ndarray]:
    """Mean binary cross-entropy or negative Cox partial log-likelihood per event.

    The second return value is the derivative with respect to the input scores.
    For survival data, y contains event indicators and times are observed times.
    """
    y, times = _outcomes(y, times)
    scores = np.asarray(scores, dtype=np.float64)
    if scores.shape != y.shape or not np.isfinite(scores).all():
        raise ValueError("scores must be finite and aligned with y")
    return _row_loss(y, times)(scores)


def _fit(
    design: np.ndarray, loss: Loss, initial: np.ndarray, penalty: float, max_steps: int
) -> tuple[np.ndarray, int]:
    """Full-batch proximal descent. The last coefficient is the unpenalized bias."""
    theta = initial
    value, derivative = loss(design @ theta)
    objective = value + penalty * np.abs(theta[:-1]).sum()
    for _ in range(max_steps):
        gradient = design.T @ derivative
        step = 1.0
        for _ in range(31):  # unit step followed by at most 30 halvings
            candidate = theta - step * gradient
            w = candidate[:-1]
            w[:] = np.sign(w) * np.maximum(np.abs(w) - step * penalty, 0.0)
            value, new_derivative = loss(design @ candidate)
            new_objective = value + penalty * np.abs(w).sum()
            if np.isfinite(new_objective) and new_objective <= objective:
                break
            step *= 0.5
        else:
            return theta, 1

        change = np.linalg.norm(candidate - theta) / max(1.0, np.linalg.norm(theta))
        theta, objective, derivative = candidate, new_objective, new_derivative
        if change < 1e-7:
            break
    return theta, 0


def screen_embeddings(
    embeddings: np.ndarray | torch.Tensor,
    y: np.ndarray,
    weights: np.ndarray,
    bias: float,
    *,
    times: np.ndarray | None = None,
    seed: int = 0,
    grid: Sequence[float] = DEFAULT_GRID,
    max_steps: int = 100,
    tolerance: float = 1e-6,
) -> ScreeningResult:
    """Screen frozen Stage 1 embeddings of all N fitting subjects, shaped (M,N,8).

    Draw a common sample without replacement. Use the same three stratified
    folds for all penalties and restart every fit at the Stage 1 parameters.
    Only the final refit on the sample is thresholded. A site can be empty.
    For Cox screening, y contains event indicators and the sampled rows must
    include at least three events so every validation loss is defined.
    """
    e = embeddings if isinstance(embeddings, torch.Tensor) else np.asarray(embeddings)
    y, times = _outcomes(y, times)
    weights = np.asarray(weights, dtype=np.float64)
    if e.ndim != 3 or not e.shape[0] or e.shape[1:] != (y.size, 8):
        raise ValueError("expected embeddings with shape (sites, len(y), 8)")
    if weights.shape != (e.shape[0], 8) or np.ndim(bias) != 0:
        raise ValueError("expected Stage 1 weights shaped (sites, 8) and a scalar bias")
    if not np.isfinite(weights).all() or not np.isfinite(bias):
        raise ValueError("embeddings, weights and bias must be finite")
    penalties = np.asarray(grid, dtype=np.float64)
    if penalties.ndim != 1 or not penalties.size or not np.isfinite(penalties).all() or (penalties < 0).any():
        raise ValueError("grid must be a nonempty vector of finite nonnegative penalties")
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and nonnegative")
    if not isinstance(max_steps, (int, np.integer)) or max_steps < 1:
        raise ValueError("max_steps must be a positive integer")

    n = y.size
    if n < 3:
        raise ValueError("three-fold screening needs at least three fitting subjects")
    n2 = min(n, max(120, (n + 9) // 10))
    sample = np.random.default_rng(seed).choice(n, size=n2, replace=False)
    # This is the simulated upload boundary. Select the common rows on
    # the site device before transferring them to the NumPy server.
    if isinstance(e, torch.Tensor):
        rows = torch.as_tensor(sample, device=e.device)
        upload = e.detach().index_select(1, rows).cpu().numpy()
    else:
        upload = e[:, sample, :]
    if not np.isfinite(upload).all():
        raise ValueError("sampled embeddings must be finite")
    labels = y[sample]
    observed = None if times is None else times[sample]
    if observed is not None and labels.sum() < 3:
        raise ValueError("three-fold Cox screening requires at least three sampled events")

    # The sample is already randomly ordered. Deal the two strata round-robin
    # to balance both status counts and total size across validation folds.
    fold = np.empty(n2, dtype=int)
    fold[np.argsort(labels, kind="stable")] = np.arange(n2) % 3
    x = upload.transpose(1, 0, 2).reshape(n2, -1).astype(np.float64, copy=False)
    # Cox partial likelihood is invariant to a common shift. A zero bias
    # column keeps the Stage 1 intercept unchanged and avoids roundoff drift.
    design = np.column_stack((x, np.full(n2, float(times is None))))
    initial = np.append(weights.ravel(), float(bias))

    losses = np.empty((penalties.size, 3))
    failures = 0
    for k in range(3):
        train, valid = fold != k, fold == k
        x_train, x_valid = design[train], design[valid]
        train_loss = _row_loss(labels[train], None if observed is None else observed[train])
        valid_loss = _row_loss(labels[valid], None if observed is None else observed[valid])
        for j, penalty in enumerate(penalties):
            theta, failed = _fit(x_train, train_loss, initial, penalty, max_steps)
            failures += failed
            losses[j, k] = valid_loss(x_valid @ theta)[0]

    mean_loss = losses.mean(axis=1)
    best = float(penalties[mean_loss == mean_loss.min()].max())
    theta, failed = _fit(design, _row_loss(labels, observed), initial, best, max_steps)
    slopes = theta[:-1].reshape(weights.shape)
    mask = np.abs(slopes) > tolerance
    return ScreeningResult(
        weights=_readonly(np.where(mask, slopes, 0.0)),
        bias=float(theta[-1]),
        mask=_readonly(mask),
        penalty=best,
        sample_indices=_readonly(sample),
        failures=failures + failed,
    )
