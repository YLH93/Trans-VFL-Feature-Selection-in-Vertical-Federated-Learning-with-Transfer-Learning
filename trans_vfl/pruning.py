"""Local reconstruction (Eq. 7) and validation. Only W can change in Stage 3."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch

from .pretrain import embed
from .screening import DEFAULT_GRID

COX_CUTOFF = 1.65


@dataclass(frozen=True)
class PruningResult:
    sites: tuple[torch.Tensor, ...]
    selected: np.ndarray
    penalties: np.ndarray
    failures: int
    relative_error: np.ndarray | None = None
    additive: PruningResult | None = None
    previous: PruningResult | None = None


def _penalty(w):
    return torch.linalg.vector_norm(w, dim=2).sum(dim=1)


def _prox(w, threshold):
    norms = torch.linalg.vector_norm(w, dim=2, keepdim=True)
    return w * (1 - threshold / norms.clamp_min(torch.finfo(w.dtype).tiny)).clamp_min_(0)


def _loss(residual):
    # Sum over components, average over observations only.
    return residual.square().sum(dim=(1, 2), dtype=torch.float64) / (2 * residual.shape[1])


def _forward(x, w, fixed, target, mask):
    b, a1, b1, a2, b2 = fixed
    h = torch.baddbmm(b, x, w).relu_()
    u = torch.baddbmm(b1, h, a1).relu_()
    residual = torch.baddbmm(b2, u, a2).sub_(target).mul_(mask)
    return _loss(residual), (h, u, residual)


def _gradient(x, fixed, cache):
    _, a1, _, a2, _ = fixed
    h, u, residual = cache
    du = torch.bmm(residual, a2.transpose(1, 2)).masked_fill_(u <= 0, 0)
    dh = torch.bmm(du, a1.transpose(1, 2)).masked_fill_(h <= 0, 0)
    return torch.bmm(x.transpose(1, 2), dh).div_(x.shape[1])


def _fit(x, sites, target, mask, penalty, max_steps):
    """Independent site-wise full-batch steps with monotone backtracking.

    Stack sites only for parallel computation. Each site has its own step size,
    objective, acceptance decision and stopping time. The first gradient is
    exactly zero since reconstruction starts at the teacher.
    """
    start, *fixed = sites
    w = start
    grad = torch.zeros_like(w)
    objective = penalty * _penalty(w).double()
    active = mask.any(dim=(1, 2))
    failures = 0
    for iteration in range(max_steps):
        step = active.to(w.dtype).view(-1, 1, 1)
        for halving in range(31):
            trial = _prox(w - step * grad, step * penalty)
            loss, cache = _forward(x, trial, fixed, target, mask)
            value = loss + penalty * _penalty(trial).double()
            reject = active & (~torch.isfinite(value) | (value > objective))
            if not reject.any().item():
                break
            if halving == 30:
                failures += int(reject.sum())
                active = active & ~reject
                trial = torch.where(reject[:, None, None], w, trial)
                value = torch.where(reject, objective, value)
            else:
                step[reject] *= 0.5

        change = torch.linalg.vector_norm(trial - w, dim=(1, 2))
        scale = torch.linalg.vector_norm(w, dim=(1, 2)).clamp_min_(1)
        active = active & (change >= 1e-7 * scale)
        w, objective = trial, value
        if iteration == max_steps - 1 or not active.any().item():
            break
        grad = _gradient(x, fixed, cache)
        del cache
    return w, failures


RANKING_ROWS = 1024


def default_budget(survival: bool) -> float:
    """Development settings for binary EHR and right-censored pathways."""
    return 0.30 if survival else 0.05


def _rank_rows(x, sites, keep, row_activity):
    """Rank by fitting-set ablation RMS times local Stage 1 gradient activity."""
    w, *fixed = sites
    activity = torch.as_tensor(row_activity, device=x.device)
    if activity.shape != w.shape[:2] or not torch.isfinite(activity).all() or (activity < 0).any():
        raise ValueError("row_activity must be finite and nonnegative with shape (sites, features)")
    sample = x[:, :RANKING_ROWS]
    target = embed(sample, sites)
    scores = []
    for j in range(w.shape[1]):
        removed = w.clone()
        removed[:, j] = 0
        residual = (embed(sample, (removed, *fixed)) - target) * keep
        scores.append((2 * _loss(residual)).sqrt() * activity[:, j])
    importance = torch.stack(scores, dim=1)
    # Stable sorting breaks exact ties by input position, never by support truth.
    return importance.argsort(dim=1, descending=True, stable=True).argsort(dim=1)


@dataclass(frozen=True)
class PruningPath:
    """Local fits and validation statistics shared across error budgets."""

    fixed: tuple[torch.Tensor, ...]
    weights: torch.Tensor        # (sites, penalties, rows, units), already thresholded
    rank: torch.Tensor           # zero-based feature ranks per site
    grid: torch.Tensor           # descending, so ties favor larger penalties
    losses: torch.Tensor         # (sites, penalties, prefixes)
    counts: torch.Tensor
    variation: torch.Tensor
    teacher: torch.Tensor
    additive: PruningResult

    @torch.no_grad()
    def select_cox(self, validation, mask, cox_activity, cutoff=COX_CUTOFF) -> PruningResult:
        """Mask weak Cox associations, then minimize screened validation SSE.

        The reference is the original teacher, including weak inputs. Unlike
        select(), the old relative-error budget does not admit rows back in.
        """
        if not np.isfinite(cutoff) or cutoff < 0:
            raise ValueError("cutoff must be finite and nonnegative")
        if cox_activity is None:
            raise ValueError("cox_activity is required")
        activity = torch.as_tensor(cox_activity, device=self.weights.device)
        if (activity.shape != self.teacher.shape[:2] or not torch.isfinite(activity).all()
                or (activity < 0).any()):
            raise ValueError("cox_activity must be finite and nonnegative with shape (sites, features)")
        keep = torch.tensor(mask, device=self.weights.device, dtype=torch.bool)[:, None, :]
        if keep.shape != (len(activity), 1, self.fixed[-1].shape[2]):
            raise ValueError("one mask entry per site and embedding coordinate is required")
        empty = ~keep.any(dim=(1, 2))
        eligible = (activity >= cutoff) & ~empty[:, None]
        candidates = self.weights * eligible[:, None, :, None]
        teacher = embed(validation, (self.teacher, *self.fixed))
        losses = torch.stack([
            _loss((embed(validation, (w, *self.fixed)) - teacher) * keep)
            for w in candidates.unbind(dim=1)
        ], dim=1)
        if not torch.isfinite(losses).all():
            raise FloatingPointError("non-finite Cox validation loss")
        counts = (candidates != 0).any(dim=3).sum(dim=2)
        best = losses.amin(dim=1, keepdim=True)
        # The grid is descending. argmin breaks remaining ties by larger lambda.
        index = counts.masked_fill(losses != best, activity.shape[1] + 1).argmin(dim=1)
        w = candidates[torch.arange(len(activity), device=index.device), index]
        # A constant teacher has zero variation. Positive loss gives +inf.
        relative = torch.where(best[:, 0] == 0, 0., best[:, 0] / self.variation)
        return PruningResult(
            (w, *self.fixed), (w != 0).any(dim=2).cpu().numpy(),
            self.grid[index].masked_fill(empty, 0).cpu().numpy(),
            self.additive.failures, relative.cpu().numpy(), self.additive,
        )

    def select(self, error_budget: float) -> PruningResult:
        """Minimize count, then validation loss, then prefer larger lambda."""
        if not np.isfinite(error_budget) or not 0 <= error_budget <= 1:
            raise ValueError("error_budget must be in [0, 1]")
        m, _, prefixes = self.losses.shape
        losses = self.losses.reshape(m, -1)
        counts = self.counts.reshape(m, -1)
        allowed = losses <= error_budget * self.variation[:, None]
        best_count = counts.masked_fill(~allowed, prefixes).amin(dim=1)
        eligible = allowed & (counts == best_count[:, None])
        winner = losses.masked_fill(~eligible, torch.inf).argmin(dim=1)
        which_fit = winner // prefixes
        which_prefix = winner % prefixes
        rows = torch.arange(m, device=winner.device)
        w = self.weights[rows, which_fit]
        w = w * (self.rank < which_prefix[:, None])[:, :, None]
        # No qualifying sparse candidate (or a dense tie) uses the unmodified
        # Stage 1 teacher, which has zero reconstruction error. Empty screens
        # already have a zero teacher matrix and must contribute no rows.
        teacher_count = (self.teacher != 0).any(dim=2).sum(dim=1)
        fallback = best_count >= teacher_count
        w = torch.where(fallback[:, None, None], self.teacher, w)
        penalties = self.grid[which_fit].masked_fill(fallback, 0)
        error = losses[rows, winner].masked_fill(fallback, 0)
        # A constant teacher admits exact reconstructions only, including itself.
        relative = torch.where(self.variation > 0, error / self.variation, 0.)
        return PruningResult(
            (w, *self.fixed), (w != 0).any(dim=2).cpu().numpy(),
            penalties.cpu().numpy(), self.additive.failures, relative.cpu().numpy(), self.additive,
        )


@torch.no_grad()
def fit_pruning_path(x, validation, sites, mask, row_activity, *, grid=DEFAULT_GRID,
                     max_steps=100, tolerance=1e-6, sparsity_weight=0.01):
    """Fit Eq. (7) once per penalty and evaluate all nested row masks.

    Only local features, local Stage 1 state and the binary screen are used.
    Every score uses the same held-out rows. Passing row_activity=None
    computes just the original additive rule for backwards comparisons.
    """
    if max_steps < 1 or not np.isfinite([tolerance, sparsity_weight]).all() or min(tolerance, sparsity_weight) < 0:
        raise ValueError("invalid step budget, row tolerance or sparsity weight")
    penalties = sorted(set(grid), reverse=True)
    if not penalties or not all(np.isfinite(p) and p > 0 for p in penalties):
        raise ValueError("local penalties must be positive and finite")
    w, *fixed = sites
    keep = torch.tensor(mask, device=x.device, dtype=torch.bool)[:, None, :]
    if keep.shape != (x.shape[0], 1, sites[-1].shape[2]):
        raise ValueError("one mask entry per site and embedding coordinate is required")
    if x.shape[1] == 0 or validation.shape[1] == 0:
        raise ValueError("fitting and validation rows are required")
    empty = ~keep.any(dim=(1, 2))
    teacher = embed(x, sites)
    reference = embed(validation, sites)
    variation = _loss((reference - teacher.mean(dim=1, keepdim=True)) * keep)
    gamma = sparsity_weight * _loss(reference * keep)
    rank = None if row_activity is None else _rank_rows(x, sites, keep, row_activity)
    failures = 0
    fits, losses, counts = [], [], []
    all_empty = bool(empty.all())
    for penalty in penalties:
        if all_empty:
            candidate = torch.zeros_like(w)
        else:
            candidate, failed = _fit(x, sites, teacher, keep, penalty, max_steps)
            failures += failed
        retained = (torch.linalg.vector_norm(candidate, dim=2) > tolerance) & ~empty[:, None]
        candidate = candidate * retained[:, :, None]
        fits.append(candidate)
        if rank is None:
            # Evaluate only the unmasked candidate when replaying the old rule.
            support = retained[:, None, :]
        else:
            widths = torch.arange(w.shape[1] + 1, device=x.device)
            support = (rank[:, None, :] < widths[None, :, None]) & retained[:, None, :]
        counts.append(support.sum(dim=2))
        trial_losses = []
        for subset in support.unbind(dim=1):
            trial = candidate * subset[:, :, None]
            residual = (embed(validation, (trial, *fixed)) - reference) * keep
            trial_losses.append(_loss(residual))
        losses.append(torch.stack(trial_losses, dim=1))

    fits = torch.stack(fits, dim=1)
    losses = torch.stack(losses, dim=1)
    counts = torch.stack(counts, dim=1)
    if not torch.isfinite(losses).all() or not torch.isfinite(variation).all():
        raise FloatingPointError("non-finite Stage 3 validation statistics")
    grid_tensor = torch.tensor(penalties, dtype=torch.float64, device=x.device)
    # Reproduce the v1 validation rule on the *same* fits before extra masking.
    score = losses[:, :, -1] + gamma[:, None] * (counts[:, :, -1].double() / w.shape[1])
    index = score.argmin(dim=1)
    additive_w = fits[torch.arange(len(w), device=x.device), index]
    additive = PruningResult(
        (additive_w, *fixed), (additive_w != 0).any(dim=2).cpu().numpy(),
        grid_tensor[index].masked_fill(empty, 0).cpu().numpy(), failures,
    )
    if rank is None:
        return additive
    return PruningPath(tuple(fixed), fits, rank, grid_tensor, losses, counts, variation,
                       w.masked_fill(empty[:, None, None], 0), additive)


def prune_sites(x, validation, sites, mask, *, row_activity=None, error_budget=0.05,
                grid=DEFAULT_GRID, max_steps=100, tolerance=1e-6, sparsity_weight=0.01,
                rule="constrained", cox_activity=None, cox_cutoff=COX_CUTOFF):
    """Select local rows and retain matched earlier fits for comparison.

    For rule="cox", error_budget applies only to the v0.3 reference.
    """
    if rule not in ("additive", "constrained", "cox"):
        raise ValueError("unknown Stage 3 rule")
    if rule != "additive" and row_activity is None:
        raise ValueError("the budget rule requires Stage1Fit.row_activity")
    path = fit_pruning_path(
        x, validation, sites, mask, row_activity if rule != "additive" else None,
        grid=grid, max_steps=max_steps, tolerance=tolerance, sparsity_weight=sparsity_weight,
    )
    if rule == "additive":
        return path
    previous = path.select(error_budget)
    if rule == "cox":
        result = path.select_cox(validation, mask, cox_activity, cox_cutoff)
        return replace(result, previous=previous)
    return previous
