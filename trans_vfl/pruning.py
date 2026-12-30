"""Local reconstruction (Eq. 7) and validation. Only W can change in Stage 3."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .pretrain import embed
from .screening import DEFAULT_GRID

# Section 4 uses the same additive tuning rule for both outcome types.
SPARSITY_WEIGHT = 0.01
ROW_CUTOFF = 1e-6


@dataclass(frozen=True)
class PruningResult:
    sites: tuple[torch.Tensor, ...]
    selected: np.ndarray
    penalties: np.ndarray
    failures: int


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


@torch.no_grad()
def prune_sites(x, validation, sites, mask, *, grid=DEFAULT_GRID, max_steps=100,
                tolerance=ROW_CUTOFF, sparsity_weight=SPARSITY_WEIGHT):
    """Tune one local penalty per site on held-out features without labels.

    x and validation are (sites, subjects, features). The server supplies only
    its boolean screen. No learned fusion parameters participate in this step.

    Each thresholded candidate is scored by validation reconstruction loss
    plus gamma times its retained row fraction. Gamma is 1% of the validation
    loss of predicting zero on the screened Stage 1 embeddings (Section 4).
    """
    if (max_steps < 1 or not np.isfinite([tolerance, sparsity_weight]).all()
            or min(tolerance, sparsity_weight) < 0):
        raise ValueError("invalid step budget, row tolerance or sparsity weight")
    penalties = sorted(set(grid))
    if not penalties or not all(np.isfinite(p) and p > 0 for p in penalties):
        raise ValueError("local penalties must be positive and finite")
    w, *fixed = sites
    keep = torch.tensor(mask, device=x.device, dtype=torch.bool)[:, None, :]
    if keep.shape != (x.shape[0], 1, sites[-1].shape[2]):
        raise ValueError("one mask entry per site and embedding coordinate is required")
    if x.shape[1] == 0 or validation.shape[1] == 0:
        raise ValueError("fitting and validation rows are required")
    empty = ~keep.any(dim=(1, 2))
    best = torch.zeros_like(w)
    optimum = torch.full((len(w),), torch.inf, dtype=torch.float64, device=x.device)
    chosen = torch.zeros_like(optimum)
    failures = 0
    if not empty.all().item():
        teacher = embed(x, sites)
        reference = embed(validation, sites)
        gamma = sparsity_weight * _loss(reference * keep)
        for penalty in penalties:
            candidate, failed = _fit(x, sites, teacher, keep, penalty, max_steps)
            failures += failed
            retained = (torch.linalg.vector_norm(candidate, dim=2) > tolerance) & ~empty[:, None]
            candidate = candidate * retained[:, :, None]
            residual = (embed(validation, (candidate, *fixed)) - reference) * keep
            score = _loss(residual) + gamma * retained.double().mean(dim=1)
            if not (torch.isfinite(score) | empty).all().item():
                raise FloatingPointError("non-finite Stage 3 validation loss")
            # Ascending grid and <= give the larger penalty in an exact tie.
            improved = (score <= optimum) & ~empty
            best = torch.where(improved[:, None, None], candidate, best)
            optimum = torch.where(improved, score, optimum)
            chosen = torch.where(improved, penalty, chosen)
    selected = (best != 0).any(dim=2).cpu().numpy()
    return PruningResult((best, *fixed), selected, chosen.cpu().numpy(), failures)
