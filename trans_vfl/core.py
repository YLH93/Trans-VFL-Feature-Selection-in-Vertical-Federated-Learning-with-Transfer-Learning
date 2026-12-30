"""The three-stage estimator and prediction rules in Sections 2.4 and 3.5."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch

from .pretrain import Stage1Fit, embed, pretrain
from .pruning import COX_CUTOFF, PruningResult, default_budget, prune_sites
from .screening import ScreeningResult, screen_embeddings


@dataclass(frozen=True)
class TransVFLFit:
    """Shared training fit with one immutable Stage 2 server and mask."""

    dense: Stage1Fit
    screen: ScreeningResult
    pruned: PruningResult
    cumulative_seconds: tuple[float, float, float]

    def predict(self, x: torch.Tensor) -> np.ndarray:
        """Final score f3. Apply sigmoid for probabilities in the binary study."""
        return self.screen.predict(embed(x, self.pruned.sites).detach().cpu().numpy())

    def predict_three(self, x: torch.Tensor) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return f1, f2 and f3 on the same subjects without accessing outcomes."""
        original = embed(x, self.dense.sites).detach().cpu().numpy()
        f1 = np.einsum("mnk,mk->n", original, self.dense.weights, dtype=np.float64)
        return f1 + self.dense.bias, self.screen.predict(original), self.predict(x)


def fit_trans_vfl(x: torch.Tensor, y: np.ndarray, validation_x: torch.Tensor, *,
                  times: np.ndarray | None = None, stage1_seed: int = 0,
                  stage2_seed: int = 0, error_budget: float | None = None,
                  cox_cutoff: float | None = None) -> TransVFLFit:
    """Fit on standardized features of shape (sites, subjects, features).

    Provide fitting-set labels for classification or event indicators and
    observed times for Cox training. Local validation requires no labels.
    Only the selected coordinate masks pass from the server to Stage 3.
    Cox selection uses a local summary of the first training gradient.
    For Cox, error_budget controls only the paired v0.3 comparison.
    """
    if (validation_x.ndim != 3 or x.ndim != 3 or validation_x.shape[1] == 0
            or validation_x.shape[::2] != x.shape[::2]
            or validation_x.device != x.device or validation_x.dtype != x.dtype):
        raise ValueError("validation sites, features, dtype and device must match fitting data")
    if error_budget is None:
        error_budget = default_budget(times is not None)
    if not np.isfinite(error_budget) or not 0 <= error_budget <= 1:
        raise ValueError("error_budget must be in [0, 1]")
    if cox_cutoff is not None and (times is None or not np.isfinite(cox_cutoff) or cox_cutoff < 0):
        raise ValueError("cox_cutoff must be finite, nonnegative and used only with survival times")
    start = perf_counter()
    dense = pretrain(x, y, times, seed=stage1_seed)
    after_dense = perf_counter()
    screen = screen_embeddings(
        embed(x, dense.sites), y, dense.weights, dense.bias,
        times=times, seed=stage2_seed,
    )
    after_screen = perf_counter()
    pruned = prune_sites(x, validation_x, dense.sites, screen.mask,
                         row_activity=dense.row_activity, error_budget=error_budget,
                         rule="constrained" if times is None else "cox",
                         cox_activity=dense.cox_activity,
                         cox_cutoff=COX_CUTOFF if cox_cutoff is None else cox_cutoff)
    after_prune = perf_counter()
    elapsed = (after_dense - start, after_screen - start, after_prune - start)
    return TransVFLFit(dense, screen, pruned, elapsed)


# The original function name now requires Stage 1 weights and returns the
# fitted server as well as the screen. Version 0.1 lives in trans_vfl.legacy.
select_embedding_components = screen_embeddings
