"""Stage 1 training of local networks and a scalar linear fusion server.

The first axis indexes sites. Batched products keep them separate through both
ReLUs and the embedding heads. Only the final linear sum joins their outputs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

Sites = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class Stage1Fit:
    sites: Sites
    weights: np.ndarray
    bias: float
    row_activity: torch.Tensor
    cox_activity: torch.Tensor | None = None


def embed(x: torch.Tensor, sites: Sites) -> torch.Tensor:
    """Map (site, subject, feature) to (site, subject, component)."""
    w, b, a, hidden_bias, head, output_bias = sites
    selection = torch.baddbmm(b, x, w).relu()
    hidden = torch.baddbmm(hidden_bias, selection, a).relu()
    return torch.baddbmm(output_bias, hidden, head)


@torch.no_grad()
def _cox_row_activity(x: torch.Tensor, gradient: torch.Tensor) -> torch.Tensor:
    """Local row associations with the first full-risk-set embedding gradient."""
    # Accumulate in double precision so a constant float32 column centers to zero.
    z, g = x.double(), gradient.double()
    z = z - z.mean(dim=1, keepdim=True)
    g = g - g.mean(dim=1, keepdim=True)
    numerator = torch.linalg.vector_norm(torch.bmm(z.transpose(1, 2), g), dim=2)
    scale = torch.linalg.vector_norm(z, dim=1) * torch.linalg.vector_norm(g, dim=(1, 2))[:, None]
    activity = (x.shape[1] - 1) ** 0.5 * numerator / scale.masked_fill(scale == 0, 1)
    return activity.masked_fill(scale == 0, 0).to(x.dtype)


def _cox_loss(scores: torch.Tensor, events: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
    """Negative partial log likelihood per event, with Breslow handling of ties."""
    order = torch.argsort(times, descending=True)
    # For tied times, all rows with that time belong to each event's risk set.
    neg_times = -times[order]
    end = torch.searchsorted(neg_times, neg_times, right=True) - 1
    scores = scores[order].double()
    log_denominator = torch.logcumsumexp(scores, dim=0)[end]
    return ((log_denominator - scores) * events[order]).sum() / events.sum()


def pretrain(
    x: torch.Tensor,
    y: np.ndarray,
    times: np.ndarray | None = None,
    *,
    seed: int = 0,
    epochs: int = 20,
    cuda_graph: bool = True,
) -> Stage1Fit:
    """Fit on aligned training rows only. For Cox, y is the event indicator."""
    if x.ndim != 3 or min(x.shape) < 1 or x.dtype != torch.float32:
        raise ValueError("x must be a nonempty float32 tensor with shape (sites, rows, features)")
    m, n, p = x.shape
    y = np.asarray(y)
    if y.shape != (n,) or not np.isin(y, (0, 1)).all():
        raise ValueError("y must be one binary value per fitting row")
    if epochs < 1:
        raise ValueError("epochs must be positive")
    if times is not None:
        times = np.asarray(times)
        if times.shape != (n,) or not np.isfinite(times).all() or not y.any():
            raise ValueError("Cox fitting requires finite aligned times and at least one event")

    x = x.detach()
    device = x.device
    rng = torch.Generator(device=device).manual_seed(seed)
    labels = torch.as_tensor(y, dtype=x.dtype, device=device)
    event_times = None if times is None else torch.as_tensor(times, dtype=torch.float64, device=device)

    # Retain the independent Gaussian weight initialization of the NumPy model.
    def weight(inputs: int, outputs: int, sd: float = 0.12) -> torch.Tensor:
        values = torch.randn((m, inputs, outputs), device=device, dtype=x.dtype, generator=rng)
        return values.mul_(sd).requires_grad_()

    def bias(width: int) -> torch.Tensor:
        return torch.zeros((m, 1, width), device=device, dtype=x.dtype, requires_grad=True)

    sites = (weight(p, 32), bias(32), weight(32, 16), bias(16), weight(16, 8), bias(8))
    server = weight(8, 1, sd=0.05)
    intercept = torch.zeros((), device=device, dtype=x.dtype, requires_grad=times is None)
    params = [*sites, server]
    if times is None:
        params.append(intercept)  # Cox scores are invariant to a common shift.

    use_graph = cuda_graph and x.is_cuda and times is None and n >= 1024
    optimizer = torch.optim.Adam(params, lr=1e-3, capturable=use_graph, fused=x.is_cuda)

    cox_activity = None

    def record_activity(gradient: torch.Tensor) -> None:
        nonlocal cox_activity
        cox_activity = _cox_row_activity(x, gradient)

    def step(batch: torch.Tensor | None) -> None:
        optimizer.zero_grad(set_to_none=True)
        inputs = x if batch is None else x.index_select(1, batch)
        embeddings = embed(inputs, sites)
        if event_times is not None and cox_activity is None:
            # Observe the existing backward pass once, without changing its gradient.
            embeddings.register_hook(record_activity)
        scores = torch.bmm(embeddings, server).sum(dim=0).squeeze(-1)
        if event_times is None:
            loss = binary_cross_entropy_with_logits(scores + intercept, labels[batch])
        else:
            loss = _cox_loss(scores, labels, event_times)
        loss.backward()
        optimizer.step()

    if times is not None:
        for _ in range(epochs):
            step(None)  # One full risk set computation per epoch.
    elif use_graph:
        # Capture the repeated training step to avoid Python dispatch on large
        # EHR runs. Warm-up consumes exactly three real batches. Graph capture
        # records a step without executing it, so replay on that batch too.
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            graph = torch.cuda.CUDAGraph()
            static_indices = torch.empty(256, dtype=torch.long, device=device)
            warmed = 0
            for _ in range(epochs):
                order = torch.randperm(n, generator=rng, device=device)
                for batch in order.split(256):
                    if batch.numel() != 256 or warmed < 3:
                        step(batch)
                        warmed += 1
                        continue
                    static_indices.copy_(batch)
                    if warmed == 3:
                        with torch.cuda.graph(graph, stream=stream):
                            step(static_indices)
                        warmed += 1
                    graph.replay()
        torch.cuda.current_stream(device).wait_stream(stream)
    else:
        for _ in range(epochs):
            order = torch.randperm(n, generator=rng, device=device)
            for batch in order.split(256):
                step(batch)

    return Stage1Fit(
        sites=tuple(t.detach() for t in sites),
        weights=server.detach().squeeze(-1).cpu().numpy().copy(),
        bias=intercept.detach().item(),
        # Retain each site's uncorrected Adam second moments locally for pruning.
        row_activity=optimizer.state[sites[0]]["exp_avg_sq"].sum(dim=2).sqrt().detach(),
        cox_activity=cox_activity,
    )
