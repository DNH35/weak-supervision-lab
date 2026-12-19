"""Small, deliberately plain training utilities shared by the methods."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F


def augment_digits(x: torch.Tensor, generator: torch.Generator | None = None, max_shift: int = 3,
                   noise: float = 0.3) -> torch.Tensor:
    """Random circular shift of up to ``max_shift`` pixels each way plus Gaussian noise,
    for ``(M, 1, H, W)`` images."""
    n, size = x.shape[0], x.shape[-1]
    shifts = torch.randint(-max_shift, max_shift + 1, (n, 2), generator=generator)
    grid = torch.arange(size)
    row = (grid[None, :] - shifts[:, 0, None]) % size
    col = (grid[None, :] - shifts[:, 1, None]) % size
    out = x[:, 0][torch.arange(n)[:, None, None], row[:, :, None], col[:, None, :]][:, None]
    return out + noise * torch.randn(out.shape, generator=generator)


def fit_supervised(model: nn.Module, x: torch.Tensor, y: torch.Tensor, epochs: int = 5,
                   batch_size: int = 128, lr: float = 1e-3,
                   augment: Callable[[torch.Tensor], torch.Tensor] | None = None) -> nn.Module:
    """Plain cross-entropy training with Adam. ``y`` may be class indices ``(N,)`` or soft
    targets ``(N, K)``. Returns the model in eval mode."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for _ in range(epochs):
        for batch in torch.randperm(len(x)).split(batch_size):
            xb = x[batch] if augment is None else augment(x[batch])
            optimizer.zero_grad()
            F.cross_entropy(model(xb), y[batch]).backward()
            optimizer.step()
    return model.eval()


def kmeans(x: torch.Tensor, k: int, restarts: int = 5, iters: int = 50, seed: int = 0):
    """Lloyd's algorithm with k-means++ initialization. Returns ``(centroids (k, D),
    assignments (N,))`` of the restart with the lowest within-cluster sum of squares."""
    g = torch.Generator().manual_seed(seed)
    best = (None, None, float("inf"))
    for _ in range(restarts):
        centroids = x[torch.randint(len(x), (1,), generator=g)]
        for _ in range(k - 1):
            d2 = torch.cdist(x, centroids).pow(2).min(1).values
            centroids = torch.cat([centroids, x[torch.multinomial(d2 / d2.sum(), 1, generator=g)]])
        for _ in range(iters):
            assign = torch.cdist(x, centroids).argmin(1)
            onehot = F.one_hot(assign, k).to(x.dtype)
            counts = onehot.sum(0)
            centroids = torch.where(counts[:, None] > 0, onehot.T @ x / counts.clamp(min=1)[:, None], centroids)
        inertia = (x - centroids[assign]).pow(2).sum().item()
        if inertia < best[2]:
            best = (centroids, assign, inertia)
    return best[0], best[1]


@torch.no_grad()
def predict_logits(model: nn.Module, x: torch.Tensor, batch_size: int = 1024) -> torch.Tensor:
    """Batched inference in eval mode."""
    model.eval()
    return torch.cat([model(x[i:i + batch_size]) for i in range(0, len(x), batch_size)])
