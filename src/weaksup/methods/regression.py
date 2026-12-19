"""Regression with input-dependent noise."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from weaksup.losses import gaussian_nll


class MeanVarianceNet(nn.Module):
    """Shared MLP body with a mean head and a log-variance head: ``x (M, D) -> (mean, log_var)``."""

    def __init__(self, in_dim: int = 1, hidden: int = 64):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(in_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.mean = nn.Linear(hidden, 1)
        self.log_var = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.body(x)
        return self.mean(h).squeeze(-1), self.log_var(h).squeeze(-1)


def fit_heteroscedastic(x: torch.Tensor, y: torch.Tensor, steps: int = 2500, seed: int = 0) -> MeanVarianceNet:
    """Fit a calibrated mean/variance model to ``x (N, D)``, ``y (N,)``.

    Plain Gaussian NLL from the start can lock in a bad fit: early on the variance shrinks where
    the mean already fits and inflates elsewhere, which then stops the mean from learning there.
    Schedule: a short MSE warm-up for the mean, then beta-NLL (``beta = 0.5``), then plain NLL for
    the last steps so the variances are calibrated (beta reweights points; plain NLL is the proper
    score).
    """
    torch.manual_seed(seed)
    net = MeanVarianceNet(x.shape[1])
    optimizer = torch.optim.Adam(net.parameters(), lr=3e-3)
    warmup, beta_until = int(0.12 * steps), int(0.8 * steps)
    for step in range(steps):
        mean, log_var = net(x)
        if step < warmup:
            loss = F.mse_loss(mean, y)
        else:
            loss = gaussian_nll(mean, log_var, y, beta=0.5 if step < beta_until else 0.0)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return net.eval()
