"""Right-censored regression: predicting fill times of limit orders that are often cancelled."""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
import torch.nn as nn


def weibull_censored_nll(log_scale: torch.Tensor, log_shape: torch.Tensor, time: torch.Tensor,
                         observed: torch.Tensor) -> torch.Tensor:
    """Mean survival NLL of a Weibull model: observed events contribute the log-density
    ``log f(t)``, censored ones the log-survival ``log S(t) = -(t / scale)^k``."""
    k = log_shape.exp()
    log_t = time.log()
    log_survival = -(k * (log_t - log_scale)).exp()
    log_density = log_shape + (k - 1) * log_t - k * log_scale + log_survival
    return -torch.where(observed, log_density, log_survival).mean()


def fit_censored_weibull(features: torch.Tensor, time: torch.Tensor, filled: torch.Tensor,
                         steps: int = 3000, seed: int = 0) -> Callable[[torch.Tensor], torch.Tensor]:
    """Conditional median fill time from orders that either filled at ``time`` or were cancelled
    at ``time`` (their fill time is then only known to be later).

    Dropping cancelled orders biases estimates short, because slow fills are the ones most often
    cancelled first; treating the cancel time as the fill time is also biased short. The censored
    likelihood (:func:`weibull_censored_nll`) uses both kinds correctly. Model: an MLP for the
    log-scale and one learned shape parameter (the exponential model is shape = 1).

    *Failure mode*: a large network can push the training NLL *below* what the true model achieves,
    which can only be memorization. 20% of the orders are held out and the parameters with the best
    held-out NLL are kept.

    Returns a function mapping features ``(M, 5)`` to median fill times ``(M,)``.
    """
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(features.shape[1], 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1))
    log_shape = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.Adam([*net.parameters(), log_shape], lr=3e-3, weight_decay=1e-4)
    perm = torch.randperm(len(time))
    train_idx, val_idx = perm[: int(0.8 * len(time))], perm[int(0.8 * len(time)):]

    def nll(idx: torch.Tensor) -> torch.Tensor:
        return weibull_censored_nll(net(features[idx]).squeeze(-1), log_shape, time[idx], filled[idx])

    best_val, best_state = float("inf"), None
    for step in range(steps):
        optimizer.zero_grad()
        nll(train_idx).backward()
        optimizer.step()
        if step % 25 == 0:
            with torch.no_grad():
                val = nll(val_idx).item()
            if val < best_val:
                best_val = val
                best_state = ({k: v.clone() for k, v in net.state_dict().items()}, log_shape.detach().clone())
    net.load_state_dict(best_state[0])
    net.eval()
    shape = best_state[1].exp().item()

    def median(x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return net(x).squeeze(-1).exp() * math.log(2) ** (1 / shape)

    return median
