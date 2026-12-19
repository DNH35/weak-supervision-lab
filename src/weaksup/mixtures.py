"""Gaussian mixtures fitted by soft EM, hard EM, and gradient ascent.

EM maximizes the lower bound ``log p(x) >= sum_j r_j log(p(x, j) / r_j)``, which is tight when
``r`` is the posterior (E-step); maximizing it over the parameters (M-step) can only increase
``log p(x)``, so soft EM is monotone and needs no learning rate.

Hard EM restricts ``r`` to one-hot vectors. The bound is then no longer tight, and each
component's variance is computed only from the points it owns, which cuts off the tails that
overlap a neighbour: variances shrink and means are pushed apart. Under heavy overlap a
component that owns slightly fewer points gets a smaller weight and variance, so it owns fewer
still, and can collapse onto a single point.

Gradient ascent on the marginal likelihood is the right tool when the M-step has no closed form,
when the mixture sits inside a neural network, or with minibatches: the gradient of the
log-marginal is the responsibility-weighted complete-data gradient, so the E-step happens inside
backprop.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _gmm_joint(x: torch.Tensor, weights: torch.Tensor, means: torch.Tensor, variances: torch.Tensor) -> torch.Tensor:
    """``log pi_j + log N(x_i | mu_j, diag var_j)``, shape ``(N, k)``."""
    diff = x[:, None, :] - means[None]
    log_density = -0.5 * (diff ** 2 / variances[None] + variances.log()[None] + math.log(2 * math.pi)).sum(-1)
    return weights.log()[None] + log_density


def gmm_log_likelihood(x: torch.Tensor, weights: torch.Tensor, means: torch.Tensor,
                       variances: torch.Tensor) -> torch.Tensor:
    """Mean log-likelihood of a diagonal-covariance Gaussian mixture.
    ``x (N, D)``, ``weights (k,)``, ``means`` and ``variances (k, D)``."""
    return torch.logsumexp(_gmm_joint(x, weights, means, variances), dim=1).mean()


def gmm_em(x: torch.Tensor, k: int, iters: int = 200, seed: int = 0, hard: bool = False,
           restarts: int = 5) -> dict:
    """Fit a ``k``-component diagonal Gaussian mixture by (soft or hard) EM with restarts.

    Each restart starts from ``k`` distinct random data points as means, the data variance in
    every component and equal weights; variances are floored at ``1e-6`` times the data variance.
    With ``hard=True`` responsibilities are replaced by the one-hot argmax (a component that gets
    no points keeps its parameters). Returns the restart with the highest final log-likelihood as
    ``dict(weights, means, variances, log_likelihoods)``, the last being the per-iteration history.
    """
    n, d = x.shape
    floor = 1e-6 * x.var(0)
    best = None
    for restart in range(restarts):
        generator = torch.Generator().manual_seed(seed + restart)
        means = x[torch.randperm(n, generator=generator)[:k]].clone()
        variances = x.var(0).expand(k, d).clone()
        weights = torch.full((k,), 1.0 / k, dtype=x.dtype)
        history = []
        for _ in range(iters):
            r = torch.softmax(_gmm_joint(x, weights, means, variances), dim=1)
            if hard:
                r = F.one_hot(r.argmax(1), k).to(x.dtype)
            counts = r.sum(0)
            alive = counts > 0
            new_means = (r.T @ x) / counts.clamp(min=1e-300)[:, None]
            new_vars = (r.T @ x ** 2) / counts.clamp(min=1e-300)[:, None] - new_means ** 2
            means = torch.where(alive[:, None], new_means, means)
            variances = torch.where(alive[:, None], torch.maximum(new_vars, floor), variances)
            weights = counts.clamp(min=1e-12) / counts.clamp(min=1e-12).sum()
            history.append(float(gmm_log_likelihood(x, weights, means, variances)))
        if best is None or history[-1] > best["log_likelihoods"][-1]:
            best = dict(weights=weights, means=means, variances=variances, log_likelihoods=history)
    return best


def gmm_fit_gradient(x: torch.Tensor, k: int, steps: int = 1500, lr: float = 0.05, seed: int = 0) -> dict:
    """The same mixture fitted by Adam on the marginal log-likelihood, parametrized by weight
    logits, means and log-variances and initialized like one :func:`gmm_em` restart.
    Returns the same dict as :func:`gmm_em` (one log-likelihood per step)."""
    n, d = x.shape
    generator = torch.Generator().manual_seed(seed)
    means = x[torch.randperm(n, generator=generator)[:k]].clone().requires_grad_()
    log_vars = x.var(0).log().expand(k, d).clone().requires_grad_()
    logits = torch.zeros(k, dtype=x.dtype, requires_grad=True)
    optimizer = torch.optim.Adam([means, log_vars, logits], lr=lr)
    history = []
    for _ in range(steps):
        log_likelihood = gmm_log_likelihood(x, torch.softmax(logits, 0), means, log_vars.exp())
        optimizer.zero_grad()
        (-log_likelihood).backward()
        optimizer.step()
        history.append(float(log_likelihood))
    with torch.no_grad():
        weights, variances = torch.softmax(logits, 0), log_vars.exp()
        history.append(float(gmm_log_likelihood(x, weights, means, variances)))
    return dict(weights=weights.detach(), means=means.detach(), variances=variances.detach(),
                log_likelihoods=history)
