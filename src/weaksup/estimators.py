"""Gradient estimators for discrete latent variables, for when exact marginalization is too
expensive (large ``K``) or the downstream reward is not differentiable."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F


def gumbel_softmax(logits: torch.Tensor, tau: float, hard: bool = False,
                   generator: torch.Generator | None = None) -> torch.Tensor:
    """Differentiable sample from ``Categorical(softmax(logits))`` (Jang et al. 2017).

    Adds Gumbel noise, divides by the temperature ``tau`` and applies a softmax: small ``tau``
    gives near one-hot samples with high-variance gradients, large ``tau`` smooth samples with
    biased gradients. With ``hard=True`` the forward value is the exact one-hot argmax and the
    gradient is the soft sample's (straight-through, which is biased).
    """
    u = torch.rand(logits.shape, generator=generator, dtype=logits.dtype, device=logits.device)
    tiny = torch.finfo(logits.dtype).tiny
    gumbel = -torch.log((-torch.log(u.clamp(min=tiny))).clamp(min=tiny))
    soft = F.softmax((logits + gumbel) / tau, dim=-1)
    if not hard:
        return soft
    one_hot = torch.zeros_like(soft).scatter_(-1, soft.argmax(-1, keepdim=True), 1.0)
    return one_hot - soft.detach() + soft


def reinforce_loss(logits: torch.Tensor, reward_fn: Callable[[torch.Tensor], torch.Tensor], n_samples: int,
                   generator: torch.Generator | None = None) -> torch.Tensor:
    """Score-function (REINFORCE) surrogate with a leave-one-out baseline.

    Draws ``n_samples >= 2`` actions per row of ``logits (B, K)``; ``reward_fn`` maps actions
    ``(S, B)`` to rewards ``(S, B)``. The gradient of the returned scalar is an unbiased estimate of
    ``-grad mean_b E[reward]``. Each sample's baseline is the mean reward of the *other* samples in
    its row, which is independent of that sample, so it keeps the estimator unbiased while making
    it exactly invariant to adding a constant to every reward.
    """
    probs = F.softmax(logits, dim=-1).detach()
    actions = torch.multinomial(probs, n_samples, replacement=True, generator=generator)  # (B, S)
    with torch.no_grad():
        reward = reward_fn(actions.T).to(logits.dtype)  # (S, B)
        baseline = (reward.sum(0, keepdim=True) - reward) / (n_samples - 1)
    log_p = F.log_softmax(logits, dim=-1).gather(1, actions).T  # (S, B)
    return -((reward - baseline) * log_p).mean()
