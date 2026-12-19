"""Architectures that build a symmetry or constraint in, instead of learning it.

* :class:`DeepSetRegressor` and :class:`SetAttention`: permutation invariance over sets with padding.
* :class:`MonotonicMLP`: non-decreasing in every input for *any* parameter values.
* :class:`MirrorSymmetric`: exact left-right symmetry for board-game value/policy networks,
  compared with data augmentation (:func:`mirror_augment`), which is only approximate.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def small_cnn(out_dim: int = 10) -> nn.Module:
    """A two-block CNN for ``(M, 1, 28, 28)`` inputs ending in Flatten + Linear."""
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(32 * 7 * 7, 128), nn.ReLU(), nn.Linear(128, out_dim),
    )


class DeepSetRegressor(nn.Module):
    """``rho(sum_i phi(x_i))`` over the real elements of a padded set.

    ``x (B, N, D)``, ``mask (B, N)`` with True for real elements. Returns ``(B,)``, invariant to
    element order and to whatever the padded positions contain.
    """

    def __init__(self, in_dim: int, hidden: int = 32):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.rho = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.rho((self.phi(x) * mask[:, :, None]).sum(1)).squeeze(-1)


class MonotonicMLP(nn.Module):
    """One-hidden-layer network, non-decreasing in every input by construction.

    Weights pass through ``softplus`` (so they are non-negative) and the activation is monotone;
    a composition of monotone maps is monotone. ``x (B, D) -> (B,)``.
    """

    def __init__(self, in_dim: int, hidden: int = 32):
        super().__init__()
        self.w1 = nn.Parameter(torch.randn(hidden, in_dim) * 0.5 + 1.0)
        self.b1 = nn.Parameter(torch.randn(hidden) * 2)  # spread the tanh transitions
        self.w2 = nn.Parameter(torch.randn(1, hidden) * 0.1 - 2.0)  # small outputs at init
        self.b2 = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(x @ F.softplus(self.w1).T + self.b1)
        return (h @ F.softplus(self.w2).T + self.b2).squeeze(-1)


class SetAttention(nn.Module):
    """Self-attention over an unordered, padded set with no positional encoding.

    :meth:`encode` is permutation-equivariant and ignores padded elements; :meth:`forward` mean-pools
    the real elements, so it is permutation-invariant. Every layer is either per-element or attention
    with shared weights, so the stack commutes with permutations. Unlike DeepSets' sum pooling,
    attention represents pairwise set functions (e.g. the spread ``max - min``) compactly.
    """

    def __init__(self, in_dim: int, hidden: int = 32, heads: int = 4, layers: int = 2):
        super().__init__()
        self.embed = nn.Linear(in_dim, hidden)
        self.attention = nn.ModuleList(
            [nn.MultiheadAttention(hidden, heads, batch_first=True) for _ in range(layers)])
        self.feed_forward = nn.ModuleList(
            [nn.Sequential(nn.Linear(hidden, 2 * hidden), nn.ReLU(), nn.Linear(2 * hidden, hidden))
             for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(2 * layers)])
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def encode(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """``(B, N, in_dim) -> (B, N, hidden)``. ``key_padding_mask=True`` means "ignore this key"."""
        h = self.embed(x)
        for n, (attention, feed_forward) in enumerate(zip(self.attention, self.feed_forward, strict=True)):
            attended, _ = attention(h, h, h, key_padding_mask=~mask, need_weights=False)
            h = self.norms[2 * n](h + attended)
            h = self.norms[2 * n + 1](h + feed_forward(h))
        return h

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.encode(x, mask) * mask[:, :, None]
        pooled = h.sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        return self.head(pooled).squeeze(-1)


class MirrorSymmetric(nn.Module):
    """Makes any ``net(boards) -> (value (B,), policy_logits (B, C))`` exactly mirror-symmetric
    for column-based board games by averaging over the group {identity, mirror}: the value
    becomes invariant and the policy equivariant, for any weights, at twice the inference cost."""

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, boards: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        value, policy = self.net(boards)
        mirrored_value, mirrored_policy = self.net(boards.flip(-1))
        return 0.5 * (value + mirrored_value), 0.5 * (policy + mirrored_policy.flip(-1))


def mirror_augment(boards: torch.Tensor, values: torch.Tensor, policies: torch.Tensor):
    """Append the mirrored copy of every example: ``(boards, values, policies)`` with ``2B`` rows.
    Cheaper at inference than :class:`MirrorSymmetric`, but the learned symmetry is only approximate."""
    return (torch.cat([boards, boards.flip(-1)]), torch.cat([values, values]),
            torch.cat([policies, policies.flip(-1)]))
