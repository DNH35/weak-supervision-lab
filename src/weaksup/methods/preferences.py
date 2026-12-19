"""Learning a utility function from noisy pairwise comparisons."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F


def fit_bradley_terry(features: torch.Tensor, pairs: torch.Tensor, first_wins: torch.Tensor,
                      steps: int = 1500, seed: int = 0) -> Callable[[torch.Tensor], torch.Tensor]:
    """Feature-based Bradley-Terry model: ``P(i beats j) = sigmoid(s(x_i) - s(x_j))``, fitted by
    binary cross-entropy on score differences with early stopping on held-out comparisons.

    *Identification*: only differences enter, so ``s + c`` fits equally well for any constant
    ``c``. The scale *is* identified, through the logistic link, which is why predicted win
    probabilities can be calibrated. Per-item scores are comparable only within a connected
    component of the comparison graph; a feature model shares strength across items and can rank
    items it never saw.

    *Failure mode*: with matchmaking, a strong item mostly meets strong opponents and wins about
    half its games, so regressing win rate on features measures the opponents, not the item.

    Returns a function mapping features ``(M, D)`` to scores ``(M,)``.
    """
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(features.shape[1], 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
    optimizer = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
    perm = torch.randperm(len(pairs))
    train_idx, val_idx = perm[: int(0.8 * len(pairs))], perm[int(0.8 * len(pairs)):]

    def nll(idx: torch.Tensor) -> torch.Tensor:
        s = net(features).squeeze(-1)
        return F.binary_cross_entropy_with_logits(s[pairs[idx, 0]] - s[pairs[idx, 1]], first_wins[idx].float())

    best_val, best_state = float("inf"), None
    for step in range(steps):
        optimizer.zero_grad()
        nll(train_idx).backward()
        optimizer.step()
        if step % 25 == 0:
            with torch.no_grad():
                val = nll(val_idx).item()
            if val < best_val:
                best_val, best_state = val, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    net.eval()

    def score(x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return net(x).squeeze(-1)

    return score
