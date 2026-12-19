"""Rare-event detection with asymmetric costs."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from weaksup.modules import small_cnn
from weaksup.training import augment_digits, predict_logits


class PlattScaled(nn.Module):
    """``a * net(x) + b``: a single-logit model recalibrated on held-out data."""

    def __init__(self, net: nn.Module, a: float, b: float):
        super().__init__()
        self.net, self.a, self.b = net, a, b

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.a * self.net(x).squeeze(-1) + self.b


def fit_platt(logits: torch.Tensor, targets: torch.Tensor) -> tuple[float, float]:
    """Fit ``(a, b)`` minimizing the binary cross-entropy of ``a * logits + b``."""
    ab = torch.tensor([1.0, 0.0], requires_grad=True)
    lbfgs = torch.optim.LBFGS([ab], max_iter=100)

    def closure():
        lbfgs.zero_grad()
        loss = F.binary_cross_entropy_with_logits(ab[0] * logits + ab[1], targets)
        loss.backward()
        return loss

    lbfgs.step(closure)
    a, b = ab.detach().tolist()
    return a, b


def cost_optimal_threshold(miss_cost: float, false_alarm_cost: float = 1.0) -> float:
    """Flag when ``miss_cost * p > false_alarm_cost * (1 - p)``: the Bayes-optimal threshold for
    calibrated probabilities."""
    return false_alarm_cost / (false_alarm_cost + miss_cost)


def train_rare_event_detector(images: torch.Tensor, is_positive: torch.Tensor, miss_cost: float = 20.0,
                              epochs: int = 12) -> tuple[nn.Module, float]:
    """Detector for a ~2% positive class where a miss costs ``miss_cost`` false alarms.

    Plain BCE with a 0.5 threshold is 98% accurate and flags nothing: the model is fine, the
    *decision* is wrong. The cost-optimal rule needs calibrated probabilities, so the training
    prior is kept (resampling to 50/50 or ``pos_weight`` changes what the logit means and overfits
    the repeated positives), scarcity is fought with augmentation and more epochs, and the logit is
    Platt-scaled on a held-out split. Report expected cost, recall at the threshold and log loss
    rather than accuracy.

    Returns ``(model, threshold)``: the model maps images to one calibrated logit each.
    """
    torch.manual_seed(0)
    y = is_positive.float()
    perm = torch.randperm(len(images))
    train_idx, cal_idx = perm[: int(0.8 * len(images))], perm[int(0.8 * len(images)):]
    net = small_cnn(1)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    for _ in range(epochs):
        for batch in train_idx[torch.randperm(len(train_idx))].split(128):
            x = augment_digits(images[batch], noise=0.0, max_shift=2)
            optimizer.zero_grad()
            F.binary_cross_entropy_with_logits(net(x).squeeze(-1), y[batch]).backward()
            optimizer.step()
    net.eval()
    a, b = fit_platt(predict_logits(net, images[cal_idx]).squeeze(-1), y[cal_idx])
    return PlattScaled(net, a, b).eval(), cost_optimal_threshold(miss_cost)
