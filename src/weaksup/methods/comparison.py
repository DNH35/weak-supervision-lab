"""Confidence intervals for "is model B better than model A?" across seeds and test examples."""

from __future__ import annotations

import math

import torch
from scipy import stats


def compare_models(loss_a: torch.Tensor, loss_b: torch.Tensor, level: float = 0.95) -> tuple[float, float, float]:
    """Mean loss improvement of B over A with a confidence interval that generalizes to new
    training runs *and* new test data.

    ``loss_a``, ``loss_b``: per-example losses ``(S, N)`` from ``S`` seeds each, on the same ``N``
    examples. Two independent noise sources enter the observed difference:

    1. *training randomness*: each run has its own offset, and seeds are the units, so
       ``var(run means A) / S + var(run means B) / S``;
    2. *test-set sampling*: paired by example (shared difficulty cancels), ``var(delta_i) / N``.

    A paired t-test over examples ignores (1); a t-test on seed means ignores (2); an unpaired test
    over all losses gets both wrong. With few seeds the Welch-Satterthwaite degrees of freedom are
    used instead of a normal quantile. With ``S = 1`` seed variance is unknowable, so the interval
    is infinite. Returns ``(estimate, low, high)``.
    """
    seeds, n = loss_a.shape
    estimate = (loss_a.mean() - loss_b.mean()).item()
    if seeds < 2:
        return estimate, -math.inf, math.inf
    delta = loss_a.mean(0) - loss_b.mean(0)
    v_a = loss_a.mean(1).var().item() / seeds
    v_b = loss_b.mean(1).var().item() / seeds
    v_e = delta.var().item() / n
    total = v_a + v_b + v_e
    df = total ** 2 / (v_a ** 2 / (seeds - 1) + v_b ** 2 / (seeds - 1) + v_e ** 2 / (n - 1))
    half = stats.t.ppf(0.5 + level / 2, df) * math.sqrt(total)
    return estimate, estimate - half, estimate + half
