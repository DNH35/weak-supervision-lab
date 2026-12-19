"""Seeded simulators for the benchmark tasks.

Every generator returns a dict. Keys starting with ``truth_`` hold the simulator's ground truth
and are used only by the evaluator; :func:`observed` strips them, and methods receive only the
observed keys.

Image tasks take ``source="synthetic"`` (seven-segment digits, offline, the default) or
``source="mnist"`` (real handwriting, downloaded on demand). With MNIST, training data comes from
the TRAIN split and evaluation data from the TEST split. ``noise=None`` means the task's default
noise for that source (real digits need less added noise to be equally hard).
"""

from __future__ import annotations

import math

import numpy as np
import torch

from weaksup.data.digits import render_digits

SOURCES = ("synthetic", "mnist")


def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _render(labels, g, source="synthetic", noise=None, defaults=(0.25, 0.0), split="train",
            return_shifts=False):
    """Images for ``labels`` from either source; ``defaults = (synthetic noise, mnist noise)``."""
    if source not in SOURCES:
        raise ValueError(f"source must be one of {SOURCES}")
    if noise is None:
        noise = defaults[SOURCES.index(source)]
    if source == "mnist":
        from weaksup.data.mnist import mnist_digits

        return mnist_digits(labels, g, noise, return_shifts=return_shifts, split=split)
    return render_digits(labels, g, noise, return_shifts=return_shifts)


def observed(data: dict) -> dict:
    """The keys a method may see: everything except ``truth_*``."""
    return {k: v for k, v in data.items() if not k.startswith("truth_")}


def labeled_test_digits(n: int = 2000, seed: int = 999, noise: float | None = None, source: str = "synthetic"):
    """Fresh, class-balanced digits with labels for evaluation (MNIST: from the test split)."""
    g = _gen(seed)
    y = torch.randint(0, 10, (n,), generator=g)
    return _render(y, g, source, noise, split="test"), y


# ---------------------------------------------------------------- latent labels
def increasing_sequences(n: int = 4000, length: int = 3, seed: int = 0, source: str = "synthetic"):
    """Rows of ``length`` images of distinct digits sorted increasingly. No labels are given."""
    g = _gen(seed)
    digits = torch.rand(n, 10, generator=g).argsort(-1)[:, :length].sort(-1).values
    return {"images": _render(digits, g, source), "truth_digits": digits}


def max_of_triples(n: int = 5000, seed: int = 0, source: str = "synthetic"):
    """Rows of 3 images of distinct digits in random order; only the largest digit is given."""
    g = _gen(seed)
    digits = torch.rand(n, 10, generator=g).argsort(-1)[:, :3]
    return {"images": _render(digits, g, source), "max_digit": digits.max(1).values, "truth_digits": digits}


def same_different_pairs(n: int = 8000, seed: int = 0, source: str = "synthetic"):
    """Random pairs of digits (about 10% the same digit) with a same/different flag, plus one
    labeled anchor image per digit."""
    g = _gen(seed)
    a = torch.randint(0, 10, (n,), generator=g)
    b = torch.randint(0, 10, (n,), generator=g)
    anchors_y = torch.arange(10)
    return {
        "images_a": _render(a, g, source), "images_b": _render(b, g, source),
        "same": (a == b).float(),
        "anchor_images": _render(anchors_y, g, source), "anchor_labels": anchors_y,
        "truth_a": a, "truth_b": b,
    }


def bag_totals(n_bags: int = 2500, bag_size: int = 4, seed: int = 0, source: str = "synthetic"):
    """Bags of ``bag_size`` digit images; only each bag's total (sum of digits) is given."""
    g = _gen(seed)
    digits = torch.randint(0, 10, (n_bags, bag_size), generator=g)
    return {"images": _render(digits, g, source), "total": digits.sum(1), "truth_digits": digits}


# ---------------------------------------------------------------- noisy labels
def noisy_label_digits(n: int = 8000, seed: int = 0, source: str = "synthetic"):
    """Labels pass through an unknown class-dependent noise channel ``T``. Two classes are
    mislabeled more often than not: 7 is usually labeled 1, and 5 is usually labeled 6."""
    g = _gen(seed)
    transition = torch.full((10, 10), 0.25 / 9)
    transition.fill_diagonal_(0.75)
    transition[7] = 0.1 / 8
    transition[7, 1], transition[7, 7] = 0.6, 0.3
    transition[5] = 0.1 / 8
    transition[5, 6], transition[5, 5] = 0.55, 0.35
    y = torch.randint(0, 10, (n,), generator=g)
    noisy = torch.multinomial(transition[y], 1, generator=g).squeeze(1)
    return {"images": _render(y, g, source), "noisy_labels": noisy, "truth_labels": y,
            "truth_transition": transition}


# ---------------------------------------------------------------- representation learning
def representation_tasks(n_unlabeled: int = 5000, per_class: int = 5, seed: int = 0, noise: float | None = None,
                         source: str = "synthetic", split: str = "train"):
    """Noisy digits, each shifted by -2..2 pixels in each direction. A large unlabeled pool plus a
    small labeled set (``per_class`` per digit) with two labels: the digit and the vertical
    position (row shift + 2, so 0..4)."""
    g = _gen(seed)
    y_unl = torch.randint(0, 10, (n_unlabeled,), generator=g)
    x_unl, s_unl = _render(y_unl, g, source, noise, (0.6, 0.3), split, return_shifts=True)
    y_lab = torch.arange(10).repeat(per_class)
    x_lab, s_lab = _render(y_lab, g, source, noise, (0.6, 0.3), split, return_shifts=True)
    return {
        "unlabeled_images": x_unl, "labeled_images": x_lab,
        "digit_labels": y_lab, "position_labels": s_lab[:, 0] + 2,
        "truth_unlabeled_digits": y_unl, "truth_unlabeled_positions": s_unl[:, 0] + 2,
    }


# ---------------------------------------------------------------- distribution shift
CANVAS = 48


def place_on_canvas(digits_28: torch.Tensor, rows: torch.Tensor, cols: torch.Tensor) -> torch.Tensor:
    """Paste ``(n, 1, 28, 28)`` digits onto ``48 x 48`` canvases at the given top-left corners."""
    n = digits_28.shape[0]
    canvas = torch.zeros(n, 1, CANVAS, CANVAS)
    r = rows[:, None, None] + torch.arange(28)[None, :, None]
    c = cols[:, None, None] + torch.arange(28)[None, None, :]
    canvas[torch.arange(n)[:, None, None], 0, r, c] = digits_28[:, 0]
    return canvas


def placement_shift(n_train: int = 4000, n_test: int = 2000, seed: int = 0, source: str = "synthetic"):
    """48x48 canvases. In training every digit sits in the top-left corner; at test time digits
    appear anywhere. The test set is returned under ``truth_`` keys."""
    g = _gen(seed)
    y_tr = torch.randint(0, 10, (n_train,), generator=g)
    y_te = torch.randint(0, 10, (n_test,), generator=g)
    zeros = torch.zeros(n_train, dtype=torch.long)
    x_tr = place_on_canvas(_render(y_tr, g, source), zeros, zeros)
    pos = torch.randint(0, CANVAS - 28 + 1, (n_test, 2), generator=g)
    x_te = place_on_canvas(_render(y_te, g, source, split="test"), pos[:, 0], pos[:, 1])
    x_tr = x_tr + 0.25 * torch.randn(x_tr.shape, generator=g) * (x_tr == 0)
    x_te = x_te + 0.25 * torch.randn(x_te.shape, generator=g) * (x_te == 0)
    return {"images": x_tr, "labels": y_tr, "truth_test_images": x_te, "truth_test_labels": y_te}


LABEL_SHIFT_NOISE = (1.1, 0.9)  # (synthetic, mnist): heavy noise, so the prior matters
SHIFT_PRIOR = torch.tensor([0.02, 0.02, 0.02, 0.15, 0.02, 0.35, 0.02, 0.02, 0.35, 0.03])


def label_shift(n_train: int = 6000, n_deploy: int = 4000, seed: int = 0, noise: float | None = None,
                source: str = "synthetic"):
    """Very noisy digits. Training labels are uniform; the unlabeled deployment set has
    different, unknown class frequencies (:data:`SHIFT_PRIOR`)."""
    g = _gen(seed)
    y_tr = torch.randint(0, 10, (n_train,), generator=g)
    y_dep = torch.multinomial(SHIFT_PRIOR, n_deploy, replacement=True, generator=g)
    return {
        "images": _render(y_tr, g, source, noise, LABEL_SHIFT_NOISE), "labels": y_tr,
        "deploy_images": _render(y_dep, g, source, noise, LABEL_SHIFT_NOISE, split="test"),
        "truth_deploy_labels": y_dep,
    }


# ---------------------------------------------------------------- censoring
FILL_SHAPE = 1.5


def _fill_scale(x: torch.Tensor) -> torch.Tensor:
    # Weibull scale in seconds; depends non-linearly on the features.
    return torch.exp(0.5 + 0.8 * x[:, 0] - 0.5 * x[:, 1] ** 2 + 0.6 * torch.sin(2 * x[:, 2]))


def true_median_fill_time(x: torch.Tensor) -> torch.Tensor:
    """The simulator's true conditional median fill time."""
    return _fill_scale(x) * math.log(2) ** (1 / FILL_SHAPE)


def censored_fills(n: int = 6000, seed: int = 0):
    """Limit orders with 5 features (two are pure noise). Each order rests until it fills or
    until it is cancelled; for cancelled orders (about 28%) the fill time is never seen. Fill
    times are Weibull with a feature-dependent scale."""
    g = _gen(seed)
    x = torch.randn(n, 5, generator=g)
    u = torch.rand(n, generator=g)
    fill = _fill_scale(x) * (-torch.log(u)) ** (1 / FILL_SHAPE)
    cancel = torch.empty(n).uniform_(0.2, 4.0, generator=g)
    return {"features": x, "time": torch.minimum(fill, cancel), "filled": fill <= cancel,
            "truth_fill_time": fill}


# ---------------------------------------------------------------- preferences
def preference_utility(x: torch.Tensor) -> torch.Tensor:
    """The simulator's utility of items with features ``x (n, 6)``; feature 5 is pure noise."""
    return 1.5 * torch.sin(2 * x[:, 0]) + x[:, 1] * x[:, 2] + 0.8 * x[:, 3] - 0.5 * x[:, 4] ** 2


def pairwise_preferences(n_items: int = 3000, n_pairs: int = 15000, seed: int = 0):
    """Items with 6 features; comparison ``(i, j)`` is won by ``i`` with probability
    ``sigmoid(u_i - u_j)``. Pairs come from matchmaking: items mostly meet opponents of similar
    (noisily estimated) strength, as in a rating system."""
    g = _gen(seed)
    x = torch.randn(n_items, 6, generator=g)
    u = preference_utility(x)
    order = (u + 0.7 * torch.randn(n_items, generator=g)).argsort()
    rank = order.argsort()
    i = torch.randint(0, n_items, (n_pairs,), generator=g)
    j = order[(rank[i] + torch.randint(-60, 61, (n_pairs,), generator=g)).clamp(0, n_items - 1)]
    keep = i != j
    pairs = torch.stack([i[keep], j[keep]], dim=1)
    first_wins = torch.rand(len(pairs), generator=g) < torch.sigmoid(u[pairs[:, 0]] - u[pairs[:, 1]])
    return {"features": x, "pairs": pairs, "first_wins": first_wins, "truth_utility": u}


# ---------------------------------------------------------------- rare events
RARE_MISS_COST = 20.0  # missing a positive costs 20; a false alarm costs 1


def rare_class(n: int = 20000, prevalence: float = 0.02, target_digit: int = 8, noise: float | None = None,
               seed: int = 0, source: str = "synthetic", split: str = "train"):
    """Noisy digits; the positive class (one digit) is about 2% of the data, in training and in
    deployment."""
    g = _gen(seed)
    positive = torch.rand(n, generator=g) < prevalence
    others = torch.tensor([d for d in range(10) if d != target_digit])
    digits = torch.where(positive, torch.tensor(target_digit), others[torch.randint(0, 9, (n,), generator=g)])
    return {"images": _render(digits, g, source, noise, (0.6, 0.3), split=split), "is_positive": positive}


# ---------------------------------------------------------------- model comparison
def model_comparison_runs(n_examples: int = 2000, n_seeds: int = 5, true_gain: float = 0.0,
                          seed_sd: float = 0.02, heterogeneity: float = 0.4, seed: int = 0):
    """Per-example test losses ``(S, N)`` of a model A and a model B, each trained with ``S``
    seeds and evaluated on the same ``N`` examples.

    ``loss = difficulty (shared) + per-run offset (sd seed_sd) + noise``; B's gain varies across
    examples (``heterogeneity``) around ``true_gain``.
    """
    g = _gen(seed)
    difficulty = torch.empty(n_examples).exponential_(1.0, generator=g) * 0.5
    gain = true_gain + heterogeneity * (difficulty - 0.5)
    run_a = seed_sd * torch.randn(n_seeds, 1, generator=g)
    run_b = seed_sd * torch.randn(n_seeds, 1, generator=g)
    loss_a = difficulty + run_a + 0.3 * torch.randn(n_seeds, n_examples, generator=g)
    loss_b = difficulty - gain + run_b + 0.3 * torch.randn(n_seeds, n_examples, generator=g)
    return {"loss_a": loss_a.double(), "loss_b": loss_b.double(), "truth_gain": true_gain}


# ---------------------------------------------------------------- production pipeline
def digit_images_uint8(n: int, seed: int, source: str = "synthetic", split: str = "train"):
    """Digits stored as a production system would: ``uint8`` numpy ``(n, 28, 28)`` and labels ``(n,)``."""
    g = _gen(seed)
    y = torch.randint(0, 10, (n,), generator=g)
    if source == "mnist":
        x = _render(y, g, source, 0.0, split=split)[:, 0]
        return (x * 255).round().clamp(0, 255).to(torch.uint8).numpy(), y.numpy()
    x = render_digits(y, g, 0.5)[:, 0]
    return ((x + 0.5) * 170).clamp(0, 255).to(torch.uint8).numpy(), y.numpy()


def pipeline_data(seed: int = 0, source: str = "synthetic") -> dict[str, np.ndarray]:
    """A uint8 train/validation split for :func:`weaksup.pipeline.train_digit_classifier`."""
    train_images, train_labels = digit_images_uint8(6000, seed, source)
    val_images, val_labels = digit_images_uint8(2000, seed + 100, source)
    return {"train_images": train_images, "train_labels": train_labels,
            "val_images": val_images, "val_labels": val_labels}
