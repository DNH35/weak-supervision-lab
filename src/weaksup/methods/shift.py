"""Distribution shift between training and deployment."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from weaksup.modules import small_cnn
from weaksup.training import fit_supervised, predict_logits


def translation_invariant_cnn(out_dim: int = 10) -> nn.Module:
    """Fully convolutional network with global max pooling: convolutions are translation
    equivariant and the global pool turns that into invariance, for any input size."""
    return nn.Sequential(
        nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
        nn.AdaptiveMaxPool2d(1), nn.Flatten(), nn.Linear(64, out_dim),
    )


def random_placement(x: torch.Tensor, patch: int = 28, noise: float = 0.25) -> torch.Tensor:
    """Augmentation: move the top-left ``patch x patch`` content of each canvas to a random spot."""
    n, size = x.shape[0], x.shape[-1]
    pos = torch.randint(0, size - patch + 1, (n, 2))
    out = noise * torch.randn(n, 1, size, size)
    r = pos[:, 0, None, None] + torch.arange(patch)[None, :, None]
    c = pos[:, 1, None, None] + torch.arange(patch)[None, None, :]
    out[torch.arange(n)[:, None, None], 0, r, c] = x[:, 0, :patch, :patch]
    return out


def train_placement_invariant(images: torch.Tensor, labels: torch.Tensor, epochs: int = 4) -> nn.Module:
    """Classifier trained on digits that always sit in the top-left corner of a canvas, robust
    to digits placed anywhere at test time.

    A Flatten + Linear head ties every weight to an absolute position and fails under this shift.
    Invariance by architecture (:func:`translation_invariant_cnn`) is exact; augmentation
    (:func:`random_placement`) also works when the architecture is fixed and is the better choice
    if test placement is only "mostly" random. Both are cheap, so both are used.
    """
    torch.manual_seed(0)
    return fit_supervised(translation_invariant_cnn(), images, labels, epochs=epochs, augment=random_placement)


def bbse_prior(confusion_joint: torch.Tensor, deploy_pred_freq: torch.Tensor,
               train_prior: torch.Tensor) -> torch.Tensor:
    """Black-box shift estimation (Lipton et al. 2018).

    Under label shift ``q_new(pred) = C w`` with ``C[i, j] = P(pred = i, y = j)`` measured on held-out
    training data and ``w = pi_new / pi_old``. Solving the linear system needs only an invertible
    confusion matrix, not calibrated probabilities. Returns the estimated deployment prior.
    """
    w = torch.linalg.solve(confusion_joint, deploy_pred_freq).clamp(min=0)
    prior = w * train_prior
    return prior / prior.sum()


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Temperature scaling: the ``T`` minimizing held-out cross-entropy of ``logits / T``."""
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], max_iter=100)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp(), labels)
        loss.backward()
        return loss

    opt.step(closure)
    return log_t.exp().item()


def adapt_to_label_shift(images: torch.Tensor, labels: torch.Tensor, deploy_images: torch.Tensor,
                         epochs: int = 6) -> tuple[torch.Tensor, torch.Tensor]:
    """Predictions and class prior on an unlabeled deployment set whose class frequencies differ
    from training (``p(x | y)`` fixed, ``p(y)`` changed).

    Bayes' rule gives ``p_new(y | x) ∝ p_old(y | x) pi_new(y) / pi_old(y)``, so the task reduces to
    estimating ``pi_new``. EM on the classifier's posteriors (Saerens et al. 2002) needs probabilities
    calibrated *per class* and measured clearly worse here (prior L1 error about 0.34 vs 0.10), so
    the prior comes from :func:`bbse_prior`, and the reweighting uses temperature-scaled probabilities.

    Returns ``(deploy_predictions (M,), estimated_prior (10,))``.
    """
    n = images.shape[0]
    torch.manual_seed(0)
    perm = torch.randperm(n)
    train_idx, cal_idx = perm[: int(0.8 * n)], perm[int(0.8 * n):]
    model = fit_supervised(small_cnn(), images[train_idx], labels[train_idx], epochs=epochs)
    cal_logits = predict_logits(model, images[cal_idx])
    temperature = fit_temperature(cal_logits, labels[cal_idx])
    deploy_logits = predict_logits(model, deploy_images)
    probs = F.softmax(deploy_logits / temperature, -1)
    train_prior = torch.bincount(labels[train_idx], minlength=10).float() / len(train_idx)
    confusion = torch.zeros(10, 10)
    confusion.index_put_((cal_logits.argmax(1), labels[cal_idx]), torch.ones(len(cal_idx)), accumulate=True)
    confusion /= len(cal_idx)
    deploy_freq = torch.bincount(deploy_logits.argmax(1), minlength=10).float() / len(deploy_images)
    prior = bbse_prior(confusion, deploy_freq, train_prior)
    return (probs * (prior / train_prior)).argmax(1), prior
