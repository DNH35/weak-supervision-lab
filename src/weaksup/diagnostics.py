"""Detecting the two ways a weakly supervised classifier fails while its loss looks fine.

1. **Degenerate solutions** (label-free, so usable during training):

   * *collapse*: one class absorbs most predictions, or some classes are never predicted;
   * *hedging*: predictions stay near uniform. Many weak objectives are satisfied on average by
     soft outputs: for same/different pairs, uniform predictions give ``P(same) = 1/K``, exactly
     the base rate; for bag totals, soft predictions can match the expected total while every
     argmax is wrong.

   :func:`collapse_report` measures both on inputs whose classes are roughly balanced, and
   :func:`label_free_report` checks a model against the label statistics a constraint implies.

2. **Identifiability** (needs labels, so used for evaluation):

   * :func:`matched_accuracy` finds the best one-to-one renaming of predicted classes (Hungarian
     on the confusion matrix). Raw accuracy far below matched accuracy means the model found the
     right *groups* with the wrong *names*; whether that is acceptable depends on which renamings
     the data can rule out.
   * :func:`merged_classes` lists true classes that share one predicted class. No renaming can
     fix a merge, and a merge is often almost free in the training loss.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


def confusion(pred: torch.Tensor, y: torch.Tensor, k: int = 10) -> torch.Tensor:
    """Counts ``C[true, predicted]``."""
    c = torch.zeros(k, k, dtype=torch.long)
    c.index_put_((y.long(), pred.long()), torch.ones(len(y), dtype=torch.long), accumulate=True)
    return c


def collapse_report(logits: torch.Tensor) -> dict:
    """Label-free collapse and hedging statistics for ``logits (M, K)`` on a balanced sample."""
    k = logits.shape[1]
    probs = F.softmax(logits.float(), -1)
    shares = torch.bincount(probs.argmax(1), minlength=k).float() / len(probs)
    marginal = probs.mean(0)
    entropy = -(probs * probs.clamp(min=1e-12).log()).sum(1).mean()
    return {
        "max_share": shares.max().item(),  # balanced: 1 / K
        "dead_classes": int((shares < 0.2 / k).sum()),  # predicted for < a fifth of their fair share
        "mean_confidence": probs.max(1).values.mean().item(),  # near 1 / K means hedging
        "mean_entropy_bits": entropy.item() / math.log(2),  # log2(K) means uniform
        "marginal_kl_from_uniform": (marginal * (marginal * k).clamp(min=1e-12).log()).sum().item(),
    }


def matched_accuracy(pred: torch.Tensor, y: torch.Tensor, k: int = 10, classes=None):
    """Accuracy after the best one-to-one renaming of predicted classes, optionally restricted to
    the true ``classes`` (renaming within them only). Returns ``(accuracy, mapping)`` with
    ``mapping[true class] = predicted class``."""
    classes = list(range(k)) if classes is None else list(classes)
    keep = torch.isin(y, torch.tensor(classes))
    c = confusion(pred[keep], y[keep], k)[classes][:, classes]
    rows, cols = linear_sum_assignment(-c.numpy())
    mapping = {classes[r]: classes[col] for r, col in zip(rows, cols, strict=True)}
    return c[rows, cols].sum().item() / max(1, keep.sum().item()), mapping


def merged_classes(pred: torch.Tensor, y: torch.Tensor, k: int = 10, threshold: float = 0.5):
    """Groups of true classes whose majority prediction is the same class, as
    ``[(predicted, [true classes])]``. A class counts if more than ``threshold`` of it goes there."""
    c = confusion(pred, y, k).float()
    frac = c / c.sum(1, keepdim=True).clamp(min=1)
    top, where = frac.max(1)
    groups: dict[int, list[int]] = {}
    for true in range(k):
        if top[true] > threshold:
            groups.setdefault(int(where[true]), []).append(true)
    return [(p, ts) for p, ts in groups.items() if len(ts) > 1]


def summary(logits: torch.Tensor, y: torch.Tensor) -> dict:
    """Accuracy, matched accuracy, the collapse report and merges in one dict."""
    pred = logits.argmax(1)
    k = logits.shape[1]
    out = {"accuracy": (pred == y).float().mean().item(), "matched_accuracy": matched_accuracy(pred, y, k)[0]}
    out.update(collapse_report(logits))
    out["merged"] = merged_classes(pred, y, k)
    return out


def expected_position_marginals(k: int, length: int) -> torch.Tensor:
    """``P(z_t = c)`` when each sequence is a uniformly random set of ``length`` distinct labels
    from ``range(k)``, sorted. Shape ``(length, k)``, float64.

    ``z_t = c`` means ``t`` of the other labels are below ``c`` and ``length - 1 - t`` above it.
    The rows differ (position 1 is never ``k - 1``), which is why increasing sequences identify
    the labels: each class has its own position profile.
    """
    table = [[math.comb(c, t) * math.comb(k - 1 - c, length - 1 - t) for c in range(k)] for t in range(length)]
    return torch.tensor(table, dtype=torch.float64) / math.comb(k, length)


def label_free_report(log_probs: torch.Tensor, prior: torch.Tensor | None = None) -> dict:
    """Checks for an increasing-sequence classifier that need no labels.

    ``log_probs (B, L, K)`` on held-out sequences. Returns ``satisfied``, the fraction of sequences
    whose argmax labels are strictly increasing (catches swapped neighbours), and ``marginal_kl``,
    ``sum_t KL(prior_t || mean prediction at t)`` against :func:`expected_position_marginals`
    (catches dead and merged classes). Neither catches a model that is confident and consistent
    but wrong on a subset that happens to respect the constraint.
    """
    _, length, k = log_probs.shape
    labels = log_probs.argmax(-1)
    satisfied = (labels[:, 1:] > labels[:, :-1]).all(1).double().mean() if length > 1 else torch.tensor(1.0)
    prior = (expected_position_marginals(k, length) if prior is None else prior).to(torch.float64)
    predicted = log_probs.double().exp().mean(0)
    kl = (torch.xlogy(prior, prior) - torch.xlogy(prior, predicted)).sum()
    return dict(satisfied=float(satisfied), marginal_kl=float(kl))
