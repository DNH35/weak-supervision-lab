"""Classifiers trained only through constraints on the joint labels of several images.

Each method maximizes the exact marginal likelihood of what is observed, summing over every
latent labeling consistent with it, plus :func:`~weaksup.losses.balance_penalty` to rule out the
collapsed solution. Restarts are selected by training NLL, which needs no labels: only labelings
that explain every observation can drive the NLL to zero.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from weaksup.latent import log_marginal_increasing, log_prob_sum_equals
from weaksup.losses import balance_penalty
from weaksup.modules import small_cnn
from weaksup.training import predict_logits


class Relabeled(nn.Module):
    """Wraps a cluster model so that output column ``l`` is the logit of the cluster named ``l``."""

    def __init__(self, model: nn.Module, cluster_of_label: torch.Tensor):
        super().__init__()
        self.model = model
        self.register_buffer("cluster_of_label", cluster_of_label)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)[:, self.cluster_of_label]


def train_increasing_sequences(images: torch.Tensor, seed: int = 0, restarts: int = 6,
                               epochs: int = 10) -> nn.Module:
    """Digit classifier from unlabeled rows of images whose digits are strictly increasing.

    ``images (N, L, 1, 28, 28)``. Loss: ``-log P(z_1 < ... < z_L)`` via
    :func:`~weaksup.latent.log_marginal_increasing`.

    *Identifiability*: the order breaks the label-permutation symmetry, since each class has its
    own distribution over positions (see :func:`~weaksup.diagnostics.expected_position_marginals`).
    With only "all distinct" every permutation would fit equally well.

    *Failure modes*: a single run can stall with a dead class or two adjacent digits swapped; both
    leave the training NLL clearly above zero, so the balance term plus NLL-selected restarts fix them.
    """
    n, length = images.shape[:2]
    best_model, best_nll = None, float("inf")
    for restart in range(restarts):
        torch.manual_seed(seed + restart)
        model = small_cnn()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        for _ in range(epochs):
            epoch_nll = 0.0
            for batch in torch.randperm(n).split(128):
                x = images[batch]
                log_probs = F.log_softmax(model(x.reshape(-1, 1, 28, 28)), -1).reshape(len(batch), length, 10)
                nll = -log_marginal_increasing(log_probs).mean()
                optimizer.zero_grad()
                (nll + balance_penalty(log_probs)).backward()
                optimizer.step()
                epoch_nll += nll.item() * len(batch) / n
            if epoch_nll < 0.02:
                break
        if epoch_nll < best_nll:
            best_model, best_nll = model, epoch_nll
        if best_nll < 0.02:
            break
    return best_model.eval()


def train_max_of_triples(images: torch.Tensor, max_digit: torch.Tensor, restarts: int = 3,
                         epochs: int = 6) -> nn.Module:
    """Digit classifier from triples of distinct digits where only the maximum is given.

    ``P(max = m, distinct) = sum over distinct (a, b, c) with max m of p1(a) p2(b) p3(c)``, using a
    precomputed ``(10, 10, 10, 10)`` validity mask.

    *Identifiability*: exactly the permutations of {0, 1, 2} leave every observation unchanged.
    0 and 1 are never the maximum, and 2 is the maximum of only the triple {0, 1, 2}, which any
    permutation of the set maps to itself; any permutation that moves a digit >= 3 changes the
    maximum of some triple. Distinctness still *separates* the three classes because they co-occur,
    so the model learns three clean clusters with arbitrary names, and a near-zero NLL does not
    prove the intended names were learned.
    """
    n = images.shape[0]
    d = torch.arange(10)
    a, b, c = d[:, None, None], d[None, :, None], d[None, None, :]
    distinct = (a != b) & (b != c) & (a != c)
    top = torch.maximum(torch.maximum(a, b), c)
    valid = distinct[None] & (top[None] == d[:, None, None, None])  # (m, a, b, c)
    best_model, best_nll = None, float("inf")
    for restart in range(restarts):
        torch.manual_seed(restart)
        model = small_cnn()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        for _ in range(epochs):
            epoch_nll = 0.0
            for batch in torch.randperm(n).split(128):
                lp = F.log_softmax(model(images[batch].reshape(-1, 1, 28, 28)), -1).reshape(-1, 3, 10)
                joint = lp[:, 0, :, None, None] + lp[:, 1, None, :, None] + lp[:, 2, None, None, :]
                joint = joint.masked_fill(~valid[max_digit[batch]], -torch.inf)
                nll = -torch.logsumexp(joint.flatten(1), dim=1).mean()
                optimizer.zero_grad()
                (nll + balance_penalty(lp)).backward()
                optimizer.step()
                epoch_nll += nll.item() * len(batch) / n
        if epoch_nll < best_nll:
            best_model, best_nll = model, epoch_nll
        if best_nll < 0.05:
            break
    return best_model.eval()


def train_same_different(images_a: torch.Tensor, images_b: torch.Tensor, same: torch.Tensor,
                         anchor_images: torch.Tensor, anchor_labels: torch.Tensor,
                         restarts: int = 3, epochs: int = 6) -> nn.Module:
    """Digit classifier from same/different pairs plus a single labeled anchor per class.

    Each image gets a distribution over 10 latent classes and ``P(same) = sum_k p_a(k) p_b(k)``.
    Pairs identify the classes up to a permutation; the anchors name the clusters afterwards by a
    Hungarian match.

    *Degenerate solution*: with 10% positives, the uniform prediction gives ``P(same) = 0.1``,
    exactly the base rate, so the constant model is a stationary point with a respectable loss.
    A balance term cannot help (uniform is balanced); a per-prediction entropy penalty does, with
    restarts when the loss stays near the base-rate entropy.
    """
    n = images_a.shape[0]
    best_model, best_loss = None, float("inf")
    for restart in range(restarts):
        torch.manual_seed(restart)
        model = small_cnn()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        for _ in range(epochs):
            epoch_loss = 0.0
            for batch in torch.randperm(n).split(128):
                lp_a = F.log_softmax(model(images_a[batch]), -1)
                lp_b = F.log_softmax(model(images_b[batch]), -1)
                log_same = torch.logsumexp(lp_a + lp_b, -1).clamp(max=-1e-6)
                log_diff = torch.log(-torch.expm1(log_same))
                y = same[batch]
                nll = -(y * log_same + (1 - y) * log_diff).mean()
                lp = torch.cat([lp_a, lp_b])
                entropy = -(lp.exp() * lp).sum(-1).mean()
                optimizer.zero_grad()
                (nll + balance_penalty(lp) + 0.1 * entropy).backward()
                optimizer.step()
                epoch_loss += nll.item() * len(batch) / n
        if epoch_loss < best_loss:
            best_model, best_loss = model, epoch_loss
        if best_loss < 0.05:  # the base-rate (uniform) solution sits near 0.325
            break
    log_p = F.log_softmax(predict_logits(best_model, anchor_images), -1)  # (anchor, cluster)
    rows, cols = linear_sum_assignment(-log_p.numpy())
    cluster_of_label = torch.empty(10, dtype=torch.long)
    cluster_of_label[anchor_labels[rows]] = torch.as_tensor(cols)
    return Relabeled(best_model, cluster_of_label).eval()


def train_bag_totals(images: torch.Tensor, total: torch.Tensor, restarts: int = 3, epochs: int = 12) -> nn.Module:
    """Digit classifier from bags of images where only the sum of the digits is given.

    The total is a sum of independent categoricals, so its exact likelihood is the convolution of
    the per-image distributions (:func:`~weaksup.latent.log_prob_sum_equals`). Totals pin down every
    label, so no renaming is forgiven at evaluation.

    *Failure mode*: matching only the *expected* total (e.g. MSE on ``E[total]``) constrains means
    only, so a model can be right on average while splitting a 4.5 across 0 and 9.
    """
    n_bags, bag_size = images.shape[:2]
    best_model, best_nll = None, float("inf")
    for restart in range(restarts):
        torch.manual_seed(restart)
        model = small_cnn()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        for _ in range(epochs):
            epoch_nll = 0.0
            for batch in torch.randperm(n_bags).split(64):
                lp = F.log_softmax(model(images[batch].reshape(-1, 1, 28, 28)), -1).reshape(-1, bag_size, 10)
                nll = -log_prob_sum_equals(lp, total[batch]).mean()
                optimizer.zero_grad()
                (nll + balance_penalty(lp)).backward()
                optimizer.step()
                epoch_nll += nll.item() * len(batch) / n_bags
        if epoch_nll < best_nll:
            best_model, best_nll = model, epoch_nll
        if best_nll < 0.1:
            break
    return best_model.eval()
