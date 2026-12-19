"""Losses for weak, aggregate and indirect labels, plus proper scoring rules.

Each loss is the exact negative log-likelihood (or a risk estimator) of what is *actually
observed*: bag labels, bag totals, label proportions, rankings, noisy labels, positive and
unlabeled examples, or a full predictive distribution.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def balance_penalty(log_probs: torch.Tensor) -> torch.Tensor:
    """``KL(mean prediction || uniform)`` over every row of ``log_probs (..., K)``.

    Weak objectives often have a degenerate optimum where one class absorbs everything or some
    classes die; when the classes are known to be roughly balanced this term removes it.
    """
    marginal = log_probs.exp().reshape(-1, log_probs.shape[-1]).mean(0)
    return (marginal * (marginal * marginal.numel()).clamp(min=1e-12).log()).sum()


def llp_loss(probs: torch.Tensor, bag_ids: torch.Tensor, target_props: torch.Tensor) -> torch.Tensor:
    """Learning from label proportions: only each bag's class histogram is known.

    ``probs (N, K)``, ``bag_ids (N,)`` in ``[0, M)``, ``target_props (M, K)``. Returns the mean over
    non-empty bags of ``KL(target || mean predicted distribution in the bag)``, with 0 log 0 = 0.
    """
    num_bags, k = target_props.shape
    expanded = bag_ids[:, None].expand(-1, k)
    totals = torch.zeros(num_bags, k, dtype=probs.dtype).scatter_add(0, expanded, probs)
    counts = torch.zeros(num_bags, dtype=probs.dtype).scatter_add(
        0, bag_ids, torch.ones_like(bag_ids, dtype=probs.dtype))
    present = counts > 0
    mean = totals[present] / counts[present, None]
    target = target_props[present]
    return (torch.xlogy(target, target) - torch.xlogy(target, mean)).sum(-1).mean()


def pinball_loss(pred: torch.Tensor, target: torch.Tensor, q: float) -> torch.Tensor:
    """Mean quantile (pinball) loss at level ``q``; its minimizer is the ``q``-quantile."""
    error = target - pred
    return torch.maximum(q * error, (q - 1) * error).mean()


def forward_corrected_nll(logits: torch.Tensor, noisy: torch.Tensor, transition: torch.Tensor) -> torch.Tensor:
    """NLL of noisy labels under a model of the *clean* class (Patrini et al. 2017).

    ``transition[i, j] = P(noisy = j | clean = i)``; ``P(noisy | x) = sum_c P(c | x) T[c, noisy]``
    is evaluated in log space, so it stays finite for extreme logits and zero entries of ``T``.
    """
    log_clean = F.log_softmax(logits, dim=-1)
    log_noisy = torch.logsumexp(log_clean[:, :, None] + transition.log()[None, :, :], dim=1)
    return F.nll_loss(log_noisy, noisy)


def nnpu_loss(logits_pos: torch.Tensor, logits_unl: torch.Tensor, prior: float) -> torch.Tensor:
    """Non-negative positive-unlabeled risk (Kiryo et al. 2017) with the logistic loss.

    The negative-class risk is estimated as ``E_unl[l-] - prior * E_pos[l-]``. A flexible model
    can drive this unbiased estimate below zero by memorizing the positives, which is impossible
    for a true risk; when that happens the gradient ascends on it instead (the "non-negative"
    correction) rather than descending further into overfitting.
    """
    pos_as_pos = F.binary_cross_entropy_with_logits(logits_pos, torch.ones_like(logits_pos))
    pos_as_neg = F.binary_cross_entropy_with_logits(logits_pos, torch.zeros_like(logits_pos))
    unl_as_neg = F.binary_cross_entropy_with_logits(logits_unl, torch.zeros_like(logits_unl))
    negative_risk = unl_as_neg - prior * pos_as_neg
    if negative_risk >= 0:
        return prior * pos_as_pos + negative_risk
    return -negative_risk


def mil_noisy_or_nll(logits: torch.Tensor, bag_ids: torch.Tensor, bag_labels: torch.Tensor) -> torch.Tensor:
    """Multiple-instance learning: a bag is positive iff at least one instance is positive.

    ``P(bag negative) = prod_i (1 - p_i)``. ``logits (N,)``, ``bag_ids (N,)`` in ``[0, M)``,
    ``bag_labels (M,)``. Returns the mean NLL over non-empty bags, finite with finite gradients for
    any logits: ``log(1 - exp(a))`` uses ``log(-expm1(a))`` near 0 and ``log1p(-exp(a))`` far from
    it (Maechler 2012), and each ``torch.where`` branch receives an input that is safe for it,
    because ``where`` multiplies the unused branch's gradient by 0 and ``0 * inf = NaN``.
    """
    num_bags = bag_labels.shape[0]
    log_neg = torch.zeros(num_bags, dtype=logits.dtype, device=logits.device).index_add(
        0, bag_ids, F.logsigmoid(-logits))
    present = torch.bincount(bag_ids, minlength=num_bags) > 0
    a = log_neg.clamp(max=-1e-300 if logits.dtype == torch.float64 else -1e-38)
    near_zero = a > -math.log(2)
    a_near = torch.where(near_zero, a, torch.full_like(a, -1.0))
    a_far = torch.where(near_zero, torch.full_like(a, -1.0), a)
    log_pos = torch.where(near_zero, torch.log(-torch.expm1(a_near)), torch.log1p(-torch.exp(a_far)))
    y = bag_labels.to(logits.dtype)
    return -(y * log_pos + (1 - y) * log_neg)[present].mean()


def gaussian_bag_nll(mean: torch.Tensor, log_var: torch.Tensor, bag_ids: torch.Tensor,
                     bag_totals: torch.Tensor) -> torch.Tensor:
    """Sums of continuous latents: ``y_i ~ N(mean_i, exp(log_var_i))`` independently, but only
    each bag's total is observed (e.g. a desk's daily P&L, not each trade's).

    Means and variances of independent Gaussians add, so the bag total is Gaussian too.
    Returns the mean NLL over non-empty bags, including the ``0.5 log(2 pi)`` constant. Only the
    *sum* of the instance variances in a bag is identified, so per-instance noise needs varied
    bag compositions to be recoverable.
    """
    num_bags = bag_totals.shape[0]
    zeros = torch.zeros(num_bags, dtype=mean.dtype, device=mean.device)
    mu = zeros.index_add(0, bag_ids, mean)
    var = zeros.index_add(0, bag_ids, log_var.exp())
    present = torch.bincount(bag_ids, minlength=num_bags) > 0
    nll = 0.5 * (math.log(2 * math.pi) + var.log() + (bag_totals - mu) ** 2 / var)
    return nll[present].mean()


def plackett_luce_log_prob(scores: torch.Tensor, rankings: torch.Tensor) -> torch.Tensor:
    """Log-probability of top-``k`` rankings under Plackett-Luce.

    ``scores (B, n)``; ``rankings (B, k)`` lists the top ``k`` items best first. Each next item is
    drawn by a softmax over the items not yet placed. Reordering each row (ranked items first)
    turns the denominators into a reversed ``logcumsumexp``. With ``n = 2`` this is
    Bradley-Terry; with ``k = 1`` a softmax. Scores are identified only up to an additive constant.
    """
    batch, n = scores.shape
    k = rankings.shape[1]
    key = (k + torch.arange(n, device=scores.device)).expand(batch, n).clone()
    key.scatter_(1, rankings, torch.arange(k, device=scores.device).expand(batch, k).clone())
    ordered = scores.gather(1, key.argsort(dim=1))
    remaining = torch.logcumsumexp(ordered.flip(1), dim=1).flip(1)
    return (ordered[:, :k] - remaining[:, :k]).sum(1)


def gaussian_nll(mean: torch.Tensor, log_var: torch.Tensor, y: torch.Tensor, beta: float = 0.0) -> torch.Tensor:
    """Heteroscedastic Gaussian NLL, optionally beta-weighted (Seitzer et al. 2022).

    ``d NLL / d mean = (mean - y) / var``, so points the model already calls noisy barely move the
    mean. Weighting each term by ``var.detach() ** beta`` rescales that gradient without moving the
    optimum of ``var``; the weight must be detached or it would itself be optimized.
    """
    var = log_var.exp()
    nll = 0.5 * (math.log(2 * math.pi) + log_var + (y - mean) ** 2 / var)
    if beta:
        nll = nll * var.detach() ** beta
    return nll.mean()


def mdn_nll(logit_pi: torch.Tensor, mu: torch.Tensor, log_sigma: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Mixture-density NLL, ``y | x ~ sum_m pi_m N(mu_m, sigma_m^2)``, computed in log space so it
    stays finite when ``y`` is far from every component. Use it for multimodal targets."""
    z = (y[:, None] - mu) / log_sigma.exp()
    log_component = -0.5 * z ** 2 - log_sigma - 0.5 * math.log(2 * math.pi)
    return -torch.logsumexp(F.log_softmax(logit_pi, dim=-1) + log_component, dim=-1).mean()


def crps_gaussian(mean: torch.Tensor, std: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Mean continuous ranked probability score of Gaussian forecasts (closed form).

    ``CRPS(F, y) = E|X - y| - 0.5 E|X - X'|``. Unlike the NLL it is in the units of ``y`` and
    grows only linearly for overconfident forecasts.
    """
    z = (y - mean) / std
    cdf = 0.5 * (1 + torch.erf(z / math.sqrt(2)))
    pdf = torch.exp(-0.5 * z ** 2) / math.sqrt(2 * math.pi)
    return (std * (z * (2 * cdf - 1) + 2 * pdf - 1 / math.sqrt(math.pi))).mean()
