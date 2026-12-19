"""Exact marginal likelihoods over structured latent labels.

Setting: a classifier gives independent per-position categoricals ``log_probs`` of shape
``(B, L, K)``, but only a *constraint* on the joint label sequence ``z_1..z_L`` is observed
("the digits are increasing", "they sum to 17", "at least one is a 7"). The training signal is
``log P(constraint) = log sum_{z satisfies it} prod_t p_t(z_t)``, which is differentiable in
the classifier and computed here by dynamic programming instead of enumerating ``K^L``
sequences.

Every DP follows the same recipe: choose the state the recursion must remember, write how one
more position updates it, and ``logsumexp`` over accepting end states. All functions are
vectorized over the batch and the class dimension, loop only over ``L`` (or a small state),
and use a finite "log 0" so that gradients stay finite on impossible states.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

LOG_ZERO = -1e30
"""Finite stand-in for ``log 0``. Gradients of ``logsumexp``/``logcumsumexp`` are NaN when every
input is ``-inf`` (0/0 in the backward formula), while ``exp(-1e30)`` is exactly 0 in the value."""


def _pad(log_probs: torch.Tensor, width: int = 1) -> torch.Tensor:
    return torch.full((log_probs.shape[0], width), LOG_ZERO, dtype=log_probs.dtype, device=log_probs.device)


def log_marginal_increasing(log_probs: torch.Tensor) -> torch.Tensor:
    """``log P(z_1 < z_2 < ... < z_L)`` for independent ``z_t ~ Cat(exp(log_probs[:, t]))``.

    State: the last label ``k``; ``dp[k]`` is the log-mass of increasing prefixes ending at ``k``.
    A strict prefix ``logcumsumexp`` makes each step O(K), so the total cost is O(BLK).
    Returns ``(B,)``; ``-inf`` when ``L > K`` (no strictly increasing sequence exists).
    """
    if log_probs.shape[1] > log_probs.shape[2]:
        return torch.full_like(log_probs[:, 0, 0], -torch.inf)
    dp = log_probs[:, 0]
    for t in range(1, log_probs.shape[1]):
        below = torch.logcumsumexp(dp, dim=-1)
        dp = torch.cat([_pad(dp), below[:, :-1]], dim=-1) + log_probs[:, t]
    return torch.logsumexp(dp, dim=-1)


def posterior_marginals_increasing(log_probs: torch.Tensor) -> torch.Tensor:
    """``P(z_t = k | z increasing)``, shape ``(B, L, K)``.

    The gradient of a log-partition function with respect to its log-potentials is the vector of
    posterior marginals, so backpropagating through :func:`log_marginal_increasing` *is* the
    forward-backward algorithm.
    """
    with torch.enable_grad():
        lp = log_probs.detach().requires_grad_()
        (grad,) = torch.autograd.grad(log_marginal_increasing(lp).sum(), lp)
    return grad


def map_increasing(log_probs: torch.Tensor) -> torch.Tensor:
    """Most likely strictly increasing label sequence (Viterbi), ``LongTensor (B, L)``."""
    _, length, _ = log_probs.shape
    best = log_probs[:, 0]
    back = []
    for t in range(1, length):
        values, indices = torch.cummax(best, dim=-1)
        values = torch.cat([torch.full_like(values[:, :1], -torch.inf), values[:, :-1]], dim=-1)
        indices = torch.cat([torch.zeros_like(indices[:, :1]), indices[:, :-1]], dim=-1)
        best = values + log_probs[:, t]
        back.append(indices)
    current = best.argmax(-1)
    path = [current]
    for pointers in reversed(back):
        current = pointers.gather(1, current[:, None]).squeeze(1)
        path.append(current)
    return torch.stack(path[::-1], dim=1)


def log_prob_sum_equals(log_probs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """``log P(sum_t z_t = target)``: the distribution of a sum of independent categoricals is
    the convolution of the per-position distributions, accumulated over partial sums
    ``0..L(K-1)``. ``targets``: ``LongTensor (B,)``. Returns ``(B,)``."""
    batch, length, k = log_probs.shape
    size = length * (k - 1) + 1
    dp = torch.full((batch, size), LOG_ZERO, dtype=log_probs.dtype, device=log_probs.device)
    dp[:, 0] = 0.0
    source = torch.arange(size, device=dp.device)[:, None] - torch.arange(k, device=dp.device)[None, :]
    invalid = source < 0
    for t in range(length):
        previous = dp[:, source.clamp(min=0)].masked_fill(invalid, LOG_ZERO)  # (B, S, K)
        dp = torch.logsumexp(previous + log_probs[:, t, None, :], dim=-1)
    return dp.gather(1, targets[:, None]).squeeze(1)


def log_marginal_nondecreasing(log_probs: torch.Tensor) -> torch.Tensor:
    """``log P(z_1 <= ... <= z_L)``: the inclusive prefix sum (a label may follow itself)."""
    dp = log_probs[:, 0]
    for t in range(1, log_probs.shape[1]):
        dp = torch.logcumsumexp(dp, dim=-1) + log_probs[:, t]
    return torch.logsumexp(dp, dim=-1)


def _hit_miss(log_probs: torch.Tensor, label: int) -> tuple[torch.Tensor, torch.Tensor]:
    hit = log_probs[:, :, label]
    miss = torch.logsumexp(torch.cat([log_probs[:, :, :label], log_probs[:, :, label + 1:]], -1), -1)
    return hit, miss


def log_prob_contains(log_probs: torch.Tensor, label: int) -> torch.Tensor:
    """``log P(at least one z_t == label)`` with a two-state DP (seen / not seen yet).

    Equivalent to ``log(1 - prod_t (1 - p_t))``, but that form cancels catastrophically when
    the product is close to 1; the DP only ever adds log-masses.
    """
    total = torch.logsumexp(log_probs, dim=-1)  # (B, L); 0 when normalized
    hit, miss = _hit_miss(log_probs, label)
    unseen, seen = miss[:, 0], hit[:, 0]
    for t in range(1, log_probs.shape[1]):
        unseen, seen = unseen + miss[:, t], torch.logaddexp(seen + total[:, t], unseen + hit[:, t])
    return seen


def log_prob_count_equals(log_probs: torch.Tensor, label: int, counts: torch.Tensor) -> torch.Tensor:
    """``log P(#{t : z_t == label} == counts[b])``. State: occurrences so far, ``0..L``."""
    batch, length, _ = log_probs.shape
    hit, miss = _hit_miss(log_probs, label)
    pad = _pad(log_probs)
    dp = torch.cat([torch.zeros_like(pad), pad.expand(batch, length)], dim=1)  # count 0 w.p. 1
    for t in range(length):
        shifted = torch.cat([pad, dp[:, :-1]], dim=1)
        dp = torch.logaddexp(dp + miss[:, t, None], shifted + hit[:, t, None])
    return dp.gather(1, counts[:, None]).squeeze(1)


def log_marginal_adjacent_differ_by_one(log_probs: torch.Tensor) -> torch.Tensor:
    """``log P(|z_{t+1} - z_t| == 1 for all t)``; transitions from ``k - 1`` and ``k + 1`` only.
    The constraint forces labels to alternate parity."""
    pad = _pad(log_probs)
    dp = log_probs[:, 0]
    for t in range(1, log_probs.shape[1]):
        from_below = torch.cat([pad, dp[:, :-1]], dim=1)
        from_above = torch.cat([dp[:, 1:], pad], dim=1)
        dp = torch.logaddexp(from_below, from_above) + log_probs[:, t]
    return torch.logsumexp(dp, dim=-1)


def log_prob_permutation(log_probs: torch.Tensor, labels: list[int]) -> torch.Tensor:
    """``log P(z is some ordering of labels)`` for ``L`` distinct labels.

    State: the set of labels already placed, as a bitmask, so the cost is O(B L 2^L). This sums
    a matrix permanent (#P-hard in general): beyond small ``L`` use an approximation such as
    :func:`topk_log_marginal`.
    """
    batch, length, _ = log_probs.shape
    n = len(labels)
    if n != length:
        raise ValueError("a permutation of n labels needs exactly n positions")
    lp = log_probs[:, :, torch.tensor(labels, device=log_probs.device)]  # (B, L, n)
    masks = torch.arange(2 ** n, device=log_probs.device)
    dp = torch.full((batch, 2 ** n), LOG_ZERO, dtype=log_probs.dtype, device=log_probs.device)
    dp[:, 0] = 0.0  # the empty set, with probability 1
    for t in range(length):
        terms = []
        for i in range(n):
            has_i = ((masks >> i) & 1).bool()
            previous = dp[:, masks ^ (1 << i)] + lp[:, t, i, None]
            terms.append(previous.masked_fill(~has_i, LOG_ZERO))
        dp = torch.logsumexp(torch.stack(terms, dim=-1), dim=-1)
    return dp[:, -1]


def hmm_log_likelihood(log_emissions: torch.Tensor, log_transitions: torch.Tensor,
                       log_initial: torch.Tensor) -> torch.Tensor:
    """Forward algorithm for a Markov chain over hidden labels.

    ``log_emissions (B, L, S)`` are per-position log-potentials (e.g. a classifier's log-probs),
    ``log_transitions[i, j] = log P(s_{t+1}=j | s_t=i)`` and ``log_initial (S,)``. Every
    constraint in this module is a special case; "strictly increasing" is the transition
    matrix that is 0 on the strict upper triangle and ``-inf`` elsewhere.
    """
    alpha = log_initial + log_emissions[:, 0]
    for t in range(1, log_emissions.shape[1]):
        alpha = torch.logsumexp(alpha[:, :, None] + log_transitions[None], dim=1) + log_emissions[:, t]
    return torch.logsumexp(alpha, dim=-1)


def ctc_log_likelihood(log_probs: torch.Tensor, targets: torch.Tensor, blank: int = 0) -> torch.Tensor:
    """Connectionist temporal classification: ``log P(targets)`` summed over every frame
    alignment that collapses to them (merge repeats, then drop blanks).

    ``log_probs (B, T, K)``; ``targets (B, U)`` with no blanks. The state is the position in the
    blank-extended target ``[_, y1, _, y2, ..., yU, _]``; a step may stay, advance one, or skip
    a blank onto a label that differs from the one two back. Matches ``-F.ctc_loss``.
    """
    batch, frames, _ = log_probs.shape
    size = 2 * targets.shape[1] + 1
    extended = torch.full((batch, size), blank, dtype=torch.long, device=targets.device)
    extended[:, 1::2] = targets
    emit = log_probs.gather(2, extended[:, None, :].expand(batch, frames, size))  # (B, T, S)
    can_skip = torch.zeros(batch, size, dtype=torch.bool, device=targets.device)
    can_skip[:, 2:] = (extended[:, 2:] != blank) & (extended[:, 2:] != extended[:, :-2])
    pad = _pad(log_probs)
    alpha = torch.cat([emit[:, 0, :2], pad.expand(batch, size - 2)], dim=1)  # start in blank or y1
    for t in range(1, frames):
        advance = torch.cat([pad, alpha[:, :-1]], dim=1)
        skip = torch.cat([pad, pad, alpha[:, :-2]], dim=1).masked_fill(~can_skip, LOG_ZERO)
        alpha = torch.logsumexp(torch.stack([alpha, advance, skip]), dim=0) + emit[:, t]
    return torch.logaddexp(alpha[:, -1], alpha[:, -2])


def topk_log_marginal(log_probs: torch.Tensor, predicate: Callable[[torch.Tensor], torch.Tensor],
                      k: int) -> torch.Tensor:
    """Beam approximation of ``log P(predicate(z))`` for large ``K`` or a black-box constraint.

    Sums only over sequences whose every label is among its position's ``k`` most likely
    classes, costing O(B k^L). ``predicate`` maps a ``LongTensor (B, C, L)`` of enumerated label
    sequences to ``BoolTensor (B, C)``. The result is a lower bound on the exact log-marginal,
    equal to it when ``k = K``; if nothing in the beam satisfies the predicate it returns
    ``-1e30`` rather than ``-inf``. Its gradient ignores mass outside the beam, which is harmless
    once the classifier is confident and misleading early in training.
    """
    _, length, _ = log_probs.shape
    top_lp, top_idx = log_probs.topk(k, dim=-1)  # (B, L, k)
    combos = torch.cartesian_prod(*[torch.arange(k, device=log_probs.device)] * length).reshape(-1, length)
    positions = torch.arange(length, device=log_probs.device)[None, :]
    labels = top_idx[:, positions, combos]  # (B, C, L)
    scores = top_lp[:, positions, combos].sum(-1)  # (B, C)
    return torch.logsumexp(scores.masked_fill(~predicate(labels), LOG_ZERO), dim=-1)
