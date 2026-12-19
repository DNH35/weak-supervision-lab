import itertools
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from weaksup import losses


def test_balance_penalty_is_zero_when_balanced_and_positive_when_collapsed():
    balanced = F.log_softmax(torch.eye(4) * 5, -1)
    collapsed = F.log_softmax(torch.zeros(4, 4).index_fill(1, torch.tensor([0]), 5.0), -1)
    assert losses.balance_penalty(balanced).item() == pytest.approx(0.0, abs=1e-6)
    assert losses.balance_penalty(collapsed).item() > 0.5


def test_llp_loss():
    probs = torch.tensor([[0.9, 0.1], [0.5, 0.5], [0.2, 0.8]], dtype=torch.float64)
    bags = torch.tensor([0, 0, 2])  # bag 1 is empty
    target = torch.tensor([[0.7, 0.3], [0.5, 0.5], [0.0, 1.0]], dtype=torch.float64)
    assert losses.llp_loss(probs, bags, target).item() == pytest.approx(math.log(1 / 0.8) / 2)


def test_pinball_minimizer_is_the_quantile():
    y = torch.randn(4001, generator=torch.Generator().manual_seed(0))
    p = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.Adam([p], lr=0.02)
    for _ in range(800):
        optimizer.zero_grad()
        losses.pinball_loss(p.expand_as(y), y, 0.9).backward()
        optimizer.step()
    assert p.item() == pytest.approx(y.quantile(0.9).item(), abs=0.06)


def test_forward_correction():
    logits = torch.tensor([[2.0, -1.0], [0.0, 1.0]], dtype=torch.float64)
    T = torch.tensor([[0.8, 0.2], [0.3, 0.7]], dtype=torch.float64)
    noisy = torch.tensor([1, 0])
    expected = -((F.softmax(logits, -1) @ T)[[0, 1], noisy]).log().mean()
    assert losses.forward_corrected_nll(logits, noisy, T).item() == pytest.approx(expected.item())


def test_forward_correction_extreme_logits_and_zero_transitions():
    logits = torch.tensor([[1000.0, -1000.0]], dtype=torch.float64, requires_grad=True)
    T = torch.tensor([[0.9, 0.1], [0.0, 1.0]], dtype=torch.float64)
    loss = losses.forward_corrected_nll(logits, torch.tensor([1]), T)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()


def test_nnpu_both_branches():
    bce = F.binary_cross_entropy_with_logits
    pos = torch.tensor([3.0, 2.0])
    unl = torch.tensor([1.0, 2.0])
    risk = bce(unl, torch.zeros(2)) - 0.3 * bce(pos, torch.zeros(2))
    assert risk > 0
    assert losses.nnpu_loss(pos, unl, 0.3).item() == pytest.approx((0.3 * bce(pos, torch.ones(2)) + risk).item())
    unl = torch.tensor([-8.0, -8.0])
    risk = bce(unl, torch.zeros(2)) - 0.3 * bce(pos, torch.zeros(2))
    assert risk < 0
    assert losses.nnpu_loss(pos, unl, 0.3).item() == pytest.approx(-risk.item())


# ---------------------------------------------------------------- multiple-instance learning
def test_mil_matches_definition():
    torch.manual_seed(0)
    logits = torch.randn(9, dtype=torch.float64) * 2
    bag_ids = torch.tensor([0, 0, 0, 1, 1, 3, 3, 3, 3])  # bag 2 is empty
    labels = torch.tensor([1.0, 0.0, 0.0, 1.0], dtype=torch.float64)
    p = torch.sigmoid(logits)
    expected = []
    for b in (0, 1, 3):
        negative = torch.prod(1 - p[bag_ids == b])
        expected.append(-torch.log(1 - negative) if labels[b] == 1 else -torch.log(negative))
    assert losses.mil_noisy_or_nll(logits, bag_ids, labels).item() == pytest.approx(torch.stack(expected).mean().item())


@pytest.mark.parametrize("value,label", [(-60.0, 1.0), (60.0, 0.0), (60.0, 1.0), (-60.0, 0.0), (-200.0, 1.0)])
def test_mil_extreme_logits_are_finite(value, label):
    logits = torch.full((4,), value, requires_grad=True)
    loss = losses.mil_noisy_or_nll(logits, torch.zeros(4, dtype=torch.long), torch.tensor([label]))
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()


def test_mil_tiny_positive_probability_is_accurate():
    logits = torch.full((4,), -60.0, dtype=torch.float64)
    loss = losses.mil_noisy_or_nll(logits, torch.zeros(4, dtype=torch.long), torch.tensor([1.0], dtype=torch.float64))
    assert loss.item() == pytest.approx(60 - math.log(4), abs=1e-6)  # log(1 - (1-p)^4) ~ log(4p)


def test_mil_learns_instance_classifier_from_bag_labels():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(4000, 2, generator=g)
    positive = x[:, 0] > 1.2  # about 1 in 9 instances
    bag_ids = torch.arange(4000) // 8
    labels = torch.zeros(500).index_add(0, bag_ids, positive.float()).clamp(max=1)
    w = torch.zeros(2, requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.Adam([w, b], lr=0.05)
    for _ in range(800):
        optimizer.zero_grad()
        losses.mil_noisy_or_nll(x @ w + b, bag_ids, labels).backward()
        optimizer.step()
    assert (((x @ w + b) > 0) == positive).float().mean().item() > 0.95


# ---------------------------------------------------------------- continuous bag totals
def test_gaussian_bag_nll_matches_distribution():
    torch.manual_seed(1)
    mean, log_var = torch.randn(7, dtype=torch.float64), torch.randn(7, dtype=torch.float64) * 0.5
    bag_ids = torch.tensor([0, 0, 2, 2, 2, 3, 0])  # bag 1 is empty
    totals = torch.randn(4, dtype=torch.float64) * 3
    expected = []
    for b in (0, 2, 3):
        sel = bag_ids == b
        dist = torch.distributions.Normal(mean[sel].sum(), log_var[sel].exp().sum().sqrt())
        expected.append(-dist.log_prob(totals[b]))
    got = losses.gaussian_bag_nll(mean, log_var, bag_ids, totals).item()
    assert got == pytest.approx(torch.stack(expected).mean().item())


def test_gaussian_bag_nll_recovers_instance_model():
    g = torch.Generator().manual_seed(0)
    N = 6000
    x = torch.randn(N, generator=g, dtype=torch.float64)
    y = 1.5 * x - 0.5 + 0.7 * torch.randn(N, generator=g, dtype=torch.float64)
    sizes = torch.randint(1, 7, (N,), generator=g)
    bag_ids = torch.repeat_interleave(torch.arange(N), sizes)[:N]  # varied bag sizes
    totals = torch.zeros(N, dtype=torch.float64).index_add(0, bag_ids, y)
    params = torch.zeros(3, dtype=torch.float64, requires_grad=True)  # slope, intercept, log var
    optimizer = torch.optim.Adam([params], lr=0.05)
    for _ in range(600):
        optimizer.zero_grad()
        losses.gaussian_bag_nll(params[0] * x + params[1], params[2].expand(N), bag_ids, totals).backward()
        optimizer.step()
    slope, intercept, log_var = params.tolist()
    assert slope == pytest.approx(1.5, abs=0.08) and intercept == pytest.approx(-0.5, abs=0.08)
    assert math.exp(log_var / 2) == pytest.approx(0.7, abs=0.1)


# ---------------------------------------------------------------- rankings
@pytest.mark.parametrize("n,k", [(4, 4), (5, 2), (4, 1)])
def test_plackett_luce_is_a_distribution(n, k):
    torch.manual_seed(0)
    scores = torch.randn(3, n, dtype=torch.float64)
    rankings = torch.tensor(list(itertools.permutations(range(n), k)))
    total = torch.stack([losses.plackett_luce_log_prob(scores, r.expand(3, k)).exp() for r in rankings]).sum(0)
    assert torch.allclose(total, torch.ones(3, dtype=torch.float64))


def test_plackett_luce_special_cases_and_recovery():
    s = torch.tensor([[0.3, -1.2, 2.0]], dtype=torch.float64)
    top1 = losses.plackett_luce_log_prob(s, torch.tensor([[2]])).item()
    assert top1 == pytest.approx(F.log_softmax(s, -1)[0, 2].item())
    pair = torch.tensor([[1.0, -0.5]], dtype=torch.float64)
    assert losses.plackett_luce_log_prob(pair, torch.tensor([[1, 0]])).item() == pytest.approx(
        F.logsigmoid(torch.tensor(-1.5)).item())
    g = torch.Generator().manual_seed(0)
    true = torch.randn(6, generator=g, dtype=torch.float64)
    noisy = true + -torch.log(-torch.log(torch.rand(3000, 6, generator=g, dtype=torch.float64)))
    rankings = noisy.argsort(1, descending=True)[:, :3]  # top 3 of 6 via the Gumbel trick
    scores = torch.zeros(6, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.Adam([scores], lr=0.05)
    for _ in range(400):
        optimizer.zero_grad()
        (-losses.plackett_luce_log_prob(scores.expand(3000, 6), rankings).mean()).backward()
        optimizer.step()
    fitted = scores.detach() - scores.detach().mean()
    assert torch.allclose(fitted, true - true.mean(), atol=0.12)  # identified up to a constant


# ---------------------------------------------------------------- predictive distributions
def test_gaussian_nll_and_beta_weighting():
    torch.manual_seed(0)
    mean, log_var, y = (torch.randn(50, dtype=torch.float64) for _ in range(3))
    expected = F.gaussian_nll_loss(mean, y, log_var.exp(), full=True)
    assert losses.gaussian_nll(mean, log_var, y).item() == pytest.approx(expected.item())
    mu, lv = mean.clone().requires_grad_(), log_var.clone().requires_grad_()
    losses.gaussian_nll(mu, lv, y, beta=0.5).backward()
    var = log_var.exp()
    assert torch.allclose(mu.grad, (mean - y) / var * var ** 0.5 / 50)
    assert torch.allclose(lv.grad, 0.5 * (1 - (y - mean) ** 2 / var) * var ** 0.5 / 50)  # weight detached


def test_mdn_nll():
    torch.manual_seed(0)
    logit_pi, mu, log_sigma = (torch.randn(6, 3, dtype=torch.float64) for _ in range(3))
    y = torch.randn(6, dtype=torch.float64)
    normal = torch.distributions.Normal(mu, log_sigma.exp())
    density = (F.softmax(logit_pi, -1) * normal.log_prob(y[:, None]).exp()).sum(-1)
    assert losses.mdn_nll(logit_pi, mu, log_sigma, y).item() == pytest.approx(-density.log().mean().item())
    assert torch.isfinite(losses.mdn_nll(logit_pi, mu, log_sigma, torch.full((6,), 1e3, dtype=torch.float64)))


def test_crps_gaussian_matches_monte_carlo_and_is_proper():
    g = torch.Generator().manual_seed(0)
    x = 1.0 + 2.0 * torch.randn(400000, generator=g, dtype=torch.float64)
    x2 = 1.0 + 2.0 * torch.randn(400000, generator=g, dtype=torch.float64)
    y = torch.tensor(2.5, dtype=torch.float64)
    monte_carlo = (x - y).abs().mean() - 0.5 * (x - x2).abs().mean()
    one = torch.ones(1, dtype=torch.float64)
    value = losses.crps_gaussian(one, 2 * one, y[None])
    assert value.item() == pytest.approx(monte_carlo.item(), abs=0.01)
    outcomes = torch.randn(20000, generator=g, dtype=torch.float64)  # truth N(0, 1)
    stds = [0.5, 0.8, 1.0, 1.25, 2.0]
    zeros = torch.zeros(20000, dtype=torch.float64)
    scores = [losses.crps_gaussian(zeros, torch.full((20000,), s, dtype=torch.float64), outcomes).item() for s in stds]
    assert int(np.argmin(scores)) == 2
