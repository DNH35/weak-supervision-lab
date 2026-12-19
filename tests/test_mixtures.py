import numpy as np
import pytest
import torch

from weaksup.mixtures import gmm_em, gmm_fit_gradient, gmm_log_likelihood


def mixture(seed=0):
    g = torch.Generator().manual_seed(seed)
    means = torch.tensor([[0.0, 0.0], [5.0, 1.0], [1.0, 6.0]], dtype=torch.float64)
    sds = torch.tensor([[1.0, 0.5], [0.7, 1.2], [1.0, 1.0]], dtype=torch.float64)
    z = torch.multinomial(torch.tensor([0.5, 0.3, 0.2]), 6000, replacement=True, generator=g)
    return means[z] + sds[z] * torch.randn(6000, 2, generator=g, dtype=torch.float64), means, sds


def test_gmm_log_likelihood():
    x, means, sds = mixture()
    w = torch.tensor([0.5, 0.3, 0.2], dtype=torch.float64)
    density = sum(w[j] * torch.distributions.Normal(means[j], sds[j]).log_prob(x).sum(-1).exp() for j in range(3))
    assert gmm_log_likelihood(x, w, means, sds ** 2).item() == pytest.approx(density.log().mean().item())


def test_em_is_monotone_and_recovers_parameters():
    x, means, sds = mixture()
    fit = gmm_em(x, 3, iters=100)
    history = np.array(fit["log_likelihoods"])
    assert len(history) == 100 and (np.diff(history) > -1e-9).all()
    order, truth_order = fit["means"][:, 0].argsort(), means[:, 0].argsort()
    assert torch.allclose(fit["means"][order], means[truth_order], atol=0.1)
    assert torch.allclose(fit["variances"][order].sqrt(), sds[truth_order], atol=0.1)
    assert sorted(fit["weights"].tolist()) == pytest.approx([0.2, 0.3, 0.5], abs=0.03)


def test_hard_em_is_biased_on_overlapping_components():
    g = torch.Generator().manual_seed(1)
    z = torch.randint(0, 2, (20000,), generator=g)
    x = ((2.0 * z - 1) + torch.randn(20000, generator=g, dtype=torch.float64))[:, None]  # means -1, +1, sd 1
    soft, hard = gmm_em(x, 2, iters=300), gmm_em(x, 2, iters=300, hard=True)
    truth = torch.tensor([-1.0, 1.0], dtype=torch.float64)
    assert torch.allclose(soft["means"].squeeze().sort().values, truth, atol=0.2)
    assert torch.allclose(soft["variances"].squeeze(), torch.ones(2, dtype=torch.float64), atol=0.25)
    assert not torch.allclose(hard["means"].squeeze().sort().values, truth, atol=0.2)
    assert hard["log_likelihoods"][-1] < soft["log_likelihoods"][-1] - 0.005


def test_gradient_ascent_reaches_the_em_likelihood():
    x, _, _ = mixture(2)
    em = gmm_em(x, 3, iters=150, restarts=1, seed=4)
    gd = gmm_fit_gradient(x, 3, steps=1500, seed=4)
    assert gd["log_likelihoods"][-1] > em["log_likelihoods"][-1] - 0.02
