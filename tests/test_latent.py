"""Every dynamic program is checked against brute-force enumeration over all label sequences."""

import itertools

import pytest
import torch
import torch.nn.functional as F

from helpers import assert_finite_grad, path_scores, random_log_probs
from weaksup import latent


def increasing_paths(L, K):
    return torch.tensor(list(itertools.combinations(range(K), L)))


def all_paths(L, K):
    return torch.tensor(list(itertools.product(range(K), repeat=L)))


def brute_log_prob(lp, keep):
    """logsumexp of path scores over all K^L sequences where keep(paths) is True."""
    paths = all_paths(lp.shape[1], lp.shape[2])
    return torch.logsumexp(path_scores(lp, paths[keep(paths)]), dim=-1)


def increasing(labels):
    return (labels[..., 1:] > labels[..., :-1]).all(-1)


# ---------------------------------------------------------------- increasing sequences
@pytest.mark.parametrize("L,K", [(1, 4), (2, 5), (3, 10), (5, 7), (4, 4)])
def test_log_marginal_increasing_matches_enumeration(L, K):
    lp = random_log_probs(L=L, K=K)
    expected = torch.logsumexp(path_scores(lp, increasing_paths(L, K)), dim=-1)
    assert torch.allclose(latent.log_marginal_increasing(lp), expected)


def test_log_marginal_increasing_impossible_and_differentiable():
    assert torch.isneginf(latent.log_marginal_increasing(random_log_probs(L=4, K=3))).all()
    assert_finite_grad(latent.log_marginal_increasing, random_log_probs(L=3, K=10))


def test_log_marginal_increasing_does_not_underflow():
    lp = torch.full((1, 3, 10), -800.0, dtype=torch.float64)
    assert torch.isfinite(latent.log_marginal_increasing(lp)).all()


def test_posterior_marginals_match_enumeration():
    L, K = 3, 7
    lp = random_log_probs(L=L, K=K)
    paths = increasing_paths(L, K)
    weights = F.softmax(path_scores(lp, paths), dim=-1)
    expected = torch.zeros(lp.shape, dtype=torch.float64)
    for p, path in enumerate(paths):
        for t, k in enumerate(path):
            expected[:, t, k] += weights[:, p]
    assert torch.allclose(latent.posterior_marginals_increasing(lp), expected)


def test_map_increasing_matches_enumeration():
    lp = random_log_probs(B=20, L=3, K=10)
    paths = increasing_paths(3, 10)
    assert torch.equal(latent.map_increasing(lp), paths[path_scores(lp, paths).argmax(-1)])


# ---------------------------------------------------------------- other constraints
def test_sum_constraint_matches_enumeration():
    L, K = 3, 5
    lp = random_log_probs(B=3, L=L, K=K)
    paths = all_paths(L, K)
    scores = path_scores(lp, paths)
    for target in [0, 1, 5, 12]:
        expected = torch.logsumexp(scores[:, paths.sum(-1) == target], dim=-1)
        assert torch.allclose(latent.log_prob_sum_equals(lp, torch.full((3,), target)), expected)
    assert_finite_grad(lambda x: latent.log_prob_sum_equals(x, torch.tensor([0, 6, 12])), lp)


@pytest.mark.parametrize("L,K", [(1, 4), (2, 3), (3, 5), (4, 4)])
def test_nondecreasing_matches_enumeration(L, K):
    lp = random_log_probs(L=L, K=K)
    expected = brute_log_prob(lp, lambda p: (p[:, 1:] >= p[:, :-1]).all(-1))
    assert torch.allclose(latent.log_marginal_nondecreasing(lp), expected)
    assert_finite_grad(latent.log_marginal_nondecreasing, lp)


@pytest.mark.parametrize("L,K,label", [(1, 4, 2), (3, 5, 0), (3, 5, 4), (4, 10, 7)])
def test_contains_matches_enumeration(L, K, label):
    lp = random_log_probs(L=L, K=K)
    expected = brute_log_prob(lp, lambda p: (p == label).any(-1))
    assert torch.allclose(latent.log_prob_contains(lp, label), expected)
    assert_finite_grad(lambda x: latent.log_prob_contains(x, label), lp)


@pytest.mark.parametrize("L,K,label", [(3, 4, 1), (4, 10, 7), (2, 3, 0)])
def test_count_equals_matches_enumeration(L, K, label):
    lp = random_log_probs(B=L + 1, L=L, K=K)
    counts = torch.arange(L + 1)  # batch row b asks for exactly b hits
    paths = all_paths(L, K)
    scores = path_scores(lp, paths)
    hits = (paths == label).sum(-1)
    expected = torch.stack([torch.logsumexp(scores[b, hits == b], -1) for b in range(L + 1)])
    assert torch.allclose(latent.log_prob_count_equals(lp, label, counts), expected)
    assert_finite_grad(lambda x: latent.log_prob_count_equals(x, label, counts), lp)


def test_count_equals_is_a_distribution():
    lp = random_log_probs(B=1, L=5, K=10)
    total = torch.logsumexp(
        torch.stack([latent.log_prob_count_equals(lp, 7, torch.tensor([c])) for c in range(6)]), 0)
    assert torch.allclose(total, torch.zeros(1, dtype=torch.float64))


@pytest.mark.parametrize("L,K", [(1, 3), (2, 2), (3, 5), (5, 4)])
def test_adjacent_differ_by_one_matches_enumeration(L, K):
    lp = random_log_probs(L=L, K=K)
    expected = brute_log_prob(lp, lambda p: ((p[:, 1:] - p[:, :-1]).abs() == 1).all(-1))
    assert torch.allclose(latent.log_marginal_adjacent_differ_by_one(lp), expected)
    assert_finite_grad(latent.log_marginal_adjacent_differ_by_one, lp)


@pytest.mark.parametrize("K,labels", [(4, [2]), (5, [0, 3]), (6, [1, 4, 5]), (10, [7, 0, 2, 9])])
def test_permutation_matches_enumeration(K, labels):
    lp = random_log_probs(L=len(labels), K=K)
    perms = torch.tensor(list(itertools.permutations(labels)))
    expected = torch.logsumexp(path_scores(lp, perms), dim=-1)
    assert torch.allclose(latent.log_prob_permutation(lp, labels), expected)
    assert_finite_grad(lambda x: latent.log_prob_permutation(x, labels), lp)


# ---------------------------------------------------------------- HMM and CTC
def random_hmm(S, seed=1):
    g = torch.Generator().manual_seed(seed)
    trans = F.log_softmax(torch.randn(S, S, generator=g, dtype=torch.float64), -1)
    init = F.log_softmax(torch.randn(S, generator=g, dtype=torch.float64), -1)
    return trans, init


@pytest.mark.parametrize("L,S", [(1, 3), (3, 4), (5, 3)])
def test_hmm_matches_enumeration(L, S):
    lp = random_log_probs(L=L, K=S)
    trans, init = random_hmm(S)
    paths = all_paths(L, S)
    scores = path_scores(lp, paths) + init[paths[:, 0]] + trans[paths[:, :-1], paths[:, 1:]].sum(-1)
    assert torch.allclose(latent.hmm_log_likelihood(lp, trans, init), torch.logsumexp(scores, dim=-1))


def test_hmm_with_upper_triangular_transitions_is_increasing_constraint():
    L, K = 3, 6
    lp = random_log_probs(L=L, K=K)
    upper = torch.ones(K, K, dtype=torch.bool).triu(1)
    trans = torch.zeros(K, K, dtype=torch.float64).masked_fill(~upper, -torch.inf)
    got = latent.hmm_log_likelihood(lp, trans, torch.zeros(K, dtype=torch.float64))
    assert torch.allclose(got, latent.log_marginal_increasing(lp))


def ctc_collapse(seq, blank=0):
    out, prev = [], None
    for s in seq:
        if s != prev and s != blank:
            out.append(s)
        prev = s
    return tuple(out)


@pytest.mark.parametrize("T,K,target", [(1, 3, [2]), (4, 3, [1, 2]), (5, 3, [1, 1]), (5, 4, [3, 1, 3])])
def test_ctc_matches_enumeration(T, K, target):
    lp = random_log_probs(B=2, L=T, K=K)
    paths = all_paths(T, K)
    keep = torch.tensor([ctc_collapse(p.tolist()) == tuple(target) for p in paths])
    expected = torch.logsumexp(path_scores(lp, paths[keep]), dim=-1)
    assert torch.allclose(latent.ctc_log_likelihood(lp, torch.tensor([target, target])), expected)


def test_ctc_matches_torch_and_has_finite_grad():
    B, T, U = 4, 12, 4
    lp = random_log_probs(B=B, L=T, K=6)
    targets = torch.tensor([[1, 2, 3, 4], [5, 5, 5, 1], [2, 2, 1, 1], [3, 1, 3, 1]])
    expected = -F.ctc_loss(lp.transpose(0, 1), targets, torch.full((B,), T), torch.full((B,), U),
                           blank=0, reduction="none")
    assert torch.allclose(latent.ctc_log_likelihood(lp, targets), expected)
    assert_finite_grad(lambda x: latent.ctc_log_likelihood(x, targets), lp)


# ---------------------------------------------------------------- beam approximation
def test_topk_log_marginal_exact_and_lower_bound():
    lp = random_log_probs(B=5, L=3, K=6)
    exact = latent.log_marginal_increasing(lp)
    assert torch.allclose(latent.topk_log_marginal(lp, increasing, 6), exact)
    assert (latent.topk_log_marginal(lp, increasing, 3) <= exact + 1e-9).all()
    never = latent.topk_log_marginal(lp, lambda z: torch.zeros(z.shape[:2], dtype=torch.bool), 2)
    assert torch.isfinite(never).all() and (never < -1e20).all()


def test_topk_log_marginal_large_k():
    torch.manual_seed(0)
    logits = torch.randn(64, 3, 1000, dtype=torch.float64)
    logits[:, 0, 100] += 16
    logits[:, 1, 400] += 16
    logits[:, 2, 900] += 16  # confident and increasing
    lp = F.log_softmax(logits, -1)
    approx = latent.topk_log_marginal(lp, increasing, 5)
    assert approx.shape == (64,)
    assert torch.allclose(approx, latent.log_marginal_increasing(lp), atol=0.01)
