"""Shared helpers: brute-force references for the dynamic programs."""

import torch
import torch.nn.functional as F


def random_log_probs(B=4, L=3, K=6, seed=0):
    torch.manual_seed(seed)
    return F.log_softmax(torch.randn(B, L, K, dtype=torch.float64) * 2, dim=-1)


def path_scores(lp, paths):
    """Log-score of every label sequence in paths (P, L) under each row of lp (B, L, K)."""
    return lp[:, torch.arange(lp.shape[1])[None, :], paths].sum(-1)


def assert_finite_grad(fn, lp):
    lp = lp.clone().requires_grad_()
    fn(lp).sum().backward()
    assert torch.isfinite(lp.grad).all() and lp.grad.abs().sum() > 0
