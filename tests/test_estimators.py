import torch
import torch.nn.functional as F

from weaksup.estimators import gumbel_softmax, reinforce_loss


def test_gumbel_softmax_samples_and_straight_through_gradient():
    logits = torch.tensor([1.0, 0.0, -1.0, 2.0])
    draws = gumbel_softmax(logits.expand(40000, 4), tau=0.5, hard=True, generator=torch.Generator().manual_seed(0))
    assert torch.equal(draws.sum(-1), torch.ones(40000)) and set(draws.unique().tolist()) <= {0.0, 1.0}
    assert torch.allclose(draws.mean(0), F.softmax(logits, -1), atol=0.01)
    weights = torch.tensor([0.3, -1.0, 2.0, 0.5])
    grads = []
    for hard in (True, False):
        x = logits.clone().requires_grad_()
        (gumbel_softmax(x, tau=0.7, hard=hard, generator=torch.Generator().manual_seed(3)) * weights).sum().backward()
        grads.append(x.grad)
    assert torch.allclose(grads[0], grads[1]) and grads[0].abs().sum() > 0
    soft = gumbel_softmax(logits.expand(2000, 4), tau=0.01, generator=torch.Generator().manual_seed(1))
    assert (soft.max(-1).values > 0.99).float().mean() > 0.95


def test_reinforce_is_unbiased_and_shift_invariant():
    logits = torch.tensor([[0.5, -0.3, 1.0, 0.0, -1.0]], dtype=torch.float64, requires_grad=True)
    rewards = torch.tensor([1.0, 3.0, -2.0, 0.5, 4.0], dtype=torch.float64)
    (exact,) = torch.autograd.grad(-(F.softmax(logits, -1) * rewards).sum(), logits)
    (estimate,) = torch.autograd.grad(
        reinforce_loss(logits, lambda a: rewards[a], 200000, generator=torch.Generator().manual_seed(0)), logits)
    assert torch.allclose(estimate, exact, atol=0.02)
    (g1,) = torch.autograd.grad(
        reinforce_loss(logits, lambda a: rewards[a], 8, torch.Generator().manual_seed(5)), logits)
    (g2,) = torch.autograd.grad(
        reinforce_loss(logits, lambda a: rewards[a] + 100, 8, torch.Generator().manual_seed(5)), logits)
    assert torch.allclose(g1, g2)  # a constant shift cancels exactly with the leave-one-out baseline


def test_reinforce_optimizes_a_non_differentiable_reward():
    logits = torch.zeros(1, 8, requires_grad=True)
    optimizer = torch.optim.Adam([logits], lr=0.1)
    generator = torch.Generator().manual_seed(0)
    for _ in range(300):
        optimizer.zero_grad()
        reinforce_loss(logits, lambda a: (a == 6).float(), 16, generator).backward()
        optimizer.step()
    assert F.softmax(logits, -1)[0, 6] > 0.9
