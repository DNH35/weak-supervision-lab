import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from weaksup.modules import DeepSetRegressor, MirrorSymmetric, MonotonicMLP, SetAttention, mirror_augment, small_cnn


def test_small_cnn_shape():
    assert small_cnn(7)(torch.zeros(3, 1, 28, 28)).shape == (3, 7)


def test_deep_set_invariances():
    torch.manual_seed(0)
    net = DeepSetRegressor(3).eval()
    x = torch.randn(5, 4, 3)
    mask = torch.ones(5, 4, dtype=torch.bool)
    out = net(x, mask)
    assert out.shape == (5,)
    assert torch.allclose(net(x[:, torch.randperm(4)], mask), out, atol=1e-5)
    padded = torch.cat([x, torch.randn(5, 3, 3) * 100], dim=1)
    padded_mask = torch.cat([mask, torch.zeros(5, 3, dtype=torch.bool)], dim=1)
    assert torch.allclose(net(padded, padded_mask), out, atol=1e-5)


def test_monotonic_for_any_parameters():
    for seed in range(5):
        torch.manual_seed(seed)
        net = MonotonicMLP(3)
        with torch.no_grad():
            for p in net.parameters():
                p.add_(torch.randn_like(p) * 5)
        x = torch.randn(256, 3, requires_grad=True)
        net(x).sum().backward()
        assert (x.grad >= 0).all()


def test_monotonic_fits_a_nonlinear_curve():
    torch.manual_seed(0)
    net = MonotonicMLP(1)
    x = torch.linspace(-2, 2, 200)[:, None]
    y = torch.tanh(4 * x.squeeze(-1))
    optimizer = torch.optim.Adam(net.parameters(), lr=0.03)
    for _ in range(800):
        optimizer.zero_grad()
        loss = F.mse_loss(net(x), y)
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.02


def test_set_attention_symmetries():
    torch.manual_seed(0)
    net = SetAttention(2).eval()
    x = torch.randn(4, 6, 2)
    mask = torch.ones(4, 6, dtype=torch.bool)
    mask[1, 4:] = False
    with torch.no_grad():
        out, encoded = net(x, mask), net.encode(x, mask)
        perm = torch.tensor([3, 0, 5, 1, 2, 4])
        assert torch.allclose(net.encode(x[:, perm], mask[:, perm]), encoded[:, perm], atol=1e-5)
        assert torch.allclose(net(x[:, perm], mask[:, perm]), out, atol=1e-5)
        junk = x.clone()
        junk[1, 4:] = 100 * torch.randn(2, 2)
        assert torch.allclose(net(junk, mask), out, atol=1e-5)
        padded = torch.cat([x, torch.randn(4, 3, 2)], 1)
        padded_mask = torch.cat([mask, torch.zeros(4, 3, dtype=torch.bool)], 1)
        assert torch.allclose(net(padded, padded_mask), out, atol=1e-5)


@pytest.mark.slow
def test_set_attention_learns_a_pairwise_set_function():
    torch.manual_seed(0)
    net = SetAttention(1, hidden=32)
    optimizer = torch.optim.Adam(net.parameters(), lr=3e-3)
    for _ in range(600):
        x = torch.rand(128, 8, 1) * 4
        target = (x.max(1).values - x.min(1).values).squeeze(-1)  # the spread of the set
        loss = F.mse_loss(net(x, torch.ones(128, 8, dtype=torch.bool)), target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.1


class Board(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Flatten(), nn.Linear(42, 32), nn.Tanh())
        self.value, self.policy = nn.Linear(32, 1), nn.Linear(32, 7)

    def forward(self, b):
        h = self.body(b)
        return self.value(h).squeeze(-1), self.policy(h)


def test_mirror_symmetry_for_any_weights_and_augmentation():
    torch.manual_seed(0)
    net = MirrorSymmetric(Board())
    boards = torch.randint(-1, 2, (16, 6, 7)).float()
    value, policy = net(boards)
    value_m, policy_m = net(boards.flip(-1))
    assert torch.allclose(value, value_m, atol=1e-6)
    assert torch.allclose(policy_m, policy.flip(-1), atol=1e-6)
    plain = Board()
    assert not torch.allclose(plain(boards)[0], plain(boards.flip(-1))[0])  # unwrapped: not symmetric
    b, v, p = mirror_augment(boards, value.detach(), F.softmax(policy.detach(), -1))
    assert b.shape == (32, 6, 7) and torch.equal(b[16:], boards.flip(-1)) and torch.equal(v[16:], v[:16])
    assert torch.allclose(p[16:], p[:16].flip(-1))
