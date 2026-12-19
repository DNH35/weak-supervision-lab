import itertools
import math

import pytest
import torch
import torch.nn.functional as F

from weaksup import diagnostics as dg


def test_diagnostics_catch_degenerate_models():
    g = torch.Generator().manual_seed(0)
    y = torch.arange(10).repeat(100)
    good = 8.0 * F.one_hot(y, 10).float() + torch.randn(1000, 10, generator=g)

    constant = torch.zeros(1000, 10)
    constant[:, 3] = 5.0
    r = dg.collapse_report(constant)
    assert r["max_share"] == 1.0 and r["dead_classes"] == 9

    hedged = 0.3 * F.one_hot(y, 10).float()  # right argmax, but about 13% confident
    r = dg.collapse_report(hedged)
    assert r["max_share"] == pytest.approx(0.1) and r["mean_confidence"] < 0.15
    assert (hedged.argmax(1) == y).all()  # accuracy alone would call this perfect

    merge = good.clone()
    merge[y <= 2] = 8.0 * F.one_hot(torch.zeros(int((y <= 2).sum()), dtype=torch.long), 10).float()
    assert dg.merged_classes(merge.argmax(1), y) == [(0, [0, 1, 2])]
    assert dg.matched_accuracy(merge.argmax(1), y)[0] == pytest.approx(0.8)  # renaming cannot undo it

    perm = torch.tensor([1, 2, 0, 3, 4, 5, 6, 7, 8, 9])  # the model calls 0 "1", 1 "2", 2 "0"
    pred = good[:, perm.argsort()].argmax(1)
    assert (pred == y).float().mean().item() == pytest.approx(0.7)
    acc, mapping = dg.matched_accuracy(pred, y)
    assert acc == pytest.approx(1.0) and mapping[0] == 1 and mapping[1] == 2 and mapping[2] == 0
    assert dg.matched_accuracy(pred, y, classes=[3, 4, 5, 6, 7, 8, 9])[0] == pytest.approx(1.0)


def test_expected_position_marginals_match_counting():
    K, L = 7, 3
    table = torch.zeros(L, K, dtype=torch.float64)
    for combo in itertools.combinations(range(K), L):
        for t, k in enumerate(combo):
            table[t, k] += 1
    assert torch.allclose(dg.expected_position_marginals(K, L), table / math.comb(K, L))
    assert dg.expected_position_marginals(10, 3)[0, 8:].sum() == 0  # position 1 is never 8 or 9


def test_label_free_report_flags_swaps_and_dead_classes():
    g = torch.Generator().manual_seed(0)
    digits = torch.stack([torch.randperm(10, generator=g)[:3].sort().values for _ in range(5000)])
    perfect = F.log_softmax(F.one_hot(digits, 10).double() * 20, -1)
    good = dg.label_free_report(perfect)
    assert good["satisfied"] == 1.0 and good["marginal_kl"] < 0.01
    swap = torch.arange(10)
    swap[[4, 5]] = swap[[5, 4]]
    swapped = dg.label_free_report(perfect[..., swap])
    assert swapped["satisfied"] < 0.95 and swapped["marginal_kl"] > 0.02
    dead = perfect.clone()
    dead[..., 3] = -50  # class 3 is never predicted
    assert dg.label_free_report(F.log_softmax(dead, -1))["marginal_kl"] > good["marginal_kl"] + 0.05
