import pytest
import torch

from weaksup.benchmarks import BENCHMARKS, tasks
from weaksup.data import mnist
from weaksup.data.digits import render_digits


def test_render_digits_shapes_and_determinism():
    labels = torch.tensor([[0, 1, 2], [7, 8, 9]])
    a, shifts = render_digits(labels, torch.Generator().manual_seed(0), return_shifts=True)
    b = render_digits(labels, torch.Generator().manual_seed(0))
    assert a.shape == (2, 3, 1, 28, 28) and shifts.shape == (2, 3, 2)
    assert torch.equal(a, b) and shifts.abs().max() <= 2


def test_mnist_cache_dir_respects_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("WEAKSUP_CACHE", str(tmp_path))
    assert mnist.cache_dir() == tmp_path


@pytest.mark.parametrize("make", [
    tasks.increasing_sequences, tasks.max_of_triples, tasks.same_different_pairs, tasks.bag_totals,
    tasks.noisy_label_digits, tasks.label_shift, tasks.censored_fills, tasks.pairwise_preferences,
])
def test_observed_strips_ground_truth(make):
    data = make()
    assert any(k.startswith("truth_") for k in data)
    assert not any(k.startswith("truth_") for k in tasks.observed(data))


def test_task_semantics():
    d = tasks.increasing_sequences(n=50)
    assert (d["truth_digits"][:, 1:] > d["truth_digits"][:, :-1]).all()
    d = tasks.max_of_triples(n=50)
    assert torch.equal(d["max_digit"], d["truth_digits"].max(1).values)
    d = tasks.bag_totals(n_bags=50)
    assert torch.equal(d["total"], d["truth_digits"].sum(1))
    d = tasks.censored_fills(n=500)
    assert torch.equal(d["filled"], d["truth_fill_time"] <= d["time"])


def test_unknown_source_is_rejected():
    with pytest.raises(ValueError):
        tasks.bag_totals(n_bags=2, source="cifar")


def test_registry_lists_every_benchmark():
    assert {"bag_totals", "noisy_labels", "label_shift", "censored_fills"} <= set(BENCHMARKS)
