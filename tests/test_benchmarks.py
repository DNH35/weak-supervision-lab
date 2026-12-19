"""End-to-end benchmark checks: each method sees only observed data and is scored on fresh data.

Image benchmarks run on two sources:

* ``synthetic``: seven-segment digits, offline (always);
* ``mnist``: only with ``--mnist``. Training data comes from the MNIST TRAIN split and scoring
  uses the TEST split. Bars are lower where real handwriting is harder; each sits below a
  measured reference run.

Beyond accuracy, the checks guard against what a low training loss can hide: collapse onto a few
classes, hedged near-uniform predictions, and merged classes. Renamings are forgiven exactly when
the data cannot rule them out, and never otherwise.
"""

import math

import pytest
import torch

from weaksup.benchmarks import run
from weaksup.losses import gaussian_nll
from weaksup.methods import fit_heteroscedastic


def report(name, metrics):
    shown = (f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in metrics.items())
    print(f"\n[{name}] " + "  ".join(shown))


def assert_not_degenerate(m, max_share=0.2, min_confidence=None):
    assert m["dead_classes"] == 0, f"{m['dead_classes']} class(es) are (almost) never predicted"
    assert m["max_share"] < max_share, f"one class takes {m['max_share']:.0%} of predictions"
    if min_confidence is not None:
        assert m["mean_confidence"] > min_confidence, f"hedging: mean confidence {m['mean_confidence']:.2f}"
    assert not m["merged"], f"true classes merged into one prediction: {m['merged']}"


def assert_names_identified(m, tolerance=0.02):
    """When the data pins down the class names, the best renaming must not beat the raw labels."""
    assert m["accuracy"] > m["matched_accuracy"] - tolerance


# ---------------------------------------------------------------- tabular and simulated benchmarks
@pytest.mark.slow
def test_censored_fills():
    m = run("censored_fills")
    report("censored_fills", m)
    assert m["median_abs_log_error"] < 0.2


@pytest.mark.slow
def test_preferences():
    m = run("preferences")
    report("preferences", m)
    assert m["spearman"] > 0.95 and m["win_probability_error"] < 0.08


def test_model_comparison_interval_coverage():
    m = run("model_comparison")
    report("model_comparison", m)
    assert m["false_positive_seed_regime"] <= 0.09 and m["false_positive_test_regime"] <= 0.09
    assert m["power_at_gain_0.05"] >= 0.75
    assert not (math.isfinite(m["one_seed_interval_low"]) and math.isfinite(m["one_seed_interval_high"]))


@pytest.mark.slow
def test_heteroscedastic_regression_is_calibrated_in_quiet_and_noisy_regions():
    g = torch.Generator().manual_seed(0)

    def sample(n):
        x = torch.rand(n, 1, generator=g) * 6 - 3
        scale = 0.05 + 0.5 * x.squeeze(-1).abs()
        return x, torch.sin(1.5 * x.squeeze(-1)) * 2 + scale * torch.randn(n, generator=g), scale

    x, y, _ = sample(3000)
    net = fit_heteroscedastic(x, y)
    xt, yt, scale = sample(4000)
    with torch.no_grad():
        mean, log_var = net(xt)
    nll = gaussian_nll(mean, log_var, yt).item()
    constant = gaussian_nll(mean, ((yt - mean) ** 2).mean().log().expand(4000), yt).item()
    assert nll < constant - 0.3
    inside = (yt - mean).abs() < 1.2816 * (0.5 * log_var).exp()  # 80% central interval
    for region in (scale < 0.3, scale > 1.0):
        assert 0.72 < inside[region].float().mean().item() < 0.88


# ---------------------------------------------------------------- image benchmarks (slow)
@pytest.mark.slow
def test_increasing_sequences(source):
    m = run("increasing_sequences", source)
    report("increasing_sequences", m)
    assert_not_degenerate(m)
    assert_names_identified(m)  # the order identifies every name
    assert m["accuracy"] > {"synthetic": 0.9, "mnist": 0.85}[source]


@pytest.mark.slow
def test_max_of_triples(source):
    m = run("max_of_triples", source)
    report("max_of_triples", m)
    assert_not_degenerate(m)  # merging 0, 1, 2 costs only the triple {0, 1, 2}
    bar = {"synthetic": 0.95, "mnist": 0.93}[source]
    assert m["accuracy_on_3_to_9"] > bar, "digits 3..9 are identifiable: no renaming of them is forgiven"
    assert m["separation_of_0_1_2"] > 0.9, "0, 1 and 2 must remain three separate classes"
    assert m["accuracy_up_to_symmetry"] > bar


@pytest.mark.slow
def test_same_different(source):
    m = run("same_different", source)
    report("same_different", m)
    assert_not_degenerate(m, min_confidence=0.8)  # uniform predictions match the 10% base rate
    assert_names_identified(m)  # the anchors must name the clusters
    assert m["accuracy"] > {"synthetic": 0.90, "mnist": 0.88}[source]


@pytest.mark.slow
def test_bag_totals(source):
    m = run("bag_totals", source)
    report("bag_totals", m)
    assert_not_degenerate(m, min_confidence=0.8)  # soft predictions can match the expected total
    assert_names_identified(m)
    assert m["accuracy"] > 0.90


@pytest.mark.slow
def test_noisy_labels(source):
    m = run("noisy_labels", source)
    report("noisy_labels", m)
    assert_not_degenerate(m)  # learning the channel's majority (T = I) merges 7 into 1 and 5 into 6
    assert m["seven_called_1"] < 0.15 and m["five_called_6"] < 0.15
    assert m["acc_on_7"] > 0.7 and m["acc_on_5"] > 0.7
    assert m["accuracy"] > {"synthetic": 0.92, "mnist": 0.90}[source]


@pytest.mark.slow
def test_representations(source):
    m = run("representations", source)
    report("representations", m)
    assert m["digit_dead_classes"] == 0 and m["digit_max_share"] < 0.25
    assert m["position_dead_classes"] == 0 and m["position_max_share"] < 0.45  # 5 classes
    # measured: synthetic 0.853 / 0.831
    digit_bar, position_bar = {"synthetic": (0.80, 0.75), "mnist": (0.55, 0.33)}[source]
    assert m["digit_accuracy"] > digit_bar and m["position_accuracy"] > position_bar


@pytest.mark.slow
def test_placement_shift(source):
    m = run("placement_shift", source)
    report("placement_shift", m)
    assert_not_degenerate(m)
    assert m["accuracy"] > {"synthetic": 0.95, "mnist": 0.85}[source]


@pytest.mark.slow
def test_label_shift(source):
    m = run("label_shift", source)
    report("label_shift", m)
    assert m["prior_min"] >= 0 and abs(m["prior_sum"] - 1) < 1e-4
    assert m["deploy_accuracy"] > {"synthetic": 0.76, "mnist": 0.75}[source]
    assert m["prior_l1_error"] < 0.2


@pytest.mark.slow
def test_rare_events(source):
    m = run("rare_events", source)
    report("rare_events", m)
    assert m["flagged"] > 0, "flags nothing: the 98%-accurate 'always negative' classifier"
    assert m["cost_per_1000"] < 100 and m["log_loss"] < 0.045


@pytest.mark.slow
def test_pipeline(source):
    m = run("pipeline", source)
    report("pipeline", m)
    assert m["deterministic"]
    assert abs(m["reported_val_accuracy"] - m["independent_val_accuracy"]) < 1e-6
    assert m["fresh_accuracy"] > {"synthetic": 0.96, "mnist": 0.94}[source]
