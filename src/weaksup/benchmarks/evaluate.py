"""Run a method on a simulated task and score it against the simulator's ground truth.

Methods only ever receive :func:`~weaksup.benchmarks.tasks.observed` data; ``truth_*`` keys and
fresh evaluation sets are used here only. Each ``evaluate_*`` function returns a flat dict of
metrics (plus the diagnostics that catch degenerate solutions).
"""

from __future__ import annotations

import itertools
import time
from collections.abc import Callable

import torch
import torch.nn.functional as F

from weaksup import diagnostics as dg
from weaksup import methods
from weaksup.benchmarks import tasks
from weaksup.pipeline import train_digit_classifier
from weaksup.training import predict_logits


def _digit_metrics(logits: torch.Tensor, y: torch.Tensor) -> dict:
    s = dg.summary(logits, y)
    return {k: s[k] for k in ("accuracy", "matched_accuracy", "mean_confidence", "max_share", "dead_classes", "merged")}


def evaluate_increasing_sequences(source: str = "synthetic") -> dict:
    data = tasks.increasing_sequences(source=source)
    model = methods.train_increasing_sequences(**tasks.observed(data))
    x, y = tasks.labeled_test_digits(source=source)
    return _digit_metrics(predict_logits(model, x), y)


def evaluate_max_of_triples(source: str = "synthetic") -> dict:
    """Accuracy forgives exactly the 6 permutations of {0, 1, 2}, which the data cannot rule out."""
    data = tasks.max_of_triples(source=source)
    model = methods.train_max_of_triples(**tasks.observed(data))
    x, y = tasks.labeled_test_digits(source=source)
    logits = predict_logits(model, x)
    pred = logits.argmax(1)
    best_acc, best_perm = 0.0, None
    for perm in itertools.permutations(range(3)):
        relabel = torch.tensor(list(perm) + list(range(3, 10)))
        acc = (relabel[pred] == y).float().mean().item()
        if acc > best_acc:
            best_acc, best_perm = acc, perm
    high = y >= 3
    out = _digit_metrics(logits, y)
    out.update(
        accuracy_up_to_symmetry=best_acc,
        chosen_permutation=best_perm,
        accuracy_on_3_to_9=(pred[high] == y[high]).float().mean().item(),
        separation_of_0_1_2=dg.matched_accuracy(pred, y, classes=[0, 1, 2])[0],
    )
    return out


def evaluate_same_different(source: str = "synthetic") -> dict:
    data = tasks.same_different_pairs(source=source)
    model = methods.train_same_different(**tasks.observed(data))
    x, y = tasks.labeled_test_digits(source=source)
    return _digit_metrics(predict_logits(model, x), y)


def evaluate_bag_totals(source: str = "synthetic") -> dict:
    data = tasks.bag_totals(source=source)
    model = methods.train_bag_totals(**tasks.observed(data))
    x, y = tasks.labeled_test_digits(source=source)
    return _digit_metrics(predict_logits(model, x), y)


def evaluate_noisy_labels(source: str = "synthetic") -> dict:
    data = tasks.noisy_label_digits(source=source)
    model = methods.train_noisy_labels(**tasks.observed(data))
    x, y = tasks.labeled_test_digits(source=source)
    logits = predict_logits(model, x)
    pred = logits.argmax(1)

    def rate(true: int, said: int) -> float:
        return (pred[y == true] == said).float().mean().item()

    out = _digit_metrics(logits, y)
    out.update(acc_on_7=rate(7, 7), seven_called_1=rate(7, 1), acc_on_5=rate(5, 5), five_called_6=rate(5, 6))
    return out


def evaluate_representations(source: str = "synthetic") -> dict:
    data = tasks.representation_tasks(source=source)
    digit_model, position_model = methods.train_representations(**tasks.observed(data))
    fresh = tasks.representation_tasks(n_unlabeled=2000, seed=999, source=source, split="test")
    x = fresh["unlabeled_images"]
    digit_logits, position_logits = predict_logits(digit_model, x), predict_logits(position_model, x)
    digit, position = dg.collapse_report(digit_logits), dg.collapse_report(position_logits)
    return {
        "digit_accuracy": (digit_logits.argmax(1) == fresh["truth_unlabeled_digits"]).float().mean().item(),
        "position_accuracy": (position_logits.argmax(1) == fresh["truth_unlabeled_positions"]).float().mean().item(),
        "digit_max_share": digit["max_share"], "digit_dead_classes": digit["dead_classes"],
        "position_max_share": position["max_share"], "position_dead_classes": position["dead_classes"],
    }


def evaluate_placement_shift(source: str = "synthetic") -> dict:
    data = tasks.placement_shift(source=source)
    model = methods.train_placement_invariant(**tasks.observed(data))
    return _digit_metrics(predict_logits(model, data["truth_test_images"]), data["truth_test_labels"])


def evaluate_label_shift(source: str = "synthetic") -> dict:
    data = tasks.label_shift(source=source)
    pred, prior = methods.adapt_to_label_shift(**tasks.observed(data))
    return {
        "deploy_accuracy": (pred == data["truth_deploy_labels"]).float().mean().item(),
        "prior_l1_error": (prior - tasks.SHIFT_PRIOR).abs().sum().item(),
        "prior_min": prior.min().item(),
        "prior_sum": prior.sum().item(),
    }


def evaluate_censored_fills(source: str = "synthetic") -> dict:
    data = tasks.censored_fills()
    median = methods.fit_censored_weibull(**tasks.observed(data))
    x = torch.randn(3000, 5, generator=torch.Generator().manual_seed(7))
    err = (median(x).log() - tasks.true_median_fill_time(x).log()).abs().mean().item()
    return {"median_abs_log_error": err}


def _spearman(a: torch.Tensor, b: torch.Tensor) -> float:
    ra, rb = a.argsort().argsort().float(), b.argsort().argsort().float()
    return torch.corrcoef(torch.stack([ra, rb]))[0, 1].item()


def evaluate_preferences(source: str = "synthetic") -> dict:
    data = tasks.pairwise_preferences()
    score = methods.fit_bradley_terry(**tasks.observed(data))
    g = torch.Generator().manual_seed(7)
    x = torch.randn(2000, 6, generator=g)
    u, s = tasks.preference_utility(x), score(x).reshape(-1)
    pairs = torch.randint(0, 2000, (5000, 2), generator=g)
    win_error = (torch.sigmoid(s[pairs[:, 0]] - s[pairs[:, 1]])
                 - torch.sigmoid(u[pairs[:, 0]] - u[pairs[:, 1]])).abs().mean().item()
    return {"spearman": _spearman(s, u), "win_probability_error": win_error}


def evaluate_rare_events(source: str = "synthetic") -> dict:
    data = tasks.rare_class(source=source)
    model, threshold = methods.train_rare_event_detector(**tasks.observed(data), miss_cost=tasks.RARE_MISS_COST)
    fresh = tasks.rare_class(seed=999, source=source, split="test")
    y = fresh["is_positive"]
    logits = predict_logits(model, fresh["images"]).reshape(-1)
    flagged = torch.sigmoid(logits) > threshold
    misses, false_alarms = (~flagged & y).sum().item(), (flagged & ~y).sum().item()
    return {
        "cost_per_1000": (tasks.RARE_MISS_COST * misses + false_alarms) / len(y) * 1000,
        "cost_flag_nothing_per_1000": tasks.RARE_MISS_COST * y.sum().item() / len(y) * 1000,
        "log_loss": F.binary_cross_entropy_with_logits(logits, y.float()).item(),
        "recall": (flagged & y).sum().item() / y.sum().item(),
        "flagged": int(flagged.sum()),
    }


def _excludes_zero(interval: tuple[float, float, float]) -> bool:
    _, low, high = interval
    return low > 0 or high < 0


def evaluate_model_comparison(source: str = "synthetic", n_studies: int = 300) -> dict:
    """Coverage of :func:`~weaksup.methods.compare_models` over many simulated studies."""
    def interval(**kw):
        d = tasks.model_comparison_runs(**kw)
        return methods.compare_models(d["loss_a"], d["loss_b"])

    false_seed = sum(_excludes_zero(interval(seed=k)) for k in range(n_studies)) / n_studies
    false_test = sum(_excludes_zero(interval(seed=5000 + k, seed_sd=0.0, heterogeneity=1.0))
                     for k in range(n_studies)) / n_studies
    power = sum(interval(true_gain=0.05, seed=1000 + k)[1] > 0 for k in range(n_studies)) / n_studies
    _, low, high = interval(n_seeds=1, true_gain=0.05)
    return {"false_positive_seed_regime": false_seed, "false_positive_test_regime": false_test,
            "power_at_gain_0.05": power, "one_seed_interval_low": low, "one_seed_interval_high": high}


def evaluate_pipeline(source: str = "synthetic") -> dict:
    data = tasks.pipeline_data(source=source)
    pipeline, reported = train_digit_classifier(**data)
    val_pred = pipeline.predict(data["val_images"])
    images, labels = tasks.digit_images_uint8(3000, seed=555, source=source, split="test")
    return {
        "reported_val_accuracy": reported,
        "independent_val_accuracy": (val_pred == torch.from_numpy(data["val_labels"])).float().mean().item(),
        "deterministic": bool(torch.equal(val_pred, pipeline.predict(data["val_images"]))),
        "fresh_accuracy": (pipeline.predict(images) == torch.from_numpy(labels)).float().mean().item(),
    }


BENCHMARKS: dict[str, Callable[..., dict]] = {
    "increasing_sequences": evaluate_increasing_sequences,
    "max_of_triples": evaluate_max_of_triples,
    "same_different": evaluate_same_different,
    "bag_totals": evaluate_bag_totals,
    "noisy_labels": evaluate_noisy_labels,
    "representations": evaluate_representations,
    "placement_shift": evaluate_placement_shift,
    "label_shift": evaluate_label_shift,
    "censored_fills": evaluate_censored_fills,
    "preferences": evaluate_preferences,
    "rare_events": evaluate_rare_events,
    "model_comparison": evaluate_model_comparison,
    "pipeline": evaluate_pipeline,
}
IMAGE_BENCHMARKS = {"increasing_sequences", "max_of_triples", "same_different", "bag_totals", "noisy_labels",
                    "representations", "placement_shift", "label_shift", "rare_events", "pipeline"}


def run(name: str, source: str = "synthetic") -> dict:
    """Evaluate one benchmark; adds ``seconds`` (wall time) to the returned metrics."""
    start = time.time()
    metrics = BENCHMARKS[name](source=source)
    metrics["seconds"] = time.time() - start
    return metrics
