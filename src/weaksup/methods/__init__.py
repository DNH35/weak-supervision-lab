"""End-to-end methods, one per benchmark task. Each takes only observed data."""

from weaksup.methods.comparison import compare_models
from weaksup.methods.imbalance import train_rare_event_detector
from weaksup.methods.latent_labels import (
    train_bag_totals,
    train_increasing_sequences,
    train_max_of_triples,
    train_same_different,
)
from weaksup.methods.noisy_labels import train_noisy_labels
from weaksup.methods.preferences import fit_bradley_terry
from weaksup.methods.regression import fit_heteroscedastic
from weaksup.methods.representations import train_representations
from weaksup.methods.shift import adapt_to_label_shift, train_placement_invariant
from weaksup.methods.survival import fit_censored_weibull

__all__ = [
    "adapt_to_label_shift",
    "compare_models",
    "fit_bradley_terry",
    "fit_censored_weibull",
    "fit_heteroscedastic",
    "train_bag_totals",
    "train_increasing_sequences",
    "train_max_of_triples",
    "train_noisy_labels",
    "train_placement_invariant",
    "train_rare_event_detector",
    "train_representations",
    "train_same_different",
]
