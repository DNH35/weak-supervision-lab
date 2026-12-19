"""Benchmark suite: seeded simulators (:mod:`.tasks`) and evaluators (:mod:`.evaluate`).

Command line::

    python -m weaksup.benchmarks --list
    python -m weaksup.benchmarks bag_totals noisy_labels
    python -m weaksup.benchmarks all --source mnist
"""

from weaksup.benchmarks.evaluate import BENCHMARKS, IMAGE_BENCHMARKS, run

__all__ = ["BENCHMARKS", "IMAGE_BENCHMARKS", "run"]
