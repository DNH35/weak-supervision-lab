"""weaksup: learning from weak, aggregate and indirect supervision in PyTorch.

Modules
-------
latent       exact marginal likelihoods over structured latent labels (DPs)
losses       weak-label losses (MIL, LLP, PU, noisy labels, bag sums, rankings) and scoring rules
estimators   Gumbel-softmax and REINFORCE for discrete latents
mixtures     Gaussian mixtures by soft EM, hard EM and gradient ascent
modules      architectures with built-in symmetries and constraints
diagnostics  label-free collapse checks and identifiability-aware evaluation
methods      end-to-end methods for each benchmark task
benchmarks   seeded simulators and evaluators (``python -m weaksup.benchmarks``)
"""

__version__ = "0.1.0"
