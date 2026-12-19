# weak-supervision-lab

[![CI](https://github.com/DNH35/weak-supervision-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/DNH35/weak-supervision-lab/actions/workflows/ci.yml)

**Learning from weak, aggregate and indirect supervision in PyTorch.**

Real labels are often missing, aggregated, noisy, or collected under a different distribution
than the one you deploy on. `weaksup` is a small library plus a benchmark suite for those
settings. Each method starts from the same question: *what is actually observed, and what is its
exact likelihood?* The answer is then checked for two things a low training loss can hide:

- **Identifiability.** Which relabelings can the data never rule out? The evaluator forgives
  exactly those and nothing else.
- **Degenerate optima.** Collapse onto a few classes, hedged near-uniform predictions that
  satisfy a weak objective on average, or two classes merged into one.

What's inside:

- **Exact latent-label likelihoods** (`weaksup.latent`): vectorized dynamic programs for "the
  labels are increasing / sum to *t* / contain a 7 / are a permutation of …", HMM forward, CTC,
  Viterbi, and posterior marginals obtained by backprop. Every one is tested against brute-force
  enumeration.
- **Weak-label losses** (`weaksup.losses`): multiple-instance noisy-OR, Gaussian bag sums, label
  proportions, Plackett–Luce rankings, forward-corrected noisy labels, non-negative PU risk,
  heteroscedastic / β-NLL, mixture density, CRPS. All stay numerically stable at extreme logits.
- **Methods and a benchmark suite** (`weaksup.methods`, `weaksup.benchmarks`): 13 seeded
  simulators with ground truth, end-to-end methods, and evaluators. Image tasks run offline on
  synthetic digits or on real MNIST (downloaded on demand).
- **Diagnostics** (`weaksup.diagnostics`): label-free collapse/hedging reports, Hungarian-matched
  accuracy, merge detection, and position-marginal checks for ordered sequences.
- Gumbel-softmax and REINFORCE estimators, EM vs. hard EM vs. gradient ascent for Gaussian
  mixtures, and architectures that are symmetric by construction (DeepSets, set attention,
  monotone MLP, mirror-symmetric board networks).

## Results

Measured with `python -m weaksup.benchmarks all` (synthetic digits) and
`python -m weaksup.benchmarks all --source mnist` (trained on the MNIST train split, scored on the
test split) on a laptop CPU, default seeds. The method never sees ground truth; "Naive" is the
obvious alternative on the same data and network (from the [examples](#examples)).

| Task | What is observed | Technique | Metric | Synthetic | MNIST | Naive (synthetic) |
|---|---|---|---|---|---|---|
| `increasing_sequences` | unlabeled triples, digits known to be increasing | exact marginal via prefix-sum DP, balance term, NLL-selected restarts | digit accuracy | 0.999 | 0.951 | |
| `max_of_triples` | only the max of 3 distinct digits | marginal over valid triples; eval forgives exactly the permutations of {0,1,2} | accuracy up to symmetry / on 3–9 | 1.000 / 1.000 | 0.957 / 0.953 | |
| `same_different` | same/different flags on random pairs + 1 label per class | latent-class pair likelihood + entropy penalty, Hungarian naming | digit accuracy | 0.978 | 0.902 | |
| `bag_totals` | only the sum of each bag of 4 digits | convolution DP (`log_prob_sum_equals`) | digit accuracy | 0.999 | 0.973 | 0.211 (MSE on expected total) |
| `noisy_labels` | labels through an unknown channel (7→"1" 60%, 5→"6" 55%) | out-of-fold clustering, Hungarian-named `T`, forward correction | clean accuracy | 1.000 | 0.960 | 0.812 (CE; merges 7→1, 5→6) |
| `representations` | 5,000 unlabeled + 50 labeled images, two targets | contrastive features for digit, autoencoder for position | digit / position accuracy | 0.853 / 0.831 | 0.632 / 0.378 | |
| `placement_shift` | digits always top-left in training, anywhere at test | global-max-pool FCN + placement augmentation | accuracy | 1.000 | 0.888 | |
| `label_shift` | unlabeled deployment set with a different class prior | BBSE prior estimate + temperature scaling + reweighting | accuracy / prior L1 error | 0.785 / 0.117 | 0.769 / 0.117 | 0.626 (unadjusted) |
| `censored_fills` | fill time or cancel time (28% censored) | Weibull censored likelihood, MLP scale, early stopping | mean \|log error\| of median | 0.166 | | 0.364 (drop) / 0.329 (impute) |
| `preferences` | pairwise outcomes from matchmaking | feature-based Bradley–Terry | Spearman / win-prob MAE | 0.972 / 0.057 | | |
| `rare_events` | 2% positives, a miss costs 20 false alarms | true-prior training + Platt scaling + Bayes threshold | cost per 1,000 / log loss | 70.6 / 0.032 | 42.0 / 0.021 | 393 (flag nothing) |
| `model_comparison` | per-example losses of 2 models × 5 seeds | seed + test-set variance, Welch–Satterthwaite t | false-positive rate (2 regimes) / power | 0.043, 0.067 / 0.907 | | |
| `pipeline` | uint8 digits through train/serve | one shared preprocessing path, eval mode, ordered loader | fresh accuracy | 0.979 | 0.959 | |

Every image benchmark also passes the degeneracy checks: no dead classes, no merged classes, and
no 10-way classifier sends more than 17% of balanced test images to any one class.

## Install

```bash
git clone https://github.com/DNH35/weak-supervision-lab.git
cd weak-supervision-lab
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or your CUDA build
pip install -e ".[dev]"
```

Requires Python ≥ 3.10, PyTorch ≥ 2.0, NumPy and SciPy. Everything runs on a laptop CPU.

## Quickstart

Train a digit classifier when only the **sum** of each bag of four digits is labeled. The loss is
the exact log-probability of the observed total, a convolution of the per-image distributions
computed by `log_prob_sum_equals`:

```python
import torch
import torch.nn.functional as F

from weaksup.benchmarks import tasks
from weaksup.latent import log_prob_sum_equals
from weaksup.losses import balance_penalty
from weaksup.modules import small_cnn

data = tasks.observed(tasks.bag_totals(n_bags=2500, bag_size=4))  # images (B, 4, 1, 28, 28), total (B,)
model = small_cnn()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(12):
    for batch in torch.randperm(len(data["total"])).split(64):
        log_probs = F.log_softmax(model(data["images"][batch].flatten(0, 1)), -1).view(-1, 4, 10)
        loss = -log_prob_sum_equals(log_probs, data["total"][batch]).mean() + balance_penalty(log_probs)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

The same pattern works for any constraint in `weaksup.latent`:

```python
from weaksup.latent import log_marginal_increasing, log_prob_contains, posterior_marginals_increasing

log_marginal_increasing(log_probs)        # log P(z_1 < z_2 < ... < z_L), O(B L K)
log_prob_contains(log_probs, label=7)     # log P(at least one 7)
posterior_marginals_increasing(log_probs) # P(z_t = k | increasing), via autograd
```

Run any benchmark end to end (method sees only observed data, scored against ground truth):

```bash
python -m weaksup.benchmarks --list
python -m weaksup.benchmarks bag_totals noisy_labels
python -m weaksup.benchmarks all --source mnist     # downloads MNIST (~11 MB) to ~/.cache/weaksup
```

## Examples

Each script compares a naive approach with the principled one on the same data:

| Script | Question |
|---|---|
| [`examples/bag_totals.py`](examples/bag_totals.py) | Exact sum likelihood vs. MSE on the expected total |
| [`examples/noisy_labels.py`](examples/noisy_labels.py) | Cross-entropy on noisy labels vs. clustering + forward correction |
| [`examples/label_shift.py`](examples/label_shift.py) | Unadjusted classifier vs. BBSE prior estimation + reweighting |
| [`examples/censored_fills.py`](examples/censored_fills.py) | Dropping / imputing censored orders vs. the censored likelihood |

```bash
python examples/censored_fills.py
python examples/noisy_labels.py --source mnist
```

Output of `python examples/noisy_labels.py` and `python examples/bag_totals.py`:

```
method                              accuracy   7 -> 1   5 -> 6  merged classes
cross-entropy on noisy labels          0.812     1.00     0.92  [(1, [1, 7]), (6, [5, 6])]
cluster + forward correction           1.000     0.00     0.00  []

objective                     accuracy   matched  confidence
MSE on expected total            0.211     0.214       0.542
exact likelihood (DP)            0.999     1.000       0.998
```

## Tests

```bash
pytest -m "not slow"     # unit tests + fast benchmarks, about 20 seconds on a laptop CPU (what CI runs)
pytest                   # everything, including end-to-end CNN benchmarks on synthetic digits (about 15 minutes)
pytest --mnist -m slow   # also run the image benchmarks on real MNIST
```

Every dynamic program is verified against brute-force enumeration (values and finite
gradients), and every loss against its textbook definition or a Monte Carlo estimate.

## Project structure

```
src/weaksup/
├── latent.py          # DPs over structured latent labels (increasing, sum, count, contains, HMM, CTC, beam)
├── losses.py          # MIL, LLP, PU, forward correction, bag sums, Plackett-Luce, NLL / MDN / CRPS
├── estimators.py      # Gumbel-softmax (straight-through), REINFORCE with leave-one-out baseline
├── mixtures.py        # Gaussian mixtures: soft EM, hard EM, gradient ascent
├── modules.py         # DeepSets, set attention, monotone MLP, mirror symmetry, small CNN
├── diagnostics.py     # collapse / hedging / merge checks, matched accuracy, label-free reports
├── training.py        # fit_supervised, augmentation, k-means, batched inference
├── pipeline.py        # train/serve digit pipeline with consistent preprocessing
├── data/              # synthetic seven-segment digits, on-demand MNIST
├── methods/           # end-to-end methods, one per benchmark task
└── benchmarks/        # seeded simulators (tasks.py), evaluators, CLI
tests/                 # unit tests + benchmark tests (slow ones marked @pytest.mark.slow)
examples/              # runnable comparisons of naive vs. principled objectives
```

## License

MIT. See [LICENSE](LICENSE).
