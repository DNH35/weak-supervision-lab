"""Predict the median fill time of limit orders when many of them are cancelled first.

Fits the same Weibull model three ways and scores the predicted medians against the simulator:

* drop the cancelled orders;
* treat each cancel time as if it were a fill time;
* the censored likelihood (density for fills, survival function for cancels).

    python examples/censored_fills.py
"""

import torch

from weaksup.benchmarks import tasks
from weaksup.methods import fit_censored_weibull


def main() -> None:
    data = tasks.observed(tasks.censored_fills())
    x, t, filled = data["features"], data["time"], data["filled"]
    x_test = torch.randn(3000, 5, generator=torch.Generator().manual_seed(7))
    log_truth = tasks.true_median_fill_time(x_test).log()

    fits = {
        "drop cancelled orders": fit_censored_weibull(x[filled], t[filled], filled[filled]),
        "cancel time as fill time": fit_censored_weibull(x, t, torch.ones_like(filled)),
        "censored likelihood": fit_censored_weibull(x, t, filled),
    }
    print(f"{filled.float().mean().item():.0%} of {len(t)} orders filled")
    print(f"{'approach':<28}{'mean |log error|':>18}{'median bias':>14}")
    for name, median in fits.items():
        error = median(x_test).log() - log_truth
        print(f"{name:<28}{error.abs().mean().item():>18.3f}{error.mean().exp().item():>13.2f}x")


if __name__ == "__main__":
    main()
