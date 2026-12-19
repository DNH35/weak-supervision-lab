"""Adapt a classifier to a deployment set whose class frequencies changed, without labels.

Compares the unadjusted classifier with black-box shift estimation (BBSE) + prior reweighting.

    python examples/label_shift.py [--source mnist]
"""

import argparse

import torch

from weaksup.benchmarks import tasks
from weaksup.methods import adapt_to_label_shift
from weaksup.modules import small_cnn
from weaksup.training import fit_supervised, predict_logits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source", choices=["synthetic", "mnist"], default="synthetic")
    args = parser.parse_args()

    full = tasks.label_shift(source=args.source)
    data, y_deploy = tasks.observed(full), full["truth_deploy_labels"]

    torch.manual_seed(0)
    model = fit_supervised(small_cnn(), data["images"], data["labels"], epochs=6)
    unadjusted = predict_logits(model, data["deploy_images"]).argmax(1)
    pred, prior = adapt_to_label_shift(**data)

    print("true deployment prior:     ", [round(p, 2) for p in tasks.SHIFT_PRIOR.tolist()])
    print("estimated (BBSE) prior:    ", [round(p, 2) for p in prior.tolist()])
    print(f"prior L1 error:             {(prior - tasks.SHIFT_PRIOR).abs().sum().item():.3f}")
    print(f"unadjusted accuracy:        {(unadjusted == y_deploy).float().mean().item():.3f}")
    print(f"BBSE-reweighted accuracy:   {(pred == y_deploy).float().mean().item():.3f}")


if __name__ == "__main__":
    main()
