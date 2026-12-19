"""Recover clean labels through an unknown noise channel where 7 is usually labeled 1 and
5 is usually labeled 6.

Plain cross-entropy learns the channel's majority (the non-identified T = I solution) and merges
7 into 1 and 5 into 6. The clusterability + column-dominance method recovers both classes.

    python examples/noisy_labels.py [--source mnist]
"""

import argparse

import torch

from weaksup.benchmarks import tasks
from weaksup.diagnostics import merged_classes
from weaksup.methods import train_noisy_labels
from weaksup.modules import small_cnn
from weaksup.training import augment_digits, fit_supervised, predict_logits


def train_on_noisy_labels(images: torch.Tensor, noisy_labels: torch.Tensor) -> torch.nn.Module:
    torch.manual_seed(0)
    return fit_supervised(small_cnn(), images, noisy_labels, epochs=8,
                          augment=lambda b: augment_digits(b, noise=0.0, max_shift=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source", choices=["synthetic", "mnist"], default="synthetic")
    args = parser.parse_args()

    data = tasks.observed(tasks.noisy_label_digits(source=args.source))
    x, y = tasks.labeled_test_digits(source=args.source)
    print(f"{'method':<34}{'accuracy':>10}{'7 -> 1':>9}{'5 -> 6':>9}  merged classes")
    for name, train in [("cross-entropy on noisy labels", train_on_noisy_labels),
                        ("cluster + forward correction", train_noisy_labels)]:
        pred = predict_logits(train(data["images"], data["noisy_labels"]), x).argmax(1)
        accuracy = (pred == y).float().mean().item()
        seven_as_one = (pred[y == 7] == 1).float().mean().item()
        five_as_six = (pred[y == 5] == 6).float().mean().item()
        print(f"{name:<34}{accuracy:>10.3f}{seven_as_one:>9.2f}{five_as_six:>9.2f}  {merged_classes(pred, y)}")


if __name__ == "__main__":
    main()
