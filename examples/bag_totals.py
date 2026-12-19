"""Learn to read single digits when only the SUM of each bag of four digits is labeled.

Compares two objectives on the same data and network:

* exact likelihood: -log P(total), the convolution of the per-image distributions
  (weaksup.latent.log_prob_sum_equals);
* moment matching: MSE between the predicted *expected* total and the observed total.

    python examples/bag_totals.py [--source mnist]
"""

import argparse

import torch
import torch.nn.functional as F

from weaksup.benchmarks import tasks
from weaksup.diagnostics import summary
from weaksup.methods import train_bag_totals
from weaksup.modules import small_cnn
from weaksup.training import predict_logits


def train_expected_total_mse(images: torch.Tensor, total: torch.Tensor, epochs: int = 12) -> torch.nn.Module:
    torch.manual_seed(0)
    n_bags, bag_size = images.shape[:2]
    model = small_cnn()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(epochs):
        for batch in torch.randperm(n_bags).split(64):
            probs = F.softmax(model(images[batch].reshape(-1, 1, 28, 28)), -1).reshape(-1, bag_size, 10)
            expected_total = (probs * torch.arange(10.0)).sum(-1).sum(-1)
            optimizer.zero_grad()
            F.mse_loss(expected_total, total[batch].float()).backward()
            optimizer.step()
    return model.eval()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source", choices=["synthetic", "mnist"], default="synthetic")
    args = parser.parse_args()

    data = tasks.observed(tasks.bag_totals(source=args.source))
    x_test, y_test = tasks.labeled_test_digits(source=args.source)
    print(f"{len(data['total'])} bags of {data['images'].shape[1]} images, labeled only by their total")
    print(f"{'objective':<28}{'accuracy':>10}{'matched':>10}{'confidence':>12}")
    objectives = [("MSE on expected total", train_expected_total_mse), ("exact likelihood (DP)", train_bag_totals)]
    for name, train in objectives:
        s = summary(predict_logits(train(data["images"], data["total"]), x_test), y_test)
        print(f"{name:<28}{s['accuracy']:>10.3f}{s['matched_accuracy']:>10.3f}{s['mean_confidence']:>12.3f}")


if __name__ == "__main__":
    main()
