"""A minimal train/serve digit pipeline that keeps preprocessing consistent.

It exists as a reference for three silent bugs that let the training loss fall nicely while
validation accuracy sits near chance or drifts:

1. *order mismatch*: predicting through a shuffled ``DataLoader`` returns predictions in a
   different order than the labels;
2. *train/serve skew*: scaling pixels by 1/255 at prediction time but not in training (or vice
   versa), so the normalization statistics no longer match;
3. *train-mode inference*: dropout left on at evaluation, giving lower and non-deterministic
   predictions.

The fix is structural: one :meth:`DigitPipeline.preprocess` used by both training and serving,
an unshuffled loader for inference, and ``model.eval()`` inside :meth:`DigitPipeline.predict`.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


class DigitPipeline:
    """A trained model bundled with the preprocessing it was trained with."""

    def __init__(self, model: nn.Module, mean: float, std: float):
        self.model, self.mean, self.std = model, mean, std

    @staticmethod
    def to_unit_range(images: np.ndarray) -> torch.Tensor:
        """uint8 ``(M, 28, 28)`` -> float ``(M, 1, 28, 28)`` in [0, 1]."""
        return torch.from_numpy(images).float().unsqueeze(1) / 255.0

    def preprocess(self, images: np.ndarray) -> torch.Tensor:
        """Exactly the transformation applied in training."""
        return (self.to_unit_range(images) - self.mean) / self.std

    @torch.no_grad()
    def predict(self, images: np.ndarray) -> torch.Tensor:
        """Class predictions in input order, deterministic."""
        self.model.eval()
        x = self.preprocess(images)
        return torch.cat([self.model(xb).argmax(1) for (xb,) in DataLoader(TensorDataset(x), batch_size=256)])


def train_digit_classifier(train_images: np.ndarray, train_labels: np.ndarray, val_images: np.ndarray,
                           val_labels: np.ndarray, epochs: int = 4, seed: int = 0,
                           verbose: bool = False) -> tuple[DigitPipeline, float]:
    """Train a dropout CNN on uint8 digits and return ``(pipeline, validation accuracy)``."""
    torch.manual_seed(seed)
    x = DigitPipeline.to_unit_range(train_images)
    mean, std = x.mean().item(), x.std().item()
    x = (x - mean) / std
    y = torch.from_numpy(train_labels).long()
    model = nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Dropout(0.5), nn.Linear(32 * 49, 128), nn.ReLU(), nn.Dropout(0.5), nn.Linear(128, 10),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for xb, yb in DataLoader(TensorDataset(x, y), batch_size=128, shuffle=True):
            optimizer.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(xb)
        if verbose:
            print(f"epoch {epoch}: train loss {total / len(x):.3f}")
    pipeline = DigitPipeline(model, mean, std)
    val_accuracy = (pipeline.predict(val_images) == torch.from_numpy(val_labels)).float().mean().item()
    return pipeline, val_accuracy
