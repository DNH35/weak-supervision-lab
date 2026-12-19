"""Self-supervised representations: what an objective keeps decides what it is good for.

Contrastive learning with shift and noise augmentations is trained to be *invariant* to
position, so it keeps identity and discards position. Reconstruction must redraw every pixel,
so it keeps position (and noise). With a linear probe on 50 labels, synthetic digits measured
roughly digit 81% / position 26% for contrastive features and digit 55% / position 85% for an
autoencoder, so each downstream task gets the representation that kept its information.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from weaksup.modules import small_cnn
from weaksup.training import augment_digits, fit_supervised, kmeans, predict_logits


def info_nce(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.2) -> torch.Tensor:
    """SimCLR's NT-Xent loss: each view must pick out its partner among the ``2n - 1`` other views."""
    n = z1.shape[0]
    z = F.normalize(torch.cat([z1, z2]), dim=1)
    sim = (z @ z.T / temperature).masked_fill(torch.eye(2 * n, dtype=torch.bool), -torch.inf)
    return F.cross_entropy(sim, torch.cat([torch.arange(n) + n, torch.arange(n)]))


def contrastive_encoder(images: torch.Tensor, epochs: int = 6, seed: int = 0, dim: int = 64,
                        max_shift: int = 3, noise: float = 0.3) -> nn.Module:
    """CNN encoder trained with :func:`info_nce` on two augmented views of each image."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    encoder = small_cnn(dim)
    optimizer = torch.optim.Adam(encoder.parameters(), lr=1e-3)
    for _ in range(epochs):
        for batch in torch.randperm(len(images), generator=g).split(256):
            x = images[batch]
            z1 = encoder(augment_digits(x, g, max_shift, noise))
            z2 = encoder(augment_digits(x, g, max_shift, noise))
            optimizer.zero_grad()
            info_nce(z1, z2).backward()
            optimizer.step()
    return encoder.eval()


def autoencoder_encoder(images: torch.Tensor, epochs: int = 6, seed: int = 0, dim: int = 32) -> nn.Module:
    """Encoder half of a convolutional autoencoder trained with pixel MSE."""
    torch.manual_seed(seed)
    encoder = nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(32 * 49, dim),
    )
    decoder = nn.Sequential(
        nn.Linear(dim, 32 * 49), nn.ReLU(), nn.Unflatten(1, (32, 7, 7)),
        nn.ConvTranspose2d(32, 16, 2, stride=2), nn.ReLU(), nn.ConvTranspose2d(16, 1, 2, stride=2),
    )
    optimizer = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=1e-3)
    for _ in range(epochs):
        for batch in torch.randperm(len(images)).split(128):
            optimizer.zero_grad()
            F.mse_loss(decoder(encoder(images[batch])), images[batch]).backward()
            optimizer.step()
    return encoder.eval()


class LinearProbe(nn.Module):
    """Frozen encoder + feature standardization + a linear head fitted on a few labels."""

    def __init__(self, encoder: nn.Module, z: torch.Tensor, y: torch.Tensor, k: int, steps: int = 500):
        super().__init__()
        self.encoder = encoder
        self.register_buffer("mean", z.mean(0))
        self.register_buffer("std", z.std(0) + 1e-6)
        self.head = nn.Linear(z.shape[1], k)
        optimizer = torch.optim.Adam(self.head.parameters(), lr=1e-2, weight_decay=1e-3)
        for _ in range(steps):
            optimizer.zero_grad()
            F.cross_entropy(self.head((z - self.mean) / self.std), y).backward()
            optimizer.step()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head((self.encoder(x) - self.mean) / self.std)


def train_representations(unlabeled_images: torch.Tensor, labeled_images: torch.Tensor,
                          digit_labels: torch.Tensor, position_labels: torch.Tensor,
                          n_clusters: int = 20) -> tuple[nn.Module, nn.Module]:
    """Digit and vertical-position classifiers from a large unlabeled pool and a handful of labels.

    *Digits*: the few labels should only *name* the structure the unlabeled data reveals.
    Contrastive features -> k-means with more clusters than classes (handwriting styles split a
    digit into several clusters) -> each cluster takes the label whose labeled examples sit closest
    -> pseudo-label the pool -> train a CNN, which smooths border mistakes.

    *Position*: autoencoder features, which kept position, plus a linear probe.

    Returns ``(digit_model, position_model)`` mapping images to 10 and 5 logits.
    """
    contrastive = contrastive_encoder(unlabeled_images, epochs=6)
    z_unl = F.normalize(predict_logits(contrastive, unlabeled_images), dim=1)
    z_lab = F.normalize(predict_logits(contrastive, labeled_images), dim=1)
    centroids, assign = kmeans(z_unl, n_clusters, restarts=10)
    distance = torch.cdist(centroids, z_lab)  # (cluster, labeled image)
    label_of_cluster = torch.stack([distance[:, digit_labels == k].mean(1) for k in range(10)], 1).argmin(1)
    torch.manual_seed(0)
    digit_model = fit_supervised(
        small_cnn(), torch.cat([unlabeled_images, labeled_images]),
        torch.cat([label_of_cluster[assign], digit_labels]), epochs=5,
        augment=lambda b: augment_digits(b, noise=0.0, max_shift=2),
    )
    autoencoder = autoencoder_encoder(unlabeled_images, epochs=6)
    position_model = LinearProbe(autoencoder, predict_logits(autoencoder, labeled_images), position_labels, 5)
    return digit_model, position_model.eval()
