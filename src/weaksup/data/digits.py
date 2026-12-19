"""Offline synthetic digits: noisy, jittered seven-segment renderings.

They are a deterministic, download-free stand-in for MNIST with the same tensor contract
(``(..., 1, 28, 28)`` floats), so every benchmark and test runs offline and in seconds.
"""

from __future__ import annotations

import torch

_SEGMENTS = {  # top, top-left, top-right, middle, bottom-left, bottom-right, bottom
    0: "1110111", 1: "0010010", 2: "1011101", 3: "1011011", 4: "0111010",
    5: "1101011", 6: "1101111", 7: "1010010", 8: "1111111", 9: "1111011",
}


def _template(digit: int, size: int = 28) -> torch.Tensor:
    img = torch.zeros(size, size)
    left, right, top, middle, bottom, width = 8, 19, 5, 13, 22, 2
    boxes = [
        (top, top + width, left, right + width),
        (top, middle + width, left, left + width),
        (top, middle + width, right, right + width),
        (middle, middle + width, left, right + width),
        (middle, bottom + width, left, left + width),
        (middle, bottom + width, right, right + width),
        (bottom, bottom + width, left, right + width),
    ]
    for on, (y0, y1, x0, x1) in zip(_SEGMENTS[digit], boxes, strict=True):
        if on == "1":
            img[y0:y1, x0:x1] = 1.0
    return img


def render_digits(labels: torch.Tensor, generator: torch.Generator, noise: float = 0.25,
                  return_shifts: bool = False):
    """Render digit images for integer ``labels`` of any shape ``(...)``.

    Each image is circularly shifted by a random (row, col) offset in -2..2 and corrupted with
    Gaussian pixel noise of standard deviation ``noise``. Returns a float tensor
    ``(..., 1, 28, 28)``; with ``return_shifts=True`` also the offsets, shape ``(..., 2)``.
    """
    templates = torch.stack([_template(d) for d in range(10)])
    flat = labels.reshape(-1)
    imgs = templates[flat].clone()
    shifts = torch.randint(-2, 3, (flat.numel(), 2), generator=generator)
    grid = torch.arange(28)
    row = (grid[None, :] - shifts[:, 0, None]) % 28
    col = (grid[None, :] - shifts[:, 1, None]) % 28
    idx = torch.arange(flat.numel())[:, None, None]
    imgs = imgs[idx, row[:, :, None], col[:, None, :]]
    imgs = imgs + noise * torch.randn(imgs.shape, generator=generator)
    imgs = imgs.reshape(*labels.shape, 1, 28, 28)
    return (imgs, shifts.reshape(*labels.shape, 2)) if return_shifts else imgs
