"""Real handwritten MNIST, downloaded on demand. No torchvision required.

The four IDX files (about 11 MB) are fetched once from a public mirror and cached as a single
compressed ``.npz`` in ``$WEAKSUP_CACHE`` (default ``~/.cache/weaksup``)::

    python -m weaksup.data.mnist      # download now and print class counts

Benchmarks draw training data from the 60k TRAIN split and score on the 10k TEST split, so
every reported number is on handwriting the model never saw.
"""

from __future__ import annotations

import gzip
import os
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_MIRRORS = [
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
]
_FILES = {
    "train_images": "train-images-idx3-ubyte.gz", "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz", "test_labels": "t10k-labels-idx1-ubyte.gz",
}
_memory: dict = {}


def cache_dir() -> Path:
    """Directory holding downloaded datasets: ``$WEAKSUP_CACHE`` or ``~/.cache/weaksup``."""
    return Path(os.environ.get("WEAKSUP_CACHE", Path.home() / ".cache" / "weaksup"))


def _parse_idx(raw: bytes) -> np.ndarray:
    ndim = raw[3]
    shape = tuple(int.from_bytes(raw[4 + 4 * i: 8 + 4 * i], "big") for i in range(ndim))
    return np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * ndim).reshape(shape)


def download() -> Path:
    """Download MNIST into the cache (once) and return the path of the cached ``.npz``."""
    target = cache_dir() / "mnist.npz"
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    arrays, errors = {}, []
    for key, name in _FILES.items():
        for mirror in _MIRRORS:
            try:
                with urllib.request.urlopen(mirror + name, timeout=60) as response:
                    arrays[key] = _parse_idx(gzip.decompress(response.read()))
                break
            except Exception as e:  # fall through to the next mirror
                errors.append(f"{mirror}{name}: {e}")
        else:
            raise RuntimeError("could not download MNIST:\n" + "\n".join(errors))
    if arrays["train_images"].shape != (60000, 28, 28) or arrays["test_images"].shape != (10000, 28, 28):
        raise RuntimeError("downloaded MNIST has unexpected shapes")
    np.savez_compressed(target, **arrays)
    return target


def available() -> bool:
    """True if MNIST is cached or can be downloaded now."""
    try:
        download()
        return True
    except Exception:
        return False


def load_uint8(split: str = "train") -> tuple[np.ndarray, np.ndarray]:
    """``(images uint8 (N, 28, 28), labels int64 (N,))`` for ``split`` in {'train', 'test'}."""
    if split not in _memory:
        with np.load(download()) as f:
            _memory[split] = (f[f"{split}_images"], f[f"{split}_labels"].astype(np.int64))
    return _memory[split]


def _by_class(split: str):
    key = ("by_class", split)
    if key not in _memory:
        images, labels = load_uint8(split)
        x = torch.from_numpy(images).float().div(255.0)[:, None]
        y = torch.from_numpy(labels)
        _memory[key] = (x, [torch.nonzero(y == d).squeeze(1) for d in range(10)])
    return _memory[key]


def mnist_digits(labels: torch.Tensor, generator: torch.Generator, noise: float = 0.0,
                 return_shifts: bool = False, split: str = "train"):
    """Same contract as :func:`weaksup.data.digits.render_digits`, with real handwriting.

    For each requested label, a random MNIST image of that digit (with replacement) from
    ``split``, pixels in [0, 1], plus Gaussian noise of sd ``noise``. With ``return_shifts=True``
    each image is also shifted by (row, col) in -2..2 (zero fill) and the shifts are returned.
    """
    x_all, index = _by_class(split)
    flat = labels.reshape(-1)
    pick = torch.empty(flat.numel(), dtype=torch.long)
    for d in range(10):
        where = torch.nonzero(flat == d).squeeze(1)
        if len(where):
            pool = index[d]
            pick[where] = pool[torch.randint(len(pool), (len(where),), generator=generator)]
    imgs = x_all[pick]
    shifts = None
    if return_shifts:
        shifts = torch.randint(-2, 3, (flat.numel(), 2), generator=generator)
        padded = F.pad(imgs, (2, 2, 2, 2))
        rows = (2 - shifts[:, 0])[:, None] + torch.arange(28)[None]
        cols = (2 - shifts[:, 1])[:, None] + torch.arange(28)[None]
        n = torch.arange(flat.numel())[:, None, None]
        imgs = padded[n, 0, rows[:, :, None], cols[:, None, :]][:, None]
    if noise:
        imgs = imgs + noise * torch.randn(imgs.shape, generator=generator)
    imgs = imgs.reshape(*labels.shape, 1, 28, 28)
    return (imgs, shifts.reshape(*labels.shape, 2)) if return_shifts else imgs


if __name__ == "__main__":
    print("cached at", download())
    for split in ("train", "test"):
        x, y = load_uint8(split)
        print(split, x.shape, np.bincount(y))
