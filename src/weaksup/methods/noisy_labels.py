"""Learning clean labels through an unknown, class-dependent noise channel."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from weaksup.modules import small_cnn
from weaksup.training import augment_digits, fit_supervised, kmeans, predict_logits


def train_noisy_labels(images: torch.Tensor, noisy_labels: torch.Tensor, epochs: int = 8) -> nn.Module:
    """Classifier of the *clean* label when labels pass through an unknown channel ``T``, even
    when some classes are mislabeled more often than not.

    ``p(noisy | x) = sum_c p(clean = c | x) T[c, noisy]``. Fitting both factors by maximum
    likelihood is not identifiable: ``T = I`` with ``p(clean | x) = p(noisy | x)`` fits perfectly.
    Two assumptions fix it:

    * *clusterability*: images of one clean class share one noisy-label distribution, a row of ``T``;
    * *column dominance*: noisy label ``j`` is produced most often by clean class ``j``, which names
      the rows (without it the classes are known only up to a permutation).

    Procedure: estimate ``p(noisy | x)`` out-of-fold (so no image's own noisy label is memorized);
    k-means on ``log p`` (the small probabilities separate e.g. 7 from 1); each cluster's noisy-label
    histogram estimates a row of ``T``; name clusters by a Hungarian match on ``T``; train on the
    named clusters; fine-tune with the forward-corrected likelihood, which repairs pseudo-labels the
    clustering got wrong.

    *Failure mode*: without augmentation ``p(noisy | x)`` is too smooth, a cluster of uncertain
    images forms and 7 merges into 1, while the loss and cluster sizes look fine. Only a merge
    check (:func:`~weaksup.diagnostics.merged_classes`) reveals it.
    """
    n = images.shape[0]

    def aug(b: torch.Tensor) -> torch.Tensor:
        return augment_digits(b, noise=0.0, max_shift=2)

    torch.manual_seed(0)
    folds = torch.randperm(n).chunk(2)
    q = torch.empty(n, 10)
    for k in range(2):
        torch.manual_seed(k)
        model = fit_supervised(small_cnn(), images[folds[1 - k]], noisy_labels[folds[1 - k]],
                               epochs=epochs, augment=aug)
        q[folds[k]] = F.softmax(predict_logits(model, images[folds[k]]), -1)
    _, assign = kmeans(q.clamp(min=1e-4).log(), 10, restarts=10)
    t_cluster = torch.stack([F.one_hot(noisy_labels[assign == c], 10).float().mean(0) for c in range(10)])
    rows, cols = linear_sum_assignment(-t_cluster.numpy())  # maximize sum_c T_hat[c, name(c)]
    name = torch.empty(10, dtype=torch.long)
    name[torch.as_tensor(rows)] = torch.as_tensor(cols)
    t_hat = torch.empty(10, 10)
    t_hat[name] = t_cluster
    torch.manual_seed(1)
    model = fit_supervised(small_cnn(), images, name[assign], epochs=5, augment=aug)
    log_t = t_hat.clamp(min=1e-4).log()
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
    model.train()
    for _ in range(4):
        for batch in torch.randperm(n).split(128):
            log_clean = F.log_softmax(model(aug(images[batch])), -1)
            log_noisy = torch.logsumexp(log_clean[:, :, None] + log_t[None], dim=1)
            optimizer.zero_grad()
            (-log_noisy.gather(1, noisy_labels[batch, None]).mean()).backward()
            optimizer.step()
    return model.eval()
