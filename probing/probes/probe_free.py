"""Measures that need no trained probe: k-NN, R (class separation) and cosine silhouette."""

import torch
import torch.nn.functional as F
from torch import Tensor


def knn_attack_share(x: Tensor, labels: Tensor, train_rows: Tensor, test_rows: Tensor, k: int, chunk_rows: int) -> Tensor:
    """Share of attack images among the k most cosine-similar training images, for each test row."""
    train = F.normalize(x[train_rows].float(), dim=1)
    train_labels = labels[train_rows].float()
    shares = []
    for chunk in test_rows.split(chunk_rows):
        similarity = F.normalize(x[chunk].float(), dim=1) @ train.T
        nearest = similarity.topk(k, dim=1).indices
        shares.append(train_labels[nearest].mean(dim=1))
    return torch.cat(shares)


def class_separation(x: Tensor, labels: Tensor) -> float:
    """R = |mean_bona_fide - mean_attack| / (sigma_bona_fide + sigma_attack); sigma = root mean squared distance to the class mean."""
    x = x.float()
    means, spreads = [], []
    for label in (0, 1):
        part = x[labels == label]
        means.append(part.mean(dim=0))
        spreads.append((part - means[-1]).square().sum(dim=1).mean().sqrt())
    return float((means[0] - means[1]).norm() / (spreads[0] + spreads[1]))


def cosine_silhouette(x: Tensor, labels: Tensor) -> float:
    """Mean silhouette of the bona fide / attack labelling under cosine distance.

    With unit vectors, the mean cosine distance of x_i to a class is 1 - x_i . (class sum) / class size,
    so no pairwise matrix is needed.
    """
    unit = F.normalize(x.float(), dim=1)
    sums = torch.stack([unit[labels == label].sum(dim=0) for label in (0, 1)])
    sizes = torch.stack([(labels == label).sum() for label in (0, 1)]).float()
    own, other = labels.long(), 1 - labels.long()
    rows = torch.arange(len(unit), device=unit.device)
    within = 1 - ((unit * sums[own]).sum(dim=1) - 1) / (sizes[own] - 1)    # exclude the image itself
    between = 1 - (unit * sums[other]).sum(dim=1) / sizes[other]
    return float(((between - within) / torch.maximum(within, between)).mean())
