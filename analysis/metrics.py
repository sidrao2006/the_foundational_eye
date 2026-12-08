"""Weighted metrics for many bootstrap resamples at once.

Every function takes weights of shape (resamples, images): the number of times each image appears in a resample
(a row of ones is the original sample). All resamples are evaluated together; no loop over resamples.
Score = probability of attack; an image is accepted as bona fide when score < t.
"""

import torch
from torch import Tensor

LEVELS = (0.05, 0.10)
FIXED_THRESHOLD = 0.5


class Curves:
    """APCER and BPCER at every threshold, for every resample. Thresholds are the distinct scores plus one above all."""

    def __init__(self, scores: Tensor, labels: Tensor, weights: Tensor):
        order = torch.argsort(scores)
        sorted_scores, labels, weights = scores[order], labels[order], weights[:, order].double()
        ends = torch.ones_like(sorted_scores, dtype=torch.bool)
        ends[:-1] = sorted_scores[1:] != sorted_scores[:-1]
        attack_weight, bona_fide_weight = weights * (labels == 1), weights * (labels == 0)
        below_attack, below_bona_fide = attack_weight.cumsum(1)[:, ends], bona_fide_weight.cumsum(1)[:, ends]
        zero = torch.zeros(len(weights), 1, dtype=weights.dtype, device=weights.device)
        total_attack, total_bona_fide = attack_weight.sum(1, keepdim=True), bona_fide_weight.sum(1, keepdim=True)
        valid = (total_attack > 0) & (total_bona_fide > 0)
        self.apcer = torch.cat([zero, below_attack], 1) / total_attack.where(valid, torch.nan)
        self.bpcer = 1 - torch.cat([zero, below_bona_fide], 1) / total_bona_fide.where(valid, torch.nan)

    def d_eer(self) -> Tensor:
        """Where APCER meets BPCER, interpolating linearly between the two neighbouring thresholds."""
        k = (self.apcer >= self.bpcer).int().argmax(1).clamp(min=1)
        row = torch.arange(len(k), device=k.device)
        a0, a1, b0, b1 = self.apcer[row, k - 1], self.apcer[row, k], self.bpcer[row, k - 1], self.bpcer[row, k]
        before, after = b0 - a0, a1 - b1
        return a0 + (a1 - a0) * before / (before + after)

    def bpcer_at_apcer(self, level: float) -> Tensor:
        """The lowest BPCER among thresholds with APCER <= level (BPCER falls as the threshold rises)."""
        last = ((self.apcer <= level + 1e-12).sum(1) - 1).clamp(min=0)
        return self.bpcer[torch.arange(len(last), device=last.device), last]


def error_rates_at_threshold(scores: Tensor, labels: Tensor, pai: Tensor, n_pai: int, weights: Tensor, threshold: float = FIXED_THRESHOLD):
    """BPCER, the APCER of every PAI (columns), and the worst PAI's APCER, at a fixed threshold."""
    weights = weights.double()
    accepted = scores < threshold
    bona_fide = labels == 0
    bpcer = _share(weights, bona_fide & ~accepted, bona_fide)
    apcer = torch.stack([_share(weights, (pai == p) & accepted, pai == p) for p in range(n_pai)], 1)
    worst = torch.where(torch.isnan(apcer), -1.0, apcer.double()).amax(1)
    return bpcer, apcer, worst.where(worst >= 0, torch.nan)


def balanced_accuracy(true: Tensor, predicted: Tensor, n_classes: int, weights: Tensor) -> Tensor:
    """Mean recall over the classes that have weight in the resample."""
    weights = weights.double()
    recalls = torch.stack([_share(weights, (true == c) & (predicted == c), true == c) for c in range(n_classes)], 1)
    return recalls.nanmean(1)


def _share(weights: Tensor, part: Tensor, whole: Tensor) -> Tensor:
    total = (weights * whole).sum(1)
    return (weights * part).sum(1) / total.where(total > 0, torch.nan)
