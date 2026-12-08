"""Metrics used both when a probe is tuned (probing) and when results are summarised (analysis)."""

import numpy as np


def d_eer(scores: np.ndarray, labels: np.ndarray) -> float:
    """Detection equal error rate. Score = probability of attack; an image is accepted as bona fide when score < t.

    APCER(t) = share of attacks with score < t; BPCER(t) = share of bona fide with score >= t.
    Returns the point where they cross, interpolating linearly between the two neighbouring thresholds.
    """
    attack, bona_fide = labels == 1, labels == 0
    if not attack.any() or not bona_fide.any():
        raise ValueError("D-EER needs both bona fide and attack images")
    thresholds, slot = np.unique(scores, return_inverse=True)
    below_attack = np.cumsum(np.bincount(slot[attack], minlength=len(thresholds)))
    below_bona_fide = np.cumsum(np.bincount(slot[bona_fide], minlength=len(thresholds)))
    # threshold k is thresholds[k]; the last entry stands for a threshold above every score
    apcer = np.concatenate([[0], below_attack]) / attack.sum()
    bpcer = 1 - np.concatenate([[0], below_bona_fide]) / bona_fide.sum()
    k = int(np.argmax(apcer >= bpcer))
    gap_before, gap_after = bpcer[k - 1] - apcer[k - 1], apcer[k] - bpcer[k]
    return float(apcer[k - 1] + (apcer[k] - apcer[k - 1]) * gap_before / (gap_before + gap_after))


def balanced_accuracy(true: np.ndarray, predicted: np.ndarray) -> float:
    """Mean recall over the classes present in true."""
    classes = np.unique(true)
    return float(np.mean([(predicted[true == c] == c).mean() for c in classes]))
