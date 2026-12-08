"""Choose the logistic probe's C once per block, readout and task, from out-of-fold scores on the P1 folds."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import Tensor

from common.metrics import balanced_accuracy, d_eer
from probing.config import LogregSettings
from probing.probes.logreg import fit_logreg, standardiser


@dataclass(frozen=True)
class Fold:
    train: Tensor                 # rows to fit on (training and validation rows together)
    test: Tensor


def choose_c(x: Tensor, y: Tensor, folds: list[Fold], n_classes: int, settings: LogregSettings) -> tuple[float, pd.DataFrame]:
    """Fit every C of the grid on every fold, each warm-started from the previous C, and score the pooled out-of-fold predictions.

    PAD picks the lowest D-EER; sensor and dataset pick the highest balanced accuracy; ties go to the smaller C.
    """
    pooled = [[] for _ in settings.c_grid]
    for fold in folds:
        standard = standardiser(x, fold.train, settings.chunk_rows)
        start = None
        for index, c in enumerate(settings.c_grid):
            fit = fit_logreg(x, y, fold.train, n_classes, c, settings, standard, start)
            start = fit.start
            pooled[index].append(fit.probabilities(x, fold.test, settings.chunk_rows).cpu())
    test_rows = torch.cat([fold.test for fold in folds])
    truth = y[test_rows].cpu().numpy()
    metrics = [out_of_fold_metric(torch.cat(parts).numpy(), truth, n_classes) for parts in pooled]
    best = int(np.argmin(metrics) if n_classes == 2 else np.argmax(metrics))
    table = pd.DataFrame({"C": settings.c_grid, "cv_metric": metrics, "chosen": np.arange(len(metrics)) == best})
    return settings.c_grid[best], table


def out_of_fold_metric(probabilities: np.ndarray, truth: np.ndarray, n_classes: int) -> float:
    if n_classes == 2:
        return d_eer(probabilities[:, 1], truth)
    return balanced_accuracy(truth, probabilities.argmax(axis=1))
