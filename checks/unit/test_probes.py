import pytest
import torch

from probing.config import LogregSettings, MlpSettings
from probing.probes.logreg import standardiser
from probing.probes.mlp import fit_mlp
from probing.probes.tuning import Fold, choose_c

LOGREG = LogregSettings(c_grid=(1e-4, 1.0, 100.0), max_iter=200, history=20, tol_grad=1e-7, chunk_rows=16)
MLP = MlpSettings(hidden=8, lr=0.01, batch=8, max_epochs=30, plateau_patience=2, plateau_factor=0.1, seeds=(0,),
                  all_patch_depths=(0.5,))


def two_blobs(n=40, seed=0):
    generator = torch.Generator().manual_seed(seed)
    y = torch.arange(n) % 2
    return torch.randn(n, 4, generator=generator) * 0.3 + y[:, None].float() * 2.0, y


def test_mlp_separates_two_blobs_and_reports_its_best_epoch():
    x, y = two_blobs()
    rows = torch.arange(40)
    fit = fit_mlp(x, y, rows[:30], rows[30:], MLP, seed=0, standard=standardiser(x, rows[:30], 16))
    predicted = fit.attack_probability(x, rows[30:], 16) > 0.5
    assert (predicted == y[30:].bool()).all() and 1 <= fit.best_epoch <= 30


def test_choose_c_breaks_ties_to_the_smaller_c():
    x, y = two_blobs(60)                                     # separable at every C, so every D-EER is 0
    rows = torch.arange(60)
    folds = [Fold(rows[rows % 3 != k], rows[rows % 3 == k]) for k in range(3)]
    c, table = choose_c(x, y, folds, 2, LOGREG)
    assert (table.cv_metric == 0).all() and c == 1e-4 and table.chosen.tolist() == [True, False, False]
