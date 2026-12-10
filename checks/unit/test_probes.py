import copy
import dataclasses

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from probing.config import LogregSettings, MlpSettings
from probing.probes.logreg import standardiser
from probing.probes.mlp import fit_mlp, initial_network, standardised
from probing.probes.tuning import Fold, choose_c

LOGREG = LogregSettings(c_grid=(1e-4, 1.0, 100.0), max_iter=200, history=20, tol_grad=1e-7, chunk_rows=16)
MLP = MlpSettings(hidden=8, lr=0.01, batch=8, max_epochs=30, plateau_patience=2, plateau_factor=0.1, seeds=(0, 1, 2),
                  protocols=("P1",), all_patch_depths=(0.5,))


def two_blobs(n=40, seed=0):
    generator = torch.Generator().manual_seed(seed)
    y = torch.arange(n) % 2
    return torch.randn(n, 4, generator=generator) * 0.3 + y[:, None].float() * 2.0, y


def single_seed_reference(x, y, train_rows, val_rows, settings, seed, standard):
    """The MLP fit of one seed, written out as a plain training loop."""
    network = initial_network(x.shape[1], settings.hidden, seed)
    optimiser = torch.optim.Adam(network.parameters(), lr=settings.lr)
    generator = torch.Generator().manual_seed(seed)
    best_loss, best_epoch, best_state, stale = float("inf"), 0, copy.deepcopy(network.state_dict()), 0
    for epoch in range(1, settings.max_epochs + 1):
        for batch in train_rows[torch.randperm(len(train_rows), generator=generator)].split(settings.batch):
            optimiser.zero_grad()
            F.cross_entropy(network(standardised(x, batch, standard)), y[batch]).backward()
            optimiser.step()
        with torch.no_grad():
            loss = F.cross_entropy(network(standardised(x, val_rows, standard)), y[val_rows]).item()
        if loss < best_loss:
            best_loss, best_epoch, best_state, stale = loss, epoch, copy.deepcopy(network.state_dict()), 0
            continue
        stale += 1
        if stale == settings.plateau_patience:
            for group in optimiser.param_groups:
                group["lr"] *= settings.plateau_factor
            stale = 0
    network.load_state_dict(best_state)
    return network, best_epoch, best_loss


@pytest.mark.parametrize("settings", [MLP, dataclasses.replace(MLP, lr=0.3, plateau_patience=1, max_epochs=25)],
                         ids=["steady", "learning-rate-cuts"])
def test_every_stacked_seed_reproduces_its_single_seed_fit(settings):
    x, y = two_blobs()
    rows = torch.arange(40)
    standard = standardiser(x, rows[:30], 16)
    fits = fit_mlp(x, y, rows[:30], rows[30:], settings, settings.seeds, standard)
    probabilities = fits.attack_probability(x, rows[30:], 16)
    for k, seed in enumerate(settings.seeds):
        network, best_epoch, best_loss = single_seed_reference(x, y, rows[:30], rows[30:], settings, seed, standard)
        with torch.no_grad():
            expected = torch.softmax(network(standardised(x, rows[30:], standard)), dim=1)[:, 1]
        assert torch.allclose(probabilities[k], expected, atol=1e-5) and fits.best_epoch[k] == best_epoch
        assert abs(fits.val_loss[k] - best_loss) < 1e-5
    assert (probabilities.mean(dim=0) > 0.5).tolist() == y[30:].bool().tolist()


def test_choose_c_breaks_ties_to_the_smaller_c():
    x, y = two_blobs(60)                                     # separable at every C, so every D-EER is 0
    rows = torch.arange(60)
    folds = [Fold(rows[rows % 3 != k], rows[rows % 3 == k]) for k in range(3)]
    c, table = choose_c(x, y, folds, 2, LOGREG)
    assert (table.cv_metric == 0).all() and c == 1e-4 and table.chosen.tolist() == [True, False, False]
