import pytest
import torch

from probing.config import LogregSettings
from probing.probes.logreg import Standardiser, fit_logreg, standardiser

SETTINGS = LogregSettings(c_grid=(1.0,), max_iter=500, history=20, tol_grad=1e-9, chunk_rows=7)


def toy(n=40, d=3, seed=0):
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(n, d, generator=generator) * torch.tensor([1.0, 50.0, 0.02]) + torch.tensor([3.0, -20.0, 0.5])
    y = (x[:, 0] + 0.05 * x[:, 1] + 0.5 * torch.randn(n, generator=generator) > 3.0 - 1.0).long()
    return x.double().float(), y, torch.arange(n)


def probabilities(fit, x, rows):
    return fit.probabilities(x, rows, 7)[:, 1]


def test_folded_standardisation_equals_explicit_z_scoring():
    x, y, rows = toy()
    standard = standardiser(x, rows, 7)
    folded = fit_logreg(x, y, rows, 2, 1.0, SETTINGS, standard)
    z = (x - standard.mean) / standard.std
    explicit = fit_logreg(z, y, rows, 2, 1.0, SETTINGS, Standardiser(torch.zeros(3), torch.ones(3)))
    assert torch.allclose(probabilities(folded, x, rows), probabilities(explicit, z, rows), atol=1e-4)


def test_balanced_class_weights_equal_tripling_the_minority_class():
    generator = torch.Generator().manual_seed(2)
    y = torch.tensor([0] * 30 + [1] * 10)
    x = torch.randn(40, 3, generator=generator) + y[:, None].float()
    rows = torch.arange(40)
    standard = standardiser(x, rows, 7)
    weighted = fit_logreg(x, y, rows, 2, 1.5, SETTINGS, standard)       # class weights 40/60 and 40/20 = 1 : 3
    tripled = torch.cat([rows, rows[30:], rows[30:]])                   # 30 / 30 images, class weights 1 : 1
    duplicated = fit_logreg(x, y, tripled, 2, 1.0, SETTINGS, standard)  # C x 40/60 = 1
    assert torch.allclose(weighted.weight, duplicated.weight, atol=1e-3)


def test_separable_data_reaches_zero_training_error_at_large_c():
    x = torch.tensor([[0.0, 1.0], [0.2, 0.9], [1.0, 0.1], [0.9, 0.0]])
    y = torch.tensor([0, 0, 1, 1])
    rows = torch.arange(4)
    fit = fit_logreg(x, y, rows, 2, 1e4, SETTINGS, standardiser(x, rows, 7))
    assert (fit.probabilities(x, rows, 7).argmax(dim=1) == y).all()


def test_multinomial_fit_predicts_every_class():
    generator = torch.Generator().manual_seed(1)
    y = torch.arange(30) % 3
    x = torch.nn.functional.one_hot(y, 3).float() * 3 + 0.1 * torch.randn(30, 3, generator=generator)
    rows = torch.arange(30)
    fit = fit_logreg(x, y, rows, 3, 1.0, SETTINGS, standardiser(x, rows, 7))
    assert (fit.probabilities(x, rows, 7).argmax(dim=1) == y).all() and fit.probabilities(x, rows, 7).shape == (30, 3)
