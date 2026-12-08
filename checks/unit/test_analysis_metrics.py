import numpy as np
import torch

from analysis.bootstrap import Resampler, interval
from analysis.metrics import Curves, balanced_accuracy, error_rates_at_threshold
from common.metrics import d_eer


def toy():
    rng = np.random.default_rng(0)
    labels = np.repeat([0, 1], 30)
    scores = np.round(np.where(labels == 1, rng.normal(0.65, 0.2, 60), rng.normal(0.35, 0.2, 60)).clip(0, 1), 1)  # ties on purpose
    return torch.tensor(scores), torch.tensor(labels)


def test_weighted_d_eer_matches_the_reference_on_the_original_and_on_a_replicated_sample():
    scores, labels = toy()
    counts = torch.randint(0, 3, (1, 60)).float()
    original, resampled = Curves(scores, labels, torch.cat([torch.ones(1, 60), counts])).d_eer().tolist()
    assert np.isclose(original, d_eer(scores.numpy(), labels.numpy()))
    repeated = np.repeat(np.arange(60), counts[0].int().numpy())
    assert np.isclose(resampled, d_eer(scores.numpy()[repeated], labels.numpy()[repeated]))


def test_bpcer_at_apcer_and_fixed_threshold_rates():
    scores, labels = toy()
    curves = Curves(scores, labels, torch.ones(1, 60))
    attack, bona_fide = scores[labels == 1].numpy(), scores[labels == 0].numpy()
    allowed = [t for t in np.unique(scores.numpy()) if (attack < t).mean() <= 0.10]
    assert np.isclose(curves.bpcer_at_apcer(0.10).item(), min((bona_fide >= t).mean() for t in allowed))
    pai = torch.tensor([-1] * 30 + [0] * 15 + [1] * 15)  # bona fide images belong to no PAI
    bpcer, apcer, worst = error_rates_at_threshold(scores, labels, pai, 2, torch.ones(1, 60))
    assert np.isclose(bpcer.item(), (bona_fide >= 0.5).mean())
    assert np.isclose(apcer[0, 0].item(), (attack[:15] < 0.5).mean()) and np.isclose(worst.item(), apcer[0].max().item())


def test_balanced_accuracy_weights():
    true, pred = torch.tensor([0, 0, 0, 1]), torch.tensor([0, 0, 1, 1])
    assert np.isclose(balanced_accuracy(true, pred, 2, torch.ones(1, 4)).item(), (2 / 3 + 1) / 2)


def test_resampler_pairs_test_sets_and_keeps_class_and_subject_structure():
    resampler = Resampler(50, 0, torch.device("cpu"))
    strata, positions = np.repeat([0, 1], 10), np.arange(20)
    weights = resampler.weights(("pad", "P1", "pooled", "image"), positions, strata, None)
    assert weights.shape == (51, 20) and (weights[0] == 1).all()
    assert (weights[1:, :10].sum(1) == 10).all() and (weights[1:, 10:].sum(1) == 10).all()
    assert resampler.weights(("pad", "P1", "pooled", "image"), positions, strata, None) is weights
    subjects = np.repeat(np.arange(5), 4)
    by_subject = resampler.weights(("pad", "P1", "pooled", "subject"), positions, strata, subjects)
    assert (by_subject[1:, :4] == by_subject[1:, :1]).all() and (by_subject[1:].sum(1) == 20).all()
    low, high = interval(torch.arange(51.0), 0.95)
    assert np.isclose(low, 2.225) and np.isclose(high, 48.775)
