import numpy as np
import pytest

from common.metrics import balanced_accuracy, d_eer


def test_d_eer_separable_scores_give_zero():
    assert d_eer(np.array([0.1, 0.2, 0.8, 0.9]), np.array([0, 0, 1, 1])) == 0.0


def test_d_eer_hand_worked_overlap():
    # bona fide 0.1 0.4 0.6, attacks 0.3 0.7 0.9. At t=0.4: APCER 1/3, BPCER 2/3; at t=0.6: APCER 1/3, BPCER 1/3.
    # The curves cross at t = 0.6 with value 1/3.
    scores = np.array([0.1, 0.4, 0.6, 0.3, 0.7, 0.9])
    assert d_eer(scores, np.array([0, 0, 0, 1, 1, 1])) == pytest.approx(1 / 3)


def test_d_eer_all_scores_tied_is_one_half():
    assert d_eer(np.full(4, 0.5), np.array([0, 0, 1, 1])) == pytest.approx(0.5)


def test_d_eer_needs_both_classes():
    with pytest.raises(ValueError):
        d_eer(np.array([0.1, 0.2]), np.array([1, 1]))


def test_balanced_accuracy_weights_classes_equally():
    true = np.array([0, 0, 0, 0, 1])
    assert balanced_accuracy(true, np.zeros(5, dtype=int)) == pytest.approx(0.5)
