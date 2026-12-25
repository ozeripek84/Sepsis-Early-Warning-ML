import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from sepsis_warning import metrics

R = np.random.default_rng(0)


def test_order_agrees_with_sklearn_with_ties_and_weights():
    y, s, w = R.random(500) < 0.2, R.integers(0, 30, 500), R.integers(0, 4, 500)
    o = metrics.Order(y, s)
    assert o.auc() == pytest.approx(roc_auc_score(y, s))
    assert o.auc(w) == pytest.approx(roc_auc_score(y, s, sample_weight=w))
    assert o.precision() == pytest.approx(average_precision_score(y, s))
    assert o.precision(w) == pytest.approx(average_precision_score(y, s, sample_weight=w))


def stay(hours: int, first: int | None) -> np.ndarray:
    y = np.zeros(hours, dtype=int)
    if first is not None:
        y[first:] = 1
    return y


def test_the_points_of_the_challenge_by_hand():
    y, at = stay(30, 14), np.arange(30)  # onset in row 20
    loud, quiet = metrics.worth(y, at)
    assert loud[14] == pytest.approx(1) and quiet[14] == 0  # six hours early is best
    assert loud[8] == pytest.approx(0) and loud[0] == pytest.approx(-0.05)
    assert loud[11] == pytest.approx(0.5)
    assert loud[23] == pytest.approx(0) and quiet[23] == pytest.approx(-2)
    assert (loud[24:] == 0).all() and (quiet[24:] == 0).all()
    healthy = metrics.worth(stay(5, None), np.arange(5))
    assert (healthy[0] == -0.05).all() and (healthy[1] == 0).all()


def test_the_score_is_one_for_the_best_and_zero_for_silence():
    y, at = np.r_[stay(30, 14), stay(20, None)], np.r_[np.arange(30), np.arange(20)]
    loud, quiet = metrics.worth(y, at)
    assert metrics.utility(y, at, loud > quiet) == pytest.approx(1)
    assert metrics.utility(y, at, np.zeros(50, dtype=bool)) == 0
    assert metrics.utility(y, at, np.ones(50, dtype=bool)) < 1
    cut = metrics.best_threshold(y, at, (loud > quiet) * 0.7)
    assert cut == pytest.approx(0.7)


def test_an_alarm_does_not_ring_again_at_once():
    at = np.r_[np.arange(15), np.arange(4)]
    rings = metrics.alarms(at, np.ones(19, dtype=bool))
    assert list(np.flatnonzero(rings)) == [0, 6, 12, 15]


def test_the_ward_by_hand():
    y = np.r_[stay(30, 14), stay(20, None)]
    at = np.r_[np.arange(30), np.arange(20)]
    flagged = np.zeros(50, dtype=bool)
    flagged[[2, 15, 16, 35]] = True  # too early, right (5 h before), asleep, healthy patient
    w = metrics.ward(y, at, flagged)
    assert (w["alarms"], w["false alarms"], w["caught"]) == (3, 2, 1)
    assert w["hours before the onset, median"] == 5
    assert w["patients without sepsis and with an alarm"] == 1


def test_a_shifted_probability_is_found_and_repaired():
    x = R.normal(-3, 1.5, 200_000)
    y = R.random(len(x)) < 1 / (1 + np.exp(-x))
    said = 1 / (1 + np.exp(-(1.5 * x + 1)))  # too extreme and too high
    slope, intercept = metrics.line(y, said)
    assert slope == pytest.approx(1 / 1.5, abs=0.03)
    better = metrics.redraw(said, slope, intercept)
    assert metrics.ece(y, better) < 0.003 < metrics.ece(y, said)


def test_net_benefit_of_silence_is_zero():
    y, p = np.array([1, 0, 0, 0]), np.array([0.3, 0.2, 0.01, 0.01])
    assert metrics.net_benefit(y, p, 0.5) == 0
    assert metrics.net_benefit(y, p, 0.1) == pytest.approx(1000 * (1 - 1 / 9) / 4)
