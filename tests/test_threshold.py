import numpy as np
import pytest

from autoinsurance.pipeline.train import THRESHOLDS, select_threshold


def test_grid_has_19_thresholds_from_0_05_to_0_95():
    assert len(THRESHOLDS) == 19
    assert THRESHOLDS[0] == pytest.approx(0.05)
    assert THRESHOLDS[-1] == pytest.approx(0.95)


def test_selects_the_threshold_with_the_best_f1():
    y_true = np.array([0, 0, 0, 1, 1])
    proba = np.array([0.10, 0.20, 0.62, 0.68, 0.90])
    # A threshold of 0.65 separates the two classes without an error.
    best_thr, best_f1, _ = select_threshold(y_true, proba)
    assert best_thr == pytest.approx(0.65)
    assert best_f1 == pytest.approx(1.0)


def test_a_tie_selects_the_lowest_threshold():
    y_true = np.array([0, 0, 1, 1])
    proba = np.array([0.10, 0.20, 0.80, 0.90])
    # Each threshold from 0.25 to 0.80 gives F1 = 1.0.
    best_thr, best_f1, _ = select_threshold(y_true, proba)
    assert best_thr == pytest.approx(0.25)
    assert best_f1 == pytest.approx(1.0)


def test_returns_one_f1_value_for_each_threshold():
    y_true = np.array([0, 1, 0, 1])
    proba = np.array([0.3, 0.4, 0.6, 0.7])
    _, best_f1, f1_by_threshold = select_threshold(y_true, proba)
    assert len(f1_by_threshold) == len(THRESHOLDS)
    assert best_f1 == max(f1_by_threshold.values())


def test_a_score_equal_to_the_threshold_counts_as_fraud():
    y_true = np.array([0, 1])
    proba = np.array([0.10, 0.50])
    _, _, f1_by_threshold = select_threshold(y_true, proba, thresholds=[0.5])
    assert f1_by_threshold[0.5] == pytest.approx(1.0)


def test_result_is_a_python_float_that_json_can_store():
    best_thr, best_f1, _ = select_threshold(np.array([0, 1]), np.array([0.2, 0.8]))
    assert type(best_thr) is float
    assert type(best_f1) is float
