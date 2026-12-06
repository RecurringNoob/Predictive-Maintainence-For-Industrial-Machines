"""Unit tests for the metric helpers in ml.evaluate."""
import numpy as np
import pytest

from ml.evaluate import any_failure_rates, cost_curve, expected_calibration_error, failure_f1, p_fail


def test_p_fail_is_one_minus_no_failure_probability():
    classes = ["Heat", "No Failure", "Power"]
    proba = np.array([[0.1, 0.8, 0.1], [0.0, 1.0, 0.0]])
    assert p_fail(proba, classes) == pytest.approx([0.2, 0.0])


def test_any_failure_rates():
    y_true = ["No Failure", "Heat", "Power", "No Failure"]
    y_pred = ["Heat", "Heat", "No Failure", "No Failure"]
    r = any_failure_rates(y_true, y_pred)
    assert r["recall"] == pytest.approx(0.5)       # caught 1 of 2 real failures
    assert r["precision"] == pytest.approx(0.5)    # 1 of 2 alerts was real


def test_failure_f1_ignores_no_failure_class():
    y_true = ["No Failure"] * 50 + ["Heat", "Power"]
    y_pred = ["No Failure"] * 50 + ["Heat", "Power"]
    assert failure_f1(y_true, y_pred) == 1.0
    # all failures missed -> 0 even though 50/52 rows are 'correct'
    assert failure_f1(y_true, ["No Failure"] * 52) == 0.0


def test_ece_zero_for_perfect_and_large_for_bad():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    assert expected_calibration_error(y, y.astype(float)) == 0.0
    assert expected_calibration_error(y, 1.0 - y) == pytest.approx(1.0)


def test_cost_curve_known_values():
    is_fail = np.array([True, True, False, False])
    p = np.array([0.9, 0.2, 0.6, 0.1])
    c = cost_curve(is_fail, p, c_miss=100, c_fa=10, thresholds=np.array([0.0, 0.5, 1.0]))
    # t=0.0 alerts all: 2 false alarms = 20 ; t=0.5 alerts rows 0,2: 1 miss + 1 FA = 110 ; t=1.0 none: 2 misses = 200
    assert c * 4 == pytest.approx([20, 110, 200])


def test_cost_curve_forced_alerts_use_replacement_cost():
    is_fail = np.array([True, False])
    p = np.array([0.0, 0.0])
    forced = np.array([True, True])
    c = cost_curve(is_fail, p, c_miss=1000, c_fa=10, thresholds=np.array([0.5]), forced=forced, c_forced=7)
    assert c[0] * 2 == pytest.approx(7)   # failure caught (0), healthy row replaced early (7)
