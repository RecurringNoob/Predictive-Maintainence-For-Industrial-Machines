"""SHAP explanations (dev-only dependency)."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("shap")

from ml.data import NO_FAIL  # noqa: E402
from ml.explain import additivity_error, compute_shap, explain_reading, top_drivers  # noqa: E402

POWER = {"machine_type": "M", "air_temp_k": 300.0, "process_temp_k": 310.0, "rpm": 2800.0, "torque_nm": 60.0, "tool_wear_min": 50.0}


def test_treeshap_is_exactly_additive(risk_model, dataset):
    X, _ = dataset
    feats, sv, base, rf = compute_shap(risk_model, X.sample(80, random_state=0))
    assert sv.shape == (80, feats.shape[1], len(risk_model.classes_))
    assert additivity_error(feats, sv, base, rf) < 1e-8        # base value + sum(SHAP) == predicted probability


def test_flipped_no_failure_shap_is_the_failure_risk_shap(risk_model, dataset):
    X, _ = dataset
    feats, sv, base, rf = compute_shap(risk_model, X.sample(40, random_state=1))
    nf = list(risk_model.classes_).index(NO_FAIL)
    p_fail = 1.0 - rf.predict_proba(feats)[:, nf]
    base_fail = 1.0 - base[nf]
    np.testing.assert_allclose(base_fail + (-sv[:, :, nf]).sum(axis=1), p_fail, atol=1e-8)


def test_top_drivers_are_sorted_by_magnitude():
    feats_row = pd.Series([1.0, 2.0, 3.0, 4.0], index=["a", "b", "c", "d"])
    out = top_drivers(np.array([0.1, -0.5, 0.3, 0.0]), feats_row, k=3)
    assert [d["feature"] for d in out] == ["b", "c", "a"]
    assert out[0]["shap"] == -0.5


def test_explain_reading_names_the_physical_driver_of_a_power_failure(risk_model):
    r = explain_reading(risk_model, POWER)
    assert r["alert"] is True and r["most_likely_failure_class"] == "Power Failure"
    assert r["drivers_of_top_class"][0]["feature"] in {"power_w", "Torque [Nm]", "Rotational speed [rpm]"}
    mags = [abs(d["shap"]) for d in r["drivers_of_failure_risk"]]
    assert mags == sorted(mags, reverse=True)
