"""Tests for data cleaning, the sklearn pipeline, calibration and the FailureRiskModel artefact."""
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split

from ml.data import NO_FAIL, load_clean
from ml.model import FailureRiskModel
from ml.pipeline import build_pipeline
from test.conftest import tiny_forest

CLASSES = ["Heat Dissipation Failure", "No Failure", "Overstrain Failure", "Power Failure", "Tool Wear Failure"]


# ─────────────── data cleaning ───────────────
class TestLoadClean:
    def test_drops_random_failures_and_label_noise(self, dataset):
        X, y = dataset
        assert "Random Failures" not in set(y)
        assert len(X) == len(y) == 9973            # 10,000 - 18 random - 9 contradictory labels
        assert sorted(set(y)) == CLASSES

    def test_type_is_numeric_and_inputs_are_complete(self, dataset):
        X, _ = dataset
        assert set(X["Type"].unique()) <= {0, 1, 2}
        assert not X.isna().any().any()

    def test_no_failure_is_the_overwhelming_majority(self, dataset):
        _, y = dataset
        assert 0.02 < (y != NO_FAIL).mean() < 0.05    # ~3.3%: the reason accuracy is a bad metric here

    def test_bad_machine_type_is_rejected(self, tmp_path, dataset):
        df = pd.read_csv("ml/data/ai4i2020.csv", encoding="utf-8-sig").head(50)
        df.loc[0, "Type"] = "Z"
        bad = tmp_path / "bad.csv"
        df.to_csv(bad, index=False)
        with pytest.raises(ValueError, match="Type"):
            load_clean(bad, verbose=False)


# ─────────────── pipeline / artefact ───────────────
class TestPipeline:
    def test_accepts_raw_columns_and_returns_valid_probabilities(self, risk_model, dataset):
        X, _ = dataset
        proba, p = risk_model.predict_proba(X.head(200))
        assert proba.shape == (200, 5)
        assert np.allclose(proba.sum(axis=1), 1.0)
        assert ((p >= 0) & (p <= 1)).all()
        assert list(risk_model.classes_) == CLASSES

    def test_joblib_round_trip_gives_identical_predictions(self, risk_model, dataset, tmp_path):
        X, _ = dataset
        joblib.dump(risk_model, tmp_path / "m.pkl")
        loaded = joblib.load(tmp_path / "m.pkl")
        a, pa = risk_model.predict_proba(X.head(100))
        b, pb = loaded.predict_proba(X.head(100))
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(pa, pb)
        assert loaded.threshold == risk_model.threshold

    def test_training_is_deterministic_for_a_fixed_seed(self, dataset):
        X, y = dataset
        m1 = build_pipeline(tiny_forest(seed=7)).fit(X.iloc[:2000], y.iloc[:2000])
        m2 = build_pipeline(tiny_forest(seed=7)).fit(X.iloc[:2000], y.iloc[:2000])
        np.testing.assert_array_equal(m1.predict_proba(X.iloc[2000:2100]), m2.predict_proba(X.iloc[2000:2100]))

    def test_feature_engineering_lives_inside_the_pipeline(self, risk_model):
        assert list(risk_model.pipeline.named_steps) == ["features", "model"]


class TestCalibration:
    def test_calibrator_is_monotone_and_bounded(self, risk_model):
        grid = np.linspace(0, 1, 101)
        out = risk_model.calibrator.predict(grid)
        assert (np.diff(out) >= -1e-12).all()
        assert out.min() >= 0 and out.max() <= 1

    def test_uncalibrated_model_passes_probabilities_through(self, dataset):
        X, y = dataset
        m = FailureRiskModel.fit(build_pipeline(tiny_forest()), X.iloc[:1500], y.iloc[:1500], calibrate=False)
        proba, p = m.predict_proba(X.iloc[:20])
        np.testing.assert_allclose(p, 1 - proba[:, list(m.classes_).index(NO_FAIL)])


class TestDecide:
    """decide() is pure logic, so test it with a stub instead of a trained forest."""

    def _model(self, thr=0.5):
        return FailureRiskModel(SimpleNamespace(classes_=np.array(CLASSES)), None, thr)

    def test_alert_reports_most_likely_failure_class_never_no_failure(self):
        # 'No Failure' is the single most likely class (0.55) but P(fail)=0.45 >= 0.4 threshold
        proba = np.array([[0.05, 0.55, 0.30, 0.10, 0.0]])
        labels, conf = self._model(0.4).decide(proba, np.array([0.45]))
        assert labels[0] == "Overstrain Failure"
        assert 0 < conf[0] <= 0.45

    def test_no_alert_is_no_failure_with_complementary_confidence(self):
        labels, conf = self._model(0.5).decide(np.array([[0, 0.9, 0.1, 0, 0]]), np.array([0.1]))
        assert labels[0] == NO_FAIL
        assert conf[0] == pytest.approx(0.9)

    def test_threshold_is_inclusive(self):
        labels, _ = self._model(0.5).decide(np.array([[0.5, 0.5, 0, 0, 0]]), np.array([0.5]))
        assert labels[0] == "Heat Dissipation Failure"


class TestAdvisory:
    def test_boundary_and_switch(self, risk_model):
        assert risk_model.advisory([199.9, 200.0, 250.0]).tolist() == [False, True, True]
        off = FailureRiskModel(risk_model.pipeline, None, 0.1, advisory_enabled=False)
        assert off.advisory([250.0]).tolist() == [False]


# ─────────────── quality gate on a held-out split ───────────────
@pytest.fixture(scope="module")
def holdout(dataset):
    X, y = dataset
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    model = FailureRiskModel.fit(build_pipeline(tiny_forest()), X_tr, y_tr, threshold=0.12, folds=3)
    return model, X_te, y_te


class TestQualityGate:
    """Regression guard: fails loudly if feature engineering or the pipeline breaks.
    Thresholds are deliberately looser than the shipped model's measured scores."""

    def test_split_is_stratified(self, holdout, dataset):
        _, X_te, y_te = holdout
        _, y = dataset
        assert abs((y_te != NO_FAIL).mean() - (y != NO_FAIL).mean()) < 0.005

    def test_catches_non_tool_wear_failures(self, holdout):
        model, X_te, y_te = holdout
        _, p = model.predict_proba(X_te)
        mask = (y_te != NO_FAIL) & (y_te != "Tool Wear Failure")
        assert (p[mask.to_numpy()] >= model.threshold).mean() >= 0.9

    def test_ranking_quality(self, holdout):
        model, X_te, y_te = holdout
        _, p = model.predict_proba(X_te)
        assert average_precision_score((y_te != NO_FAIL).to_numpy(), p) >= 0.8

    def test_healthy_rows_rarely_alert(self, holdout):
        model, X_te, y_te = holdout
        _, p = model.predict_proba(X_te)
        healthy = (y_te == NO_FAIL).to_numpy() & (X_te["Tool wear [min]"] < 200).to_numpy()
        assert (p[healthy] >= model.threshold).mean() <= 0.05
