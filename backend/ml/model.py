"""Deployable model artefact: feature pipeline + probability calibrator + alert threshold.

Everything the API needs travels in ONE pickled object, so the threshold chosen at training time
(by expected cost) can never get out of sync with the model it was chosen for.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import StratifiedKFold

from ml.data import NO_FAIL
from ml.evaluate import p_fail as _p_fail


def fit_isotonic(oof_p_fail: np.ndarray, is_fail: np.ndarray) -> IsotonicRegression:
    return IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(oof_p_fail, is_fail)


class FailureRiskModel:
    """predict_proba -> (class probabilities, calibrated P(any failure))."""

    def __init__(self, pipeline, calibrator: IsotonicRegression | None, threshold: float, meta: dict | None = None,
                 advisory_min_wear: float = 200.0, advisory_enabled: bool = True):
        self.pipeline = pipeline
        self.calibrator = calibrator
        self.threshold = float(threshold)
        self.meta = meta or {}
        # Tool-wear failures are a coin-flip once wear >= ~200 min, so they are handled by a separate
        # replacement advisory (enabled only when it is cheaper than the failures it prevents).
        self.advisory_min_wear = float(advisory_min_wear)
        self.advisory_enabled = bool(advisory_enabled)

    def advisory(self, tool_wear_min) -> np.ndarray:
        return (np.asarray(tool_wear_min, float) >= self.advisory_min_wear) & self.advisory_enabled

    @property
    def classes_(self):
        return self.pipeline.classes_

    @classmethod
    def fit(cls, pipeline, X: pd.DataFrame, y: pd.Series, threshold: float = 0.1,
            calibrate: bool = True, folds: int = 5, seed: int = 42) -> "FailureRiskModel":
        """Convenience trainer (used by tests): fit pipeline, calibrate on out-of-fold P(failure)."""
        is_fail = (y != NO_FAIL).to_numpy()
        calibrator = None
        if calibrate:
            oof = np.zeros(len(y))
            for tr, va in StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, y):
                m = clone(pipeline).fit(X.iloc[tr], y.iloc[tr])
                oof[va] = _p_fail(m.predict_proba(X.iloc[va]), m.classes_)
            calibrator = fit_isotonic(oof, is_fail)
        return cls(clone(pipeline).fit(X, y), calibrator, threshold)

    def predict_proba(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        proba = self.pipeline.predict_proba(X)
        p = _p_fail(proba, self.classes_)
        if self.calibrator is not None:
            p = self.calibrator.predict(p)
        return proba, np.asarray(p, dtype=float)

    def decide(self, proba: np.ndarray, p_fail_cal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Turn probabilities into (label, confidence).

        Alert when calibrated P(failure) >= threshold; the label is then the most likely FAILURE
        class (never 'No Failure'), so an alert and its label can't contradict each other.
        confidence = probability of the reported label.
        """
        classes = list(self.classes_)
        fail_idx = np.array([i for i, c in enumerate(classes) if c != NO_FAIL])
        top = fail_idx[proba[:, fail_idx].argmax(axis=1)]
        alert = p_fail_cal >= self.threshold
        share = proba[np.arange(len(p_fail_cal)), top] / np.maximum(proba[:, fail_idx].sum(axis=1), 1e-12)
        labels = np.where(alert, np.array(classes, dtype=object)[top], NO_FAIL)
        confidence = np.where(alert, p_fail_cal * share, 1.0 - p_fail_cal)
        return labels, confidence
