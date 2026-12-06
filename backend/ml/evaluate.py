"""Metrics shared by training and model comparison."""
import numpy as np
from sklearn.metrics import f1_score

from ml.data import NO_FAIL


def failure_f1(y_true, y_pred) -> float:
    """Macro-F1 over failure classes only, so the easy 'No Failure' class can't mask weak spots."""
    labels = sorted(c for c in set(y_true) if c != NO_FAIL)
    return float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))


def any_failure_rates(y_true, y_pred) -> dict:
    """Recall/precision for 'a failure of any type exists'."""
    t, p = np.asarray(y_true) != NO_FAIL, np.asarray(y_pred) != NO_FAIL
    return {"recall": float((t & p).sum() / max(t.sum(), 1)), "precision": float((t & p).sum() / max(p.sum(), 1))}


def p_fail(proba: np.ndarray, classes) -> np.ndarray:
    """P(any failure) = 1 - P('No Failure')."""
    return 1.0 - proba[:, list(classes).index(NO_FAIL)]


def expected_calibration_error(y_true: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Weighted mean |predicted - observed| over equal-width probability bins."""
    y_true, p = np.asarray(y_true, float), np.asarray(p, float)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    ece = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(p[m].mean() - y_true[m].mean())
    return float(ece)


def cost_curve(is_fail, p, c_miss, c_fa, thresholds, forced=None, c_forced=None) -> np.ndarray:
    """Expected cost PER ROW at each alert threshold. Alert when p >= threshold OR the row is `forced`
    (the tool-wear replacement advisory). A healthy row that triggers an alert costs c_fa, or
    c_forced if it was forced; a failure that is not alerted costs c_miss; a caught failure costs 0."""
    is_fail = np.asarray(is_fail, bool)
    forced = np.zeros(len(p), bool) if forced is None else np.asarray(forced, bool)
    fa = np.where(forced, c_fa if c_forced is None else c_forced, c_fa)
    out = []
    for t in thresholds:
        alert = (p >= t) | forced
        out.append(((is_fail & ~alert).sum() * c_miss + (fa * (~is_fail & alert)).sum()) / len(p))
    return np.array(out)
