"""Single entry point for model inference.

The artefact is a ml.model.FailureRiskModel: feature pipeline + calibrator + cost-optimal alert
threshold. Nothing else in the codebase loads or unpickles the model.
"""
from __future__ import annotations

import logging
from pathlib import Path

import joblib
import pandas as pd

from ml.features import RAW_COLUMNS, TYPE_ENCODING
from ml.model import FailureRiskModel

logger = logging.getLogger(__name__)

MACHINE_TYPE_MAP = TYPE_ENCODING


class MLService:
    """Single source of truth for all ML inference."""

    def __init__(self, model_path: str, scaler_path: str | None = None) -> None:
        # scaler_path is accepted for backwards compatibility with older configs; the
        # pipeline now contains its own preprocessing, so it is ignored.
        self.model_path = model_path
        self._model: FailureRiskModel = self._load(Path(model_path))

    @staticmethod
    def _load(model_file: Path) -> FailureRiskModel:
        if not model_file.exists():
            raise FileNotFoundError(f"Model file not found: {model_file.resolve()}")
        model = joblib.load(model_file)
        if not isinstance(model, FailureRiskModel):
            raise TypeError(
                f"{model_file.name} holds a {type(model).__name__}, expected ml.model.FailureRiskModel. "
                "Re-train with `python -m ml.train`."
            )
        logger.info("Model loaded (calibrated=%s, alert threshold=%.2f).", model.calibrator is not None, model.threshold)
        return model

    @property
    def threshold(self) -> float:
        return self._model.threshold

    def predict(
        self,
        machine_type: str,
        air_temp_k: float,
        process_temp_k: float,
        rotational_speed_rpm: float,
        torque_nm: float,
        tool_wear_min: float,
    ) -> dict:
        """Run inference on one set of sensor readings.

        Returns:
          failure_type        most likely failure class if an alert fires, else "No Failure"
          confidence          probability of the reported label (0-1)
          failure_probability calibrated P(any failure) (0-1)
          alert               failure_probability >= the cost-optimal threshold
          tool_wear_advisory  worn tool: replace soon (separate from `alert`; see ml/README section)
          assumed_features    always [] here; callers that fill in defaults report them themselves
        """
        type_code = MACHINE_TYPE_MAP.get(str(machine_type).upper())
        if type_code is None:
            raise ValueError(f"Unknown machine type {machine_type!r}; expected one of {sorted(MACHINE_TYPE_MAP)}")

        row = pd.DataFrame(
            [[type_code, air_temp_k, process_temp_k, rotational_speed_rpm, torque_nm, tool_wear_min]],
            columns=RAW_COLUMNS,
        )
        proba, p_fail = self._model.predict_proba(row)
        labels, confidence = self._model.decide(proba, p_fail)

        return {
            "failure_type": str(labels[0]),
            "confidence": round(float(confidence[0]), 4),
            "failure_probability": round(float(p_fail[0]), 4),
            "alert": bool(p_fail[0] >= self._model.threshold),
            "tool_wear_advisory": bool(self._model.advisory(tool_wear_min)),
            "assumed_features": [],
        }


_ml_service: MLService | None = None


def get_ml_service() -> MLService:
    """Return the singleton MLService instance."""
    if _ml_service is None:
        raise RuntimeError(
            "MLService has not been initialised. Call init_ml_service() during app startup."
        )
    return _ml_service


def init_ml_service(model_path: str, scaler_path: str | None = None) -> MLService:
    """Initialise and cache the singleton MLService. Call once at startup."""
    global _ml_service
    _ml_service = MLService(model_path=model_path, scaler_path=scaler_path)
    return _ml_service
