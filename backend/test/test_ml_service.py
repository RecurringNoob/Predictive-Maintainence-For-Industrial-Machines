"""Unit tests for services.ml_service.MLService (the only code that touches the model)."""
import joblib
import numpy as np
import pytest

import services.ml_service as svc
from ml.model import FailureRiskModel
from services.ml_service import MLService

HEALTHY = dict(machine_type="M", air_temp_k=300.0, process_temp_k=310.5, rotational_speed_rpm=1540.0, torque_nm=40.0, tool_wear_min=100.0)
HEAT = dict(machine_type="M", air_temp_k=302.0, process_temp_k=309.0, rotational_speed_rpm=1300.0, torque_nm=40.0, tool_wear_min=50.0)     # dT=7K, low rpm
POWER = dict(machine_type="M", air_temp_k=300.0, process_temp_k=310.0, rotational_speed_rpm=2800.0, torque_nm=60.0, tool_wear_min=50.0)    # ~17.6 kW
OVERSTRAIN = dict(machine_type="L", air_temp_k=300.0, process_temp_k=310.0, rotational_speed_rpm=1300.0, torque_nm=55.0, tool_wear_min=210.0)  # 11,550 > 11,000


@pytest.fixture
def ml(model_path) -> MLService:
    return MLService(model_path)


class TestInit:
    def test_raises_if_model_missing(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="Model file not found"):
            MLService(str(tmp_path / "nope.pkl"))

    def test_rejects_wrong_artefact_type(self, tmp_path):
        bad = tmp_path / "old.pkl"
        joblib.dump({"not": "a model"}, bad)
        with pytest.raises(TypeError, match="FailureRiskModel"):
            MLService(str(bad))

    def test_scaler_path_is_accepted_but_ignored(self, model_path, tmp_path):
        MLService(model_path, scaler_path=str(tmp_path / "does_not_exist.pkl"))

    def test_singleton_requires_init(self, monkeypatch):
        monkeypatch.setattr(svc, "_ml_service", None)
        with pytest.raises(RuntimeError, match="not been initialised"):
            svc.get_ml_service()

    def test_init_then_get_returns_same_instance(self, model_path, monkeypatch):
        monkeypatch.setattr(svc, "_ml_service", None)
        assert svc.init_ml_service(model_path) is svc.get_ml_service()


class TestPredict:
    def test_result_shape_and_types(self, ml):
        r = ml.predict(**HEALTHY)
        assert set(r) == {"failure_type", "confidence", "failure_probability", "alert", "tool_wear_advisory", "assumed_features"}
        assert isinstance(r["alert"], bool) and isinstance(r["tool_wear_advisory"], bool)
        assert 0.0 <= r["confidence"] <= 1.0 and 0.0 <= r["failure_probability"] <= 1.0

    def test_healthy_machine_is_no_failure(self, ml):
        r = ml.predict(**HEALTHY)
        assert r["failure_type"] == "No Failure" and r["alert"] is False
        assert r["confidence"] == pytest.approx(1 - r["failure_probability"], abs=1e-4)

    @pytest.mark.parametrize("case, expected", [(HEAT, "Heat Dissipation Failure"), (POWER, "Power Failure"), (OVERSTRAIN, "Overstrain Failure")])
    def test_known_failure_modes_alert_with_right_label(self, ml, case, expected):
        r = ml.predict(**case)
        assert r["alert"] is True
        assert r["failure_type"] == expected

    def test_alert_and_label_never_contradict(self, ml):
        rng = np.random.default_rng(0)
        for _ in range(150):
            r = ml.predict(
                machine_type=str(rng.choice(["L", "M", "H"])), air_temp_k=float(rng.uniform(295, 305)),
                process_temp_k=float(rng.uniform(305, 314)), rotational_speed_rpm=float(rng.uniform(1100, 2900)),
                torque_nm=float(rng.uniform(3, 75)), tool_wear_min=float(rng.uniform(0, 250)))
            assert r["alert"] == (r["failure_type"] != "No Failure")

    def test_machine_type_is_case_insensitive(self, ml):
        assert ml.predict(**{**HEALTHY, "machine_type": "m"}) == ml.predict(**HEALTHY)

    def test_unknown_machine_type_raises(self, ml):
        with pytest.raises(ValueError, match="Unknown machine type"):
            ml.predict(**{**HEALTHY, "machine_type": "X"})

    def test_prediction_is_deterministic(self, ml):
        assert ml.predict(**POWER) == ml.predict(**POWER)

    def test_threshold_comes_from_the_model_artefact(self, ml, risk_model):
        assert ml.threshold == risk_model.threshold


class TestToolWearAdvisory:
    @pytest.mark.parametrize("wear, expected", [(0.0, False), (199.9, False), (200.0, True), (253.0, True)])
    def test_boundary(self, ml, wear, expected):
        assert ml.predict(**{**HEALTHY, "tool_wear_min": wear})["tool_wear_advisory"] is expected

    def test_can_be_disabled_by_the_artefact(self, risk_model, tmp_path):
        off = FailureRiskModel(risk_model.pipeline, risk_model.calibrator, risk_model.threshold, advisory_enabled=False)
        path = tmp_path / "off.pkl"
        joblib.dump(off, path)
        assert MLService(str(path)).predict(**{**HEALTHY, "tool_wear_min": 240.0})["tool_wear_advisory"] is False
