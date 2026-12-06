"""
Integration tests for REST API endpoints.

Uses the async_client fixture from conftest.py which wires up a real FastAPI
app with an in-memory SQLite DB and stub ML model.
"""

import pytest


pytestmark = pytest.mark.asyncio


class TestHealth:
    async def test_health_ok(self, async_client):
        resp = await async_client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"


class TestReadingsEndpoints:
    async def test_list_readings_empty(self, async_client):
        resp = await async_client.get("/v1/readings")
        assert resp.status_code == 200
        body = resp.json()
        assert body["data"] == []
        assert body["total"] == 0

    async def test_latest_reading_404_when_empty(self, async_client):
        resp = await async_client.get("/v1/readings/latest")
        assert resp.status_code == 404

    async def test_create_reading(self, async_client):
        payload = {
            "machine_type": "M",
            "air_temp_k": 300.0,
            "process_temp_k": 310.0,
            "rpm": 1500.0,
            "torque_nm": 40.0,
            "tool_wear_min": 100.0,
            "source": "manual",
        }
        resp = await async_client.post("/v1/readings", json=payload)
        assert resp.status_code == 201
        body = resp.json()
        assert body["machine_type"] == "M"
        assert body["air_temp_k"] == 300.0
        assert body["source"] == "manual"
        assert isinstance(body["id"], int)

    async def test_latest_reading_after_insert(self, async_client):
        payload = {
            "machine_type": "H",
            "air_temp_k": 305.0,
            "process_temp_k": 315.0,
            "rpm": 1800.0,
            "torque_nm": 45.0,
            "tool_wear_min": 50.0,
            "source": "manual",
        }
        await async_client.post("/v1/readings", json=payload)
        resp = await async_client.get("/v1/readings/latest")
        assert resp.status_code == 200
        assert resp.json()["machine_type"] == "H"

    async def test_list_readings_after_insert(self, async_client):
        for _ in range(3):
            await async_client.post(
                "/v1/readings",
                json={
                    "machine_type": "L",
                    "air_temp_k": 298.0,
                    "process_temp_k": 308.0,
                    "rpm": 1200.0,
                    "torque_nm": 35.0,
                    "tool_wear_min": 20.0,
                    "source": "manual",
                },
            )
        resp = await async_client.get("/v1/readings")
        assert resp.status_code == 200
        assert resp.json()["total"] >= 3

    async def test_invalid_reading_rejected(self, async_client):
        resp = await async_client.post(
            "/v1/readings",
            json={
                "machine_type": "Z",   # invalid
                "air_temp_k": 300.0,
                "process_temp_k": 310.0,
                "rpm": 1500.0,
                "torque_nm": 40.0,
                "tool_wear_min": 100.0,
            },
        )
        assert resp.status_code == 422


class TestPredictEndpoint:
    async def test_predict_returns_reading_and_prediction(self, async_client):
        payload = {
            "machine_type": "M",
            "air_temp_k": 300.0,
            "process_temp_k": 310.0,
            "rpm": 1500.0,
            "torque_nm": 40.0,
            "tool_wear_min": 100.0,
            "source": "manual",
        }
        resp = await async_client.post("/v1/predict", json=payload)
        assert resp.status_code == 200
        body = resp.json()
        assert "reading" in body
        assert "prediction" in body
        assert body["prediction"]["failure_type"] == "No Failure"
        assert body["prediction"]["confidence"] is not None
        assert body["reading"]["id"] == body["prediction"]["reading_id"]

    async def test_predict_persists_prediction(self, async_client):
        payload = {
            "machine_type": "L",
            "air_temp_k": 295.0,
            "process_temp_k": 305.0,
            "rpm": 1300.0,
            "torque_nm": 38.0,
            "tool_wear_min": 80.0,
            "source": "manual",
        }
        await async_client.post("/v1/predict", json=payload)
        resp = await async_client.get("/v1/predictions/latest")
        assert resp.status_code == 200
        assert resp.json()["failure_type"] == "No Failure"

    async def test_predict_process_temp_below_air_temp_fails(self, async_client):
        resp = await async_client.post(
            "/v1/predict",
            json={
                "machine_type": "M",
                "air_temp_k": 310.0,
                "process_temp_k": 300.0,   # below air_temp — should fail
                "rpm": 1500.0,
                "torque_nm": 40.0,
                "tool_wear_min": 100.0,
                "source": "manual",
            },
        )
        assert resp.status_code == 422


class TestPredictionsEndpoints:
    async def test_list_predictions_empty(self, async_client):
        resp = await async_client.get("/v1/predictions")
        assert resp.status_code == 200
        body = resp.json()
        assert body["data"] == []
        assert body["total"] == 0

    async def test_latest_prediction_404_when_empty(self, async_client):
        resp = await async_client.get("/v1/predictions/latest")
        assert resp.status_code == 404

class TestPredictRiskFields:
    """/v1/predict regression tests: it used to crash (wrong ml.predict call and dict-vs-attribute access)."""

    HEALTHY = {"machine_type": "M", "air_temp_k": 300.0, "process_temp_k": 310.5, "rpm": 1540.0,
               "torque_nm": 40.0, "tool_wear_min": 100.0, "source": "manual"}
    POWER = {"machine_type": "M", "air_temp_k": 300.0, "process_temp_k": 310.0, "rpm": 2800.0,
             "torque_nm": 60.0, "tool_wear_min": 50.0, "source": "manual"}

    async def test_healthy_response_has_risk_fields(self, async_client):
        body = (await async_client.post("/v1/predict", json=self.HEALTHY)).json()
        assert body["alert"] is False
        assert 0.0 <= body["failure_probability"] <= 1.0
        assert body["tool_wear_advisory"] is False

    async def test_failure_is_flagged_and_persisted(self, async_client):
        resp = await async_client.post("/v1/predict", json=self.POWER)
        assert resp.status_code == 200
        body = resp.json()
        assert body["alert"] is True
        assert body["prediction"]["failure_type"] == "Power Failure"
        assert body["prediction"]["model_version"]
        latest = (await async_client.get("/v1/predictions/latest")).json()
        assert latest["failure_type"] == "Power Failure"

    async def test_worn_tool_sets_advisory(self, async_client):
        body = (await async_client.post("/v1/predict", json={**self.HEALTHY, "tool_wear_min": 230.0})).json()
        assert body["tool_wear_advisory"] is True

    async def test_reading_and_prediction_are_linked(self, async_client):
        body = (await async_client.post("/v1/predict", json=self.HEALTHY)).json()
        assert body["reading"]["id"] == body["prediction"]["reading_id"]


class TestRiskFieldsPersisted:
    """The dashboard reads alert / failure_probability / tool_wear_advisory from the stored prediction."""

    POWER = TestPredictRiskFields.POWER
    HEALTHY = TestPredictRiskFields.HEALTHY

    async def test_latest_prediction_carries_risk_fields(self, async_client):
        await async_client.post("/v1/predict", json=self.POWER)
        latest = (await async_client.get("/v1/predictions/latest")).json()
        assert latest["alert"] is True
        assert 0.0 <= latest["failure_probability"] <= 1.0
        assert latest["tool_wear_advisory"] is False

    async def test_status_exposes_risk_fields(self, async_client):
        await async_client.post("/v1/predict", json=self.POWER)
        body = (await async_client.get("/v1/status")).json()
        assert body["status"] in {"Warning", "Attention Required"}
        assert body["alert"] is True and body["failure_probability"] > 0

    async def test_worn_tool_on_healthy_machine_escalates_status(self, async_client):
        await async_client.post("/v1/predict", json={**self.HEALTHY, "tool_wear_min": 230.0})
        body = (await async_client.get("/v1/status")).json()
        assert body["tool_wear_advisory"] is True
        assert body["status"] == "Attention Required"

    async def test_healthy_machine_reports_healthy(self, async_client):
        await async_client.post("/v1/predict", json=self.HEALTHY)
        body = (await async_client.get("/v1/status")).json()
        assert body["status"] == "Healthy" and body["alert"] is False

    async def test_rows_written_before_the_columns_existed_still_serialise(self, async_client, db_session):
        from sqlalchemy import text
        await async_client.post("/v1/predict", json=self.HEALTHY)
        await db_session.execute(text("UPDATE predictions SET failure_probability = NULL, alert = NULL, tool_wear_advisory = NULL"))
        await db_session.commit()
        resp = await async_client.get("/v1/predictions/latest")
        assert resp.status_code == 200
        assert resp.json()["alert"] is None and resp.json()["failure_probability"] is None
        assert (await async_client.get("/v1/status")).status_code == 200



class TestLatestIsDeterministic:
    """Two predictions in the same second tie on predicted_at (SQLite has 1 s resolution): the newest id must win."""

    HEALTHY = TestPredictRiskFields.HEALTHY
    POWER = TestPredictRiskFields.POWER

    async def test_latest_and_status_follow_the_newest_prediction(self, async_client):
        await async_client.post("/v1/predict", json=self.POWER)
        await async_client.post("/v1/predict", json=self.HEALTHY)
        assert (await async_client.get("/v1/predictions/latest")).json()["failure_type"] == "No Failure"
        assert (await async_client.get("/v1/status")).json()["status"] == "Healthy"
        await async_client.post("/v1/predict", json=self.POWER)
        assert (await async_client.get("/v1/status")).json()["alert"] is True
