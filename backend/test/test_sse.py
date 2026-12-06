"""The live stream must carry the same risk fields the REST API returns (the dashboard merges both)."""
import json
from datetime import datetime
from types import SimpleNamespace

import pytest

from services.sse_manager import SSEManager

pytestmark = pytest.mark.asyncio


def prediction(**kw):
    base = dict(id=7, reading_id=3, predicted_at=datetime(2026, 1, 1, 12, 0, 0), failure_type="Power Failure",
                confidence=0.87, model_version="v1", failure_probability=0.87, alert=True, tool_wear_advisory=False)
    return SimpleNamespace(**{**base, **kw})


def parse(message: str) -> tuple[str, dict]:
    event_line, data_line = message.strip().split("\n")[:2]
    return event_line.removeprefix("event: "), json.loads(data_line.removeprefix("data: "))


async def test_prediction_event_includes_risk_fields():
    mgr = SSEManager()
    q = mgr.connect()
    await mgr.broadcast_prediction(prediction())
    event, data = parse(q.get_nowait())
    assert event == "prediction"
    assert data["failure_probability"] == 0.87 and data["alert"] is True and data["tool_wear_advisory"] is False
    assert data["predicted_at"] == "2026-01-01T12:00:00"


async def test_legacy_predictions_without_risk_fields_serialise_as_null():
    mgr = SSEManager()
    q = mgr.connect()
    await mgr.broadcast_prediction(prediction(failure_probability=None, alert=None, tool_wear_advisory=None))
    _, data = parse(q.get_nowait())
    assert data["alert"] is None and data["failure_probability"] is None


async def test_every_connected_client_receives_the_event():
    mgr = SSEManager()
    queues = [mgr.connect() for _ in range(3)]
    await mgr.broadcast_prediction(prediction())
    assert all(not q.empty() for q in queues)
