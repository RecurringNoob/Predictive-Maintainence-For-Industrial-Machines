from datetime import datetime

from pydantic import BaseModel

from schemas.sensor import SensorReadingResponse


class PredictionResponse(BaseModel):
    id: int
    reading_id: int
    predicted_at: datetime
    failure_type: str
    confidence: float | None
    model_version: str
    failure_probability: float | None = None
    alert: bool | None = None
    tool_wear_advisory: bool | None = None

    model_config = {"from_attributes": True, "protected_namespaces": ()}


class PredictionListResponse(BaseModel):
    data: list[PredictionResponse]
    total: int


class PredictResponse(BaseModel):
    """Response for POST /predict — bundles both the stored reading and prediction."""
    reading: SensorReadingResponse
    prediction: PredictionResponse
    failure_probability: float | None = None   # calibrated P(any failure)
    alert: bool | None = None                   # failure_probability >= cost-optimal threshold
    tool_wear_advisory: bool | None = None      # worn tool: replace soon