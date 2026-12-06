from datetime import datetime

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, String, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from database import Base


class Prediction(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    reading_id: Mapped[int] = mapped_column(
        ForeignKey("sensor_readings.id", ondelete="CASCADE"), nullable=False
    )
    predicted_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), index=True
    )
    failure_type: Mapped[str] = mapped_column(String(64), nullable=False)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    model_version: Mapped[str] = mapped_column(String(16), nullable=False, default="v1")
    # Risk details (NULL on rows written before these columns existed)
    failure_probability: Mapped[float | None] = mapped_column(Float, nullable=True)   # calibrated P(any failure)
    alert: Mapped[bool | None] = mapped_column(Boolean, nullable=True)                 # >= cost-optimal threshold
    tool_wear_advisory: Mapped[bool | None] = mapped_column(Boolean, nullable=True)    # worn tool: replace soon

    reading: Mapped["SensorReading"] = relationship(back_populates="predictions")  # noqa: F821