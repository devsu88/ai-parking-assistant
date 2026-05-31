"""Pydantic models shared across vision, forecasting and tools.

These models define the contract for tool inputs/outputs so the data shape is
validated and self-documenting.
"""

from __future__ import annotations

import datetime as _datetime

from pydantic import BaseModel, Field, field_validator


class ParkingAvailability(BaseModel):
    """Current parking availability derived from the CV system."""

    total_spots: int = Field(..., ge=0, description="Total number of parking spots.")
    occupied_spots: int = Field(..., ge=0, description="Currently occupied spots.")
    free_spots: int = Field(..., ge=0, description="Currently free spots.")
    occupancy_rate: float = Field(
        ..., ge=0.0, le=1.0, description="occupied / total, rounded to 2 decimals."
    )

    @classmethod
    def from_counts(cls, total: int, occupied: int, free: int) -> "ParkingAvailability":
        """Build an instance from raw counts, computing the occupancy rate."""

        total = max(total, 0)
        rate = round(occupied / total, 2) if total > 0 else 0.0
        return cls(
            total_spots=total,
            occupied_spots=occupied,
            free_spots=free,
            occupancy_rate=rate,
        )


class ForecastInput(BaseModel):
    """Input for the forecasting tool: a future datetime."""

    datetime: _datetime.datetime = Field(
        ..., description="Target datetime (ISO 8601)."
    )

    @field_validator("datetime", mode="before")
    @classmethod
    def _parse_datetime(cls, value: object) -> object:
        # Accept ISO strings; pydantic handles parsing, but we normalise a few
        # common variants (e.g. trailing 'Z') to be forgiving with LLM output.
        if isinstance(value, str):
            cleaned = value.strip().replace("Z", "+00:00")
            return cleaned
        return value


class ParkingForecast(BaseModel):
    """Predicted parking occupancy for a future datetime."""

    predicted_occupied_spots: int = Field(..., ge=0)
    predicted_free_spots: int = Field(..., ge=0)
    confidence: float = Field(..., ge=0.0, le=1.0)
