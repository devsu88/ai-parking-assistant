"""LangChain tool exposing parking occupancy forecasts for a future datetime."""

from __future__ import annotations

from typing import Any

from langchain_core.tools import tool

from config import get_logger
from forecasting.predict import forecast_occupancy
from schemas import ForecastInput

logger = get_logger(__name__)


@tool("ParkingForecastTool", args_schema=ForecastInput)
def parking_forecast_tool(datetime: str) -> dict[str, Any]:
    """Forecast parking occupancy for a FUTURE date and time.

    Use this for questions about whether spots will be available later, e.g.
    "tomorrow at 9 AM" or "next Friday at 6 PM". Pass the target moment as an
    ISO 8601 string (e.g. "2026-08-10T09:00:00").

    Returns a dict with predicted_occupied_spots, predicted_free_spots and
    confidence.
    """

    try:
        # ForecastInput parses/normalizes the incoming datetime string.
        parsed = ForecastInput(datetime=datetime)
        result = forecast_occupancy(parsed.datetime)
        return result.model_dump()
    except Exception as exc:  # noqa: BLE001 - never crash the agent loop
        logger.exception("Forecast tool failed")
        return {"error": f"Forecast failed: {exc}"}
