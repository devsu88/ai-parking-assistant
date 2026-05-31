"""LangChain tool exposing current parking availability from the CV system."""

from __future__ import annotations

from typing import Any

from langchain_core.tools import tool

from config import get_logger
from vision.parking_detector import ParkingDetector
from vision.roboflow_client import VisionError

logger = get_logger(__name__)

# A single detector instance is reused across calls (lazy Roboflow client).
_detector = ParkingDetector()


@tool("ParkingAvailabilityTool")
def parking_availability_tool() -> dict[str, Any]:
    """Get the CURRENT, real-time parking availability from the camera system.

    Use this for questions about the parking situation *right now*: whether there
    are free spots, how many are available, or how many are occupied.

    Returns a dict with total_spots, occupied_spots, free_spots and occupancy_rate.
    """

    try:
        availability = _detector.get_availability()
        return availability.model_dump()
    except VisionError as exc:
        logger.error("Availability tool failed: %s", exc)
        return {"error": str(exc)}
    except Exception as exc:  # noqa: BLE001 - never crash the agent loop
        logger.exception("Unexpected error in availability tool")
        return {"error": f"Unexpected error: {exc}"}
