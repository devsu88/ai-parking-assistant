"""Interpret raw CV predictions into a :class:`ParkingAvailability`.

The mapping from raw predictions to occupied/free counts is intentionally
configurable because the output schema depends on the chosen Roboflow model:

* Some models classify each spot directly (``space-empty`` / ``space-occupied``).
* Others only detect cars; in that case occupied = number of detected cars and
  free is derived from the configured ``total_spots``.
"""

from __future__ import annotations

from typing import Any

from config import Settings, get_logger, get_settings
from schemas import ParkingAvailability
from vision.roboflow_client import (
    ParkingVisionSource,
    VisionError,
    build_vision_source,
)

logger = get_logger(__name__)


class ParkingDetector:
    """Turns raw detections from a vision source into availability counts."""

    def __init__(
        self,
        source: ParkingVisionSource | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._source = source or build_vision_source(self._settings)

    def _classify(self, predictions: list[dict[str, Any]]) -> tuple[int, int]:
        """Return (occupied, free) counts from a list of predictions."""

        occupied = 0
        free = 0
        unknown = 0
        for pred in predictions:
            label = str(pred.get("class", pred.get("label", ""))).strip().lower()
            if label in self._settings.occupied_classes:
                occupied += 1
            elif label in self._settings.free_classes:
                free += 1
            else:
                unknown += 1

        if unknown:
            logger.warning(
                "%d predictions had labels outside the configured class maps", unknown
            )
        return occupied, free

    def get_availability(self) -> ParkingAvailability:
        """Run detection and return current parking availability."""

        raw = self._source.detect()
        predictions = raw.get("predictions", [])
        if not isinstance(predictions, list):
            raise VisionError("Malformed predictions: expected a list.")

        occupied, free_detected = self._classify(predictions)
        total_configured = self._settings.total_spots

        if free_detected > 0:
            # The model labels both empty and occupied spots: trust its counts.
            total = occupied + free_detected
            free = free_detected
        else:
            # The model only detects occupied spots/cars: derive free from total.
            total = max(total_configured, occupied)
            free = max(total - occupied, 0)

        availability = ParkingAvailability.from_counts(
            total=total, occupied=occupied, free=free
        )
        logger.info(
            "Parking availability: %d/%d occupied (%.0f%%)",
            availability.occupied_spots,
            availability.total_spots,
            availability.occupancy_rate * 100,
        )
        return availability
