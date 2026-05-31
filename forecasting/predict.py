"""Load the trained Prophet model and forecast occupancy for a datetime.

The model is trained on demand if the artifact is missing. Unlike a plain
regressor, Prophet yields a prediction interval, so the exposed ``confidence``
is derived from how tight that interval is relative to the lot size (a narrow
interval => high confidence).
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from prophet.serialize import model_from_json

from config import Settings, get_logger, get_settings
from forecasting.train import train_model
from schemas import ParkingForecast

logger = get_logger(__name__)

logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
logging.getLogger("prophet").setLevel(logging.WARNING)

# Module-level cache so the model is loaded/deserialized only once per process.
_BUNDLE: dict[str, Any] | None = None
_MODEL = None


def _load(settings: Settings):  # type: ignore[no-untyped-def]
    global _BUNDLE, _MODEL
    if _MODEL is not None and _BUNDLE is not None:
        return _BUNDLE, _MODEL

    model_path = Path(settings.model_path)
    if not model_path.exists():
        logger.info("Model artifact missing; training a new one.")
        _BUNDLE = train_model(settings)
    else:
        logger.info("Loading model bundle from %s", model_path)
        _BUNDLE = joblib.load(model_path)

    _MODEL = model_from_json(_BUNDLE["prophet_json"])
    return _BUNDLE, _MODEL


def _confidence_from_interval(lower: float, upper: float, total: int) -> float:
    """Map a prediction interval width to a 0..1 confidence.

    Narrower interval relative to the lot size -> higher confidence.
    """

    if total <= 0:
        return 0.0
    rel_width = max(upper - lower, 0.0) / total
    return round(float(min(max(1.0 - rel_width, 0.05), 0.99)), 2)


def forecast_occupancy(
    target: datetime, settings: Settings | None = None
) -> ParkingForecast:
    """Predict occupied/free spots for ``target`` datetime."""

    settings = settings or get_settings()
    bundle, model = _load(settings)
    total_spots = int(bundle.get("total_spots", settings.total_spots))

    # Prophet requires tz-naive timestamps.
    if target.tzinfo is not None:
        target = target.replace(tzinfo=None)

    future = pd.DataFrame({"ds": [pd.Timestamp(target)]})
    forecast = model.predict(future)
    row = forecast.iloc[0]

    yhat = float(row["yhat"])
    lower = float(row["yhat_lower"])
    upper = float(row["yhat_upper"])

    occupied = int(round(min(max(yhat, 0.0), total_spots)))
    free = max(total_spots - occupied, 0)
    confidence = _confidence_from_interval(lower, upper, total_spots)

    logger.info(
        "Forecast for %s: %d occupied / %d free (yhat=%.1f, interval=[%.1f, %.1f], "
        "confidence=%.2f)",
        target.isoformat(),
        occupied,
        free,
        yhat,
        lower,
        upper,
        confidence,
    )
    return ParkingForecast(
        predicted_occupied_spots=occupied,
        predicted_free_spots=free,
        confidence=confidence,
    )
