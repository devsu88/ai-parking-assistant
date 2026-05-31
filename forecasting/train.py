"""Train a Prophet model to forecast parking occupancy.

The model is well suited to this use case: it explicitly captures multiple
seasonalities (daily, weekly, yearly) plus public-holiday effects and can
predict any arbitrary future timestamp (e.g. "next Friday at 6 PM"). Its
prediction intervals also give us an honest, per-forecast confidence.

If no real history is available, a rich synthetic hourly dataset is generated
with realistic structure (see :func:`generate_synthetic_dataset`).

The persisted artifact bundles the serialized Prophet model, the configured
total number of spots, the interval width and a holdout MAE.

Run directly to (re)train::

    python forecasting/train.py
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import holidays as holidays_lib
import joblib
import numpy as np
import pandas as pd
from prophet import Prophet
from prophet.serialize import model_to_json
from sklearn.metrics import mean_absolute_error

from config import Settings, get_logger, get_settings

logger = get_logger(__name__)

TARGET = "occupied_spots"

# Quieten the very chatty Stan/Prophet backends.
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
logging.getLogger("prophet").setLevel(logging.WARNING)


def _time_of_day_fraction(hour: int, is_weekend: bool) -> float:
    """Baseline occupancy fraction (0..1) from the hour and weekend flag."""

    if is_weekend:
        # Single gentle afternoon bump (shopping/leisure), lower overall.
        return 0.20 + 0.35 * float(np.exp(-((hour - 15) ** 2) / (2 * 4.0**2)))
    # Two commuter peaks (~9h, ~17h) over a daytime plateau.
    morning = 0.45 * float(np.exp(-((hour - 9) ** 2) / (2 * 2.0**2)))
    evening = 0.42 * float(np.exp(-((hour - 17) ** 2) / (2 * 2.5**2)))
    plateau = 0.22 if 8 <= hour <= 19 else 0.04
    return plateau + morning + evening


def _opening_factor(hour: int, opening_hour: int, closing_hour: int) -> float:
    """Suppress occupancy outside opening hours (with a soft ramp at edges)."""

    if opening_hour <= hour <= closing_hour:
        return 1.0
    if hour in (opening_hour - 1, closing_hour + 1):
        return 0.4
    return 0.05  # a few cars may stay overnight


def generate_synthetic_dataset(
    settings: Settings, seed: int = 42
) -> pd.DataFrame:
    """Generate a realistic hourly occupancy dataset.

    Combines several effects to mimic a real parking lot:
    * daily + weekly demand profiles,
    * opening-hours suppression,
    * a yearly seasonal modulation,
    * a slow multiplicative growth trend,
    * public-holiday slowdowns,
    * per-day weather variability,
    * occasional event-driven evening spikes,
    * AR(1) (autocorrelated) demand noise,
    * heteroscedastic observation noise (busier hours are noisier).
    """

    rng = np.random.default_rng(seed)
    total_spots = settings.total_spots
    periods = settings.history_days * 24

    start = pd.Timestamp("2023-01-01 00:00:00")
    timestamps = pd.date_range(start=start, periods=periods, freq="h")

    years = range(start.year, timestamps[-1].year + 1)
    country_holidays = holidays_lib.country_holidays(
        settings.forecast_country, years=years
    )

    # Per-day random factors: weather (mostly mild) and rare event days.
    unique_days = pd.Series(timestamps.date).unique()
    weather = {
        d: float(np.clip(rng.normal(1.0, 0.08), 0.78, 1.12)) for d in unique_days
    }
    event_days = {d: rng.random() < 0.015 for d in unique_days}  # ~1.5% of days

    # AR(1) demand noise (autocorrelation between consecutive hours).
    phi, innov_sigma = 0.6, 0.02
    ar = np.zeros(periods)
    innovations = rng.normal(0.0, innov_sigma, periods)
    for i in range(1, periods):
        ar[i] = phi * ar[i - 1] + innovations[i]

    rows: list[dict[str, Any]] = []
    for i, ts in enumerate(timestamps):
        day = ts.date()
        is_weekend = ts.dayofweek >= 5
        is_holiday = day in country_holidays

        frac = _time_of_day_fraction(ts.hour, is_weekend)
        frac *= _opening_factor(ts.hour, settings.opening_hour, settings.closing_hour)

        # Yearly seasonality (busier in spring/autumn).
        doy = ts.dayofyear
        frac *= 1.0 + 0.10 * float(np.sin(2 * np.pi * (doy / 365.0) - 0.6))

        # Slow growth trend across the whole horizon (~ +25%).
        frac *= 1.0 + 0.25 * (i / periods)

        # Weather and holiday effects.
        frac *= weather[day]
        if is_holiday:
            frac *= 0.45

        # Occasional event days lift evening occupancy.
        if event_days[day] and 17 <= ts.hour <= 22:
            frac += 0.30

        # Autocorrelated demand noise + heteroscedastic observation noise.
        frac += ar[i]
        obs_sigma = 0.02 + 0.05 * max(frac, 0.0)
        frac += float(rng.normal(0.0, obs_sigma))

        occupied = int(np.clip(round(frac * total_spots), 0, total_spots))
        rows.append(
            {
                "timestamp": ts,
                "hour": ts.hour,
                "day_of_week": ts.dayofweek,
                "is_holiday": int(is_holiday),
                TARGET: occupied,
            }
        )

    return pd.DataFrame(rows)


def _load_or_create_dataset(settings: Settings) -> pd.DataFrame:
    path = Path(settings.dataset_path)
    if path.exists():
        logger.info("Loading existing dataset from %s", path)
        df = pd.read_csv(path, parse_dates=["timestamp"])
        return df

    logger.info("No dataset found; generating synthetic history at %s", path)
    df = generate_synthetic_dataset(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def _build_prophet(settings: Settings) -> Prophet:
    model = Prophet(
        growth="linear",
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=True,
        interval_width=settings.prophet_interval_width,
    )
    # Holidays are known in the future, so Prophet can use them for prediction.
    model.add_country_holidays(country_name=settings.forecast_country)
    return model


def train_model(settings: Settings | None = None) -> dict[str, Any]:
    """Train the Prophet model and persist it. Returns the model bundle."""

    settings = settings or get_settings()
    df = _load_or_create_dataset(settings)

    # Prophet expects columns 'ds' (datetime) and 'y' (target).
    pdf = df.rename(columns={"timestamp": "ds", TARGET: "y"})[["ds", "y"]]
    pdf["ds"] = pd.to_datetime(pdf["ds"])

    # Honest holdout: keep the last 14 days for validation. We train on the
    # remaining history and reuse that fitted model for inference (dropping two
    # weeks is negligible for a seasonal model and avoids a second fit).
    cutoff = pdf["ds"].max() - pd.Timedelta(days=14)
    train_df = pdf[pdf["ds"] <= cutoff]
    val_df = pdf[pdf["ds"] > cutoff]

    model = _build_prophet(settings)
    logger.info("Fitting Prophet on %d rows (holding out last 14 days)", len(train_df))
    model.fit(train_df)

    forecast = model.predict(val_df[["ds"]])
    preds = forecast["yhat"].clip(0, settings.total_spots).to_numpy()
    mae = float(mean_absolute_error(val_df["y"].to_numpy(), preds))
    logger.info("Validation MAE=%.2f spots", mae)

    bundle: dict[str, Any] = {
        "prophet_json": model_to_json(model),
        "total_spots": settings.total_spots,
        "interval_width": settings.prophet_interval_width,
        "metrics": {"mae": mae},
    }

    model_path = Path(settings.model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)
    logger.info("Saved Prophet model bundle to %s", model_path)
    return bundle


if __name__ == "__main__":
    train_model()
