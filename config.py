"""Centralized configuration and logging for the AI Parking Assistant.

All runtime settings are loaded from environment variables (via a local ``.env``
file when present). Keeping configuration in one place makes the rest of the
codebase free of ``os.getenv`` calls and easy to test.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field

# Project root: directory containing this file.
ROOT_DIR = Path(__file__).resolve().parent

# Load variables from a local .env file if it exists. Existing environment
# variables always take precedence (override=False).
load_dotenv(ROOT_DIR / ".env", override=False)


def _get_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


class Settings(BaseModel):
    """Typed application settings sourced from environment variables."""

    # --- LLM (OpenAI) ---
    openai_api_key: str | None = Field(default=None)
    openai_model: str = Field(default="gpt-4o-mini")

    # --- Roboflow (Computer Vision) ---
    roboflow_api_key: str | None = Field(default=None)
    roboflow_model_id: str | None = Field(default=None)
    roboflow_api_url: str = Field(default="https://detect.roboflow.com")

    # --- Parking domain ---
    # Total number of physical spots in the monitored lot. Used both to derive
    # free spots when the CV model only detects cars, and to bound forecasts.
    total_spots: int = Field(default=50)

    # Path to the static parking snapshot used for inference in the prototype.
    parking_image_path: Path = Field(default=ROOT_DIR / "data" / "parking_sample.jpg")

    # Optional video footage used to simulate a (quasi) live feed by sampling
    # frames. When set and present, it can be used instead of the static image.
    parking_video_path: Path | None = Field(default=None)

    # Which vision source to use: "auto" (video if available, else image; or the
    # saved detection below when no Roboflow key is set), "image", "video" or "cached".
    vision_source: str = Field(default="auto")

    # Saved Roboflow response for the sample image. Used by the public demo so
    # visitors do not need a Roboflow key.
    cached_detection_path: Path = Field(default=ROOT_DIR / "data" / "sample_detection.json")

    # Frame selection strategy for the video source: "random" (a random frame
    # per query, simulating changing conditions) or "sequential" (advance one
    # step per call, simulating a live feed over time).
    video_frame_strategy: str = Field(default="random")

    # Class names (lowercase) the CV model uses to label spots. The detector
    # uses these to map raw predictions to occupied/free counts. Comma-separated
    # via env, e.g. OCCUPIED_CLASSES="space-occupied,car".
    occupied_classes: tuple[str, ...] = Field(
        default=("space-occupied", "occupied", "filled", "car", "vehicle")
    )
    free_classes: tuple[str, ...] = Field(
        default=("space-empty", "empty", "free", "available", "space-free")
    )

    # --- Forecasting ---
    model_path: Path = Field(default=ROOT_DIR / "forecasting" / "model.pkl")
    dataset_path: Path = Field(
        default=ROOT_DIR / "data" / "synthetic_parking_history.csv"
    )
    # Country used for holiday effects (synthetic data + Prophet holidays).
    forecast_country: str = Field(default="IT")
    # Lot opening hours (24h clock); outside this window occupancy is near zero.
    opening_hour: int = Field(default=6)
    closing_hour: int = Field(default=23)
    # Days of synthetic history to generate (>= 2 years lets Prophet learn
    # yearly seasonality).
    history_days: int = Field(default=730)
    # Prophet prediction interval width (used to derive a real confidence).
    prophet_interval_width: float = Field(default=0.8)

    # --- Logging ---
    log_level: str = Field(default="INFO")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Build (and cache) the :class:`Settings` instance from the environment."""

    def _csv(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
        raw = os.getenv(name)
        if not raw:
            return default
        return tuple(item.strip().lower() for item in raw.split(",") if item.strip())

    return Settings(
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        roboflow_api_key=os.getenv("ROBOFLOW_API_KEY"),
        roboflow_model_id=os.getenv("ROBOFLOW_MODEL_ID"),
        roboflow_api_url=os.getenv("ROBOFLOW_API_URL", "https://detect.roboflow.com"),
        total_spots=int(os.getenv("PARKING_TOTAL_SPOTS", "50")),
        parking_image_path=Path(
            os.getenv("PARKING_IMAGE_PATH", str(ROOT_DIR / "data" / "parking_sample.jpg"))
        ),
        parking_video_path=(
            Path(os.environ["PARKING_VIDEO_PATH"])
            if os.getenv("PARKING_VIDEO_PATH")
            else None
        ),
        vision_source=os.getenv("VISION_SOURCE", "auto").strip().lower(),
        cached_detection_path=Path(
            os.getenv(
                "CACHED_DETECTION_PATH", str(ROOT_DIR / "data" / "sample_detection.json")
            )
        ),
        video_frame_strategy=os.getenv("VIDEO_FRAME_STRATEGY", "random").strip().lower(),
        occupied_classes=_csv(
            "OCCUPIED_CLASSES",
            ("space-occupied", "occupied", "filled", "car", "vehicle"),
        ),
        free_classes=_csv(
            "FREE_CLASSES",
            ("space-empty", "empty", "free", "available", "space-free"),
        ),
        model_path=Path(
            os.getenv("MODEL_PATH", str(ROOT_DIR / "forecasting" / "model.pkl"))
        ),
        dataset_path=Path(
            os.getenv(
                "DATASET_PATH", str(ROOT_DIR / "data" / "synthetic_parking_history.csv")
            )
        ),
        forecast_country=os.getenv("FORECAST_COUNTRY", "IT"),
        opening_hour=int(os.getenv("OPENING_HOUR", "6")),
        closing_hour=int(os.getenv("CLOSING_HOUR", "23")),
        history_days=int(os.getenv("HISTORY_DAYS", "730")),
        prophet_interval_width=float(os.getenv("PROPHET_INTERVAL_WIDTH", "0.8")),
        log_level=os.getenv("LOG_LEVEL", "INFO"),
    )


_LOGGING_CONFIGURED = False


def configure_logging() -> None:
    """Configure root logging once, idempotently."""

    global _LOGGING_CONFIGURED
    if _LOGGING_CONFIGURED:
        return
    settings = get_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )
    _LOGGING_CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a module logger, ensuring logging is configured first."""

    configure_logging()
    return logging.getLogger(name)
