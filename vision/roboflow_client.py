"""Thin wrapper around the Roboflow Inference SDK.

The wrapper isolates the network/SDK details behind a small ``ParkingVisionSource``
interface so the rest of the code never touches Roboflow directly. This makes it
straightforward to later swap the static-image source for a live camera feed:
just implement another ``ParkingVisionSource``.
"""

from __future__ import annotations

import json
import random
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from config import Settings, get_logger, get_settings

logger = get_logger(__name__)


def _build_roboflow_client(settings: Settings):  # type: ignore[no-untyped-def]
    """Validate config and build an ``InferenceHTTPClient``."""

    if not settings.roboflow_api_key:
        raise VisionError("ROBOFLOW_API_KEY is not set. Provide it in your .env file.")
    if not settings.roboflow_model_id:
        raise VisionError("ROBOFLOW_MODEL_ID is not set. Provide it in your .env file.")

    try:
        # Imported lazily so the package is only required at runtime.
        from inference_sdk import InferenceHTTPClient
    except ImportError as exc:  # pragma: no cover - import guard
        raise VisionError(
            "The 'inference-sdk' package is required for Roboflow inference."
        ) from exc

    logger.info(
        "Initializing Roboflow client (url=%s, model=%s)",
        settings.roboflow_api_url,
        settings.roboflow_model_id,
    )
    return InferenceHTTPClient(
        api_url=settings.roboflow_api_url,
        api_key=settings.roboflow_api_key,
    )


def _normalize_result(result: Any) -> dict[str, Any]:
    """Normalize a Roboflow inference response into a single dict."""

    if isinstance(result, list):
        # Some SDK versions return a list of results (one per image).
        result = result[0] if result else {}
    if not isinstance(result, dict):
        raise VisionError(f"Unexpected Roboflow response type: {type(result)!r}")
    return result


class VisionError(RuntimeError):
    """Raised when the vision backend fails to produce predictions."""


class ParkingVisionSource(ABC):
    """Abstract source of raw parking detections.

    Implementations return the raw prediction payload (a dict with a
    ``predictions`` list), which the detector then interprets.
    """

    @abstractmethod
    def detect(self) -> dict[str, Any]:
        """Return raw predictions for the current parking scene."""


class CachedVisionSource(ParkingVisionSource):
    """Replays a saved detection of the sample image.

    The public demo uses this so visitors do not need a Roboflow account: the
    counts come from a real Roboflow response recorded once on the sample image.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._path = Path((settings or get_settings()).cached_detection_path)

    def detect(self) -> dict[str, Any]:
        try:
            return json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise VisionError(f"Cannot read the saved detection at {self._path}: {exc}") from exc


class RoboflowImageSource(ParkingVisionSource):
    """Runs inference on a static image via the Roboflow Inference SDK."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._client = None  # lazily initialized

    def _get_client(self):  # type: ignore[no-untyped-def]
        if self._client is not None:
            return self._client

        if not self._settings.roboflow_api_key:
            raise VisionError(
                "ROBOFLOW_API_KEY is not set. Provide it in your .env file."
            )
        if not self._settings.roboflow_model_id:
            raise VisionError(
                "ROBOFLOW_MODEL_ID is not set. Provide it in your .env file."
            )

        try:
            # Imported lazily so the package is only required at runtime.
            from inference_sdk import InferenceHTTPClient
        except ImportError as exc:  # pragma: no cover - import guard
            raise VisionError(
                "The 'inference-sdk' package is required for Roboflow inference."
            ) from exc

        logger.info(
            "Initializing Roboflow client (url=%s, model=%s)",
            self._settings.roboflow_api_url,
            self._settings.roboflow_model_id,
        )
        self._client = InferenceHTTPClient(
            api_url=self._settings.roboflow_api_url,
            api_key=self._settings.roboflow_api_key,
        )
        return self._client

    def detect(self) -> dict[str, Any]:
        image_path = Path(self._settings.parking_image_path)
        if not image_path.exists():
            raise VisionError(f"Parking image not found at: {image_path}")

        client = self._get_client()
        try:
            logger.info("Running Roboflow inference on %s", image_path)
            result = client.infer(
                str(image_path), model_id=self._settings.roboflow_model_id
            )
        except Exception as exc:
            logger.exception("Roboflow inference failed")
            raise VisionError(f"Roboflow inference failed: {exc}") from exc

        return _normalize_result(result)


class RoboflowVideoSource(ParkingVisionSource):
    """Samples a frame from a video and runs Roboflow inference on it.

    This simulates a (quasi) live camera feed: depending on the configured
    strategy, each call either picks a random frame ("random") or advances
    through the footage over time ("sequential"). The selected frame is passed
    directly to Roboflow as a NumPy array (BGR, as returned by OpenCV) without
    writing temporary files.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._client = None  # lazily initialized
        self._cursor = 0  # used by the "sequential" strategy

    def _get_client(self):  # type: ignore[no-untyped-def]
        if self._client is None:
            self._client = _build_roboflow_client(self._settings)
        return self._client

    def _read_frame(self):  # type: ignore[no-untyped-def]
        import cv2

        video_path = self._settings.parking_video_path
        if not video_path or not Path(video_path).exists():
            raise VisionError(f"Parking video not found at: {video_path}")

        capture = cv2.VideoCapture(str(video_path))
        try:
            frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            if frame_count <= 0:
                raise VisionError(f"Could not read frames from video: {video_path}")

            if self._settings.video_frame_strategy == "sequential":
                fps = capture.get(cv2.CAP_PROP_FPS) or 1.0
                step = max(1, int(fps))  # advance ~1 second of footage per call
                index = self._cursor % frame_count
                self._cursor = (self._cursor + step) % frame_count
            else:  # "random"
                index = random.randint(0, frame_count - 1)

            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if not ok or frame is None:
                raise VisionError(f"Failed to read frame {index} from {video_path}")

            logger.info("Sampled frame %d/%d from video", index, frame_count)
            return frame
        finally:
            capture.release()

    def detect(self) -> dict[str, Any]:
        frame = self._read_frame()
        client = self._get_client()
        try:
            logger.info("Running Roboflow inference on sampled video frame")
            result = client.infer(frame, model_id=self._settings.roboflow_model_id)
        except Exception as exc:
            logger.exception("Roboflow inference failed")
            raise VisionError(f"Roboflow inference failed: {exc}") from exc

        return _normalize_result(result)


def build_vision_source(settings: Settings | None = None) -> ParkingVisionSource:
    """Build the configured vision source.

    Selection rules based on ``VISION_SOURCE``:
    * "video"  -> always use the video source,
    * "image"  -> always use the static image source,
    * "cached" -> replay the saved detection of the sample image (no Roboflow call),
    * "auto"   -> use the video if a valid path is configured, else the image; with no
      Roboflow key and a saved detection present, replay the saved detection.
    """

    settings = settings or get_settings()
    mode = settings.vision_source

    video_available = bool(
        settings.parking_video_path and Path(settings.parking_video_path).exists()
    )

    cache_available = Path(settings.cached_detection_path).exists()
    if mode == "cached" or (
        mode == "auto" and not settings.roboflow_api_key and cache_available
    ):
        logger.info("Using saved detection of the sample image (no Roboflow call)")
        return CachedVisionSource(settings)

    if mode == "video" or (mode == "auto" and video_available):
        logger.info("Using video vision source (strategy=%s)", settings.video_frame_strategy)
        return RoboflowVideoSource(settings)

    logger.info("Using static image vision source")
    return RoboflowImageSource(settings)
