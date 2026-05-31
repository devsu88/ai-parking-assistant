"""Application entrypoint: ensure the model exists and launch the Gradio UI."""

from __future__ import annotations

from pathlib import Path

import gradio as gr

from config import configure_logging, get_logger, get_settings
from forecasting.train import train_model
from ui.gradio_app import build_ui

logger = get_logger(__name__)


def _ensure_model() -> None:
    """Train the forecasting model on first run if the artifact is missing."""

    settings = get_settings()
    if not Path(settings.model_path).exists():
        logger.info("Forecasting model not found; training now (first run).")
        train_model(settings)


def main() -> None:
    configure_logging()
    _ensure_model()
    demo = build_ui()
    logger.info("Launching Gradio UI.")
    # In Gradio 6 the theme is provided at launch time.
    demo.launch(theme=gr.themes.Soft())


if __name__ == "__main__":
    main()
