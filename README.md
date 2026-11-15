# AI Parking Assistant

![Chat answering an availability question and a forecast (demo mode)](docs/chat.png)

A conversational AI assistant that answers questions about parking:

- Current availability ("Are there any free spots right now?")
- How many spots are free / occupied
- Future occupancy forecasts ("Will there be parking tomorrow at 9 AM?")

It is built as a **LangGraph ReAct-style agent** with **tool calling**, using:

- **OpenAI** (`gpt-4o-mini` by default, set with `OPENAI_MODEL`) as the reasoning LLM
- **Roboflow Inference SDK** for real-time availability from a parking image
- **Prophet** for occupancy forecasting (rich synthetic training data)
- **Gradio** for the chat UI

## Architecture

```
User -> Gradio UI -> LangGraph agent ──┬─> ParkingAvailabilityTool -> Roboflow CV
                                       └─> ParkingForecastTool      -> Prophet model
```

The agent decides autonomously which tool to call:

- Real-time questions -> `ParkingAvailabilityTool` (Roboflow inference on a snapshot)
- Future questions     -> `ParkingForecastTool` (Prophet prediction for any datetime)

### Project structure

```text
ai-parking-assistant/
├── app.py                  # entrypoint: ensures model, launches Gradio
├── config.py               # env-based settings + logging
├── schemas.py              # Pydantic models (tool contracts)
├── agent/                  # LangGraph graph, nodes, prompts
├── tools/                  # LangChain tools
├── vision/                 # Roboflow client + parking detector
├── forecasting/            # synthetic data, training, prediction
├── data/                   # sample image + synthetic dataset
└── ui/                     # Gradio app
```

## Demo mode (no vision account)

With no `ROBOFLOW_API_KEY`, the app replays `data/sample_detection.json`, a real Roboflow response recorded once
for `data/parking_sample.jpg` (or force it with `VISION_SOURCE=cached`). This lets anyone try the agent with only an
OpenAI key. Set the Roboflow variables to run live detection instead.

The OpenAI key can also be typed into the chat's *Additional Inputs*. It is passed to the agent for that request
only and is never stored or logged, which is what a hosted demo needs; when the field is empty the key from `.env`
is used. A hosted demo is not set up yet.

## Setup

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
# 1. Install dependencies
uv sync

# 2. Configure environment
cp .env.example .env
# then edit .env with your OPENAI_API_KEY, ROBOFLOW_API_KEY and ROBOFLOW_MODEL_ID
```

### Roboflow class mapping

The detector maps raw predictions to occupied/free counts using configurable
class lists (`OCCUPIED_CLASSES` / `FREE_CLASSES` in `.env`). Adjust them to match
your model's labels:

- If your model classifies spots (`space-empty` / `space-occupied`), counts come
  directly from predictions.
- If your model only detects cars, occupied = detected cars and free is derived
  from `PARKING_TOTAL_SPOTS`.

### Vision source (image vs video)

To make the prototype more realistic, the availability tool can sample frames
from a video instead of using a single static image, simulating a live feed:

- `VISION_SOURCE=auto` (default): use the video if `PARKING_VIDEO_PATH` exists,
  otherwise fall back to `PARKING_IMAGE_PATH`.
- `VISION_SOURCE=image` / `video`: force a specific source.
- `VIDEO_FRAME_STRATEGY=random` (default): pick a random frame on each query, so
  occupancy varies over time. `sequential` advances through the footage
  (~1 second per call), simulating a live feed.

The sample video is not included in the repository (stock-footage licence): put your own
file in `data/` and point `PARKING_VIDEO_PATH` at it. Frames are read with OpenCV and passed
directly to Roboflow as NumPy arrays (no temp files). The source is selected behind the `ParkingVisionSource` interface,
so swapping a real camera stream later is straightforward.

## Usage

```bash
# (optional) train the forecasting model explicitly; app.py also does this on first run
uv run python forecasting/train.py

# launch the chat UI
uv run python app.py
```

Then open the local URL printed by Gradio.

## Example questions

- "Are there any free parking spots right now?"
- "How many spots are available?"
- "How many spots are occupied?"
- "Will there be free spots tomorrow at 9 AM?"
- "What is the expected parking occupancy next Friday at 6 PM?"

## Forecasting model

The forecaster is a **Prophet** model trained on a rich synthetic hourly history
(generated in `forecasting/train.py` if no real data is present). The synthetic
data combines daily/weekly/yearly demand profiles, opening hours, a growth
trend, public holidays, per-day weather variability, occasional event spikes and
autocorrelated (AR(1)) noise.

Prophet is a good fit here because:

- it predicts arbitrary future timestamps (e.g. "next Friday at 6 PM"),
- it models multiple seasonalities and public holidays explicitly,
- it produces prediction intervals, giving an honest per-forecast confidence.

The exposed `confidence` is derived from the width of Prophet's prediction
interval relative to the lot size (narrower interval => higher confidence).

## Tests

```bash
uv run pytest
```

The tests cover how raw detections become occupied/free counts (including models that only detect
cars, unknown labels and malformed output). The vision source is faked, so they need no API key.
CI runs lint and tests on every push.

## Limitations

- The "live" feed is simulated: the demo samples frames from a still image or a video, not from a camera.
- The forecaster is trained on **synthetic** history, so its predictions show how the system works,
  not real parking demand. Plugging in real counts means replacing `data/synthetic_parking_history.csv`.
- Counting depends on the Roboflow model's labels; `OCCUPIED_CLASSES` / `FREE_CLASSES` must match them.
- The forecasting and agent paths have no automated tests yet; only the vision counting does.

## Notes

- The forecasting model is trained automatically on first run; this can take a
  short while (Prophet fitting). Subsequent runs load the saved artifact.
- The Roboflow client is hidden behind an abstract `ParkingVisionSource`, so the
  static-image source can later be swapped for a live camera feed.
```
