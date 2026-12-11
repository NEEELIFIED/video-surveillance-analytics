# 🛰️ Sentinel Lite: video analytics for CCTV footage

Sentinel Lite turns CCTV-style video into alerts:
- It detects and tracks people.
- It reads their posture from body keypoints to spot falls and unusual movement.
- It watches a restricted zone for intrusion and loitering.
- It flags fire and smoke.

Each run writes an annotated video, an event log and a summary. A Streamlit dashboard is included.

![Demo](assets/demo.gif)

*The sample clip is OpenCV's public pedestrian test video. A synthetic flame appears after 10 seconds to test the fire alert.*

## Features

| Feature | How it works |
|---|---|
| Person detection and tracking | A YOLO11 pose model (Ultralytics) with ByteTrack, so each person keeps the same ID across frames |
| Fall detection | Torso angle from the shoulder and hip keypoints. A fall means going from upright to lying down within 2 s and staying down for at least 0.6 s |
| Running and rapid movement | Whole-body speed and limb movement, measured in body heights per second and smoothed over time |
| Zone intrusion and loitering | Checks whether a person's foot point is inside a polygon zone. Loitering is flagged after N seconds, and a 1 s grace period ignores jitter at the zone's edge |
| Fire and smoke | Your own YOLO weights (a training script is included), or a built-in colour-and-motion flame detector. It masks out people and only reports regions that persist |
| Outputs | Annotated H.264 video, `events.csv`, `timeline.csv` and `summary.json` |

![Dashboard](assets/screenshot_dashboard.png)

## Results on the sample clip

These numbers cover the first 30 seconds (300 frames) at 1280 px detection resolution, CPU only:

- 20 people tracked, up to 8 on screen at once.
- 18 zone entries and 6 loitering alerts on the marked road area.
- The synthetic flame was caught with a single alert (one alert per fire episode).
- Processing took about 0.26 s per frame on a 2-core CPU. A GPU, or 640 px resolution for close-up cameras, makes it real time.

## Quick start

```bash
git clone https://github.com/NEEELIFIED/video-surveillance-analytics.git
cd video-surveillance-analytics
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python scripts/download_sample.py   # OpenCV's sample pedestrian clip
python scripts/make_demo_clip.py    # adds a synthetic flame for testing
streamlit run app.py
```

Or from the command line:

```bash
python -m sentinel.cli --source samples/demo_with_flame.mp4 \
  --zone "0.5,0.33;0.97,0.33;0.97,0.6;0.5,0.6" --imgsz 1280 --max-frames 300
```

The first run downloads the YOLO11 pose weights (about 6 MB).

## Train a fire and smoke model

The built-in flame detector is a heuristic for demos. For real cameras, fine-tune a small YOLO model on a public fire and smoke dataset such as [D-Fire](https://github.com/gaiasd/DFireDataset), then pass the weights:

```bash
python scripts/train_fire_smoke.py --data path/to/data.yaml --epochs 50
python -m sentinel.cli --source clip.mp4 --fire-weights runs/fire_smoke/weights/best.pt
```

## Project structure

| File | What's inside |
|---|---|
| `sentinel/detectors.py` | Person and keypoint tracking (YOLO11 pose with ByteTrack), fire and smoke detection |
| `sentinel/events.py` | Event engine: falls, running, rapid movement, zone intrusion, loitering, hazards, cooldowns |
| `sentinel/geometry.py` | Zone parsing, point-in-polygon, foot point, torso angle |
| `sentinel/draw.py` | Skeletons, boxes, zone overlay and on-screen alert panel |
| `sentinel/pipeline.py` | Frame loop, annotated video (re-encoded to H.264), CSV and JSON outputs |
| `sentinel/cli.py` | Command line interface |
| `app.py` | Streamlit dashboard |
| `tests/` | Geometry, event logic and flame-detector tests (no model download needed) |

## Limitations

- People counts are tracker IDs, so a person who is hidden for a while can come back with a new ID.
- The colour-and-motion flame detector is for demos, and its smoke detection is experimental. Use trained weights in production.
- Fall and movement thresholds depend on camera angle and frame rate. You can tune them in the dashboard.

## Tests

```bash
pytest
```

## License

AGPL-3.0, because the project builds on Ultralytics YOLO, which is AGPL-3.0.
