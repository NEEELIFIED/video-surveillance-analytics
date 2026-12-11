"""Process a video end to end: detect, track, raise events, draw, and save results."""
from __future__ import annotations

import json
import pathlib
import shutil
import subprocess
from typing import Callable

import cv2
import pandas as pd

from . import draw
from .config import Settings
from .detectors import FireSmokeDetector, PersonPoseTracker
from .events import EventEngine


def _ffmpeg() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def to_h264(src: pathlib.Path, dst: pathlib.Path) -> pathlib.Path:
    """Re-encode to H.264 so browsers can play it. Returns the original if ffmpeg is unavailable."""
    exe = _ffmpeg()
    if exe is None:
        return src
    cmd = [exe, "-y", "-loglevel", "error", "-i", str(src), "-c:v", "libx264", "-preset", "veryfast",
           "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)]
    if subprocess.run(cmd, check=False).returncode == 0:
        src.unlink(missing_ok=True)
        return dst
    return src


def process_video(source: str | pathlib.Path, out_dir: str | pathlib.Path, settings: Settings | None = None,
                  progress: Callable[[int, int], None] | None = None) -> dict:
    settings = settings or Settings()
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if settings.max_frames:
        total = min(total, settings.max_frames) if total > 0 else settings.max_frames

    tracker = PersonPoseTracker(settings.pose_model, settings.conf, settings.imgsz)
    hazard_detector = FireSmokeDetector(settings.fire_model, min_area=settings.fire_min_area)
    engine = EventEngine(settings, fps, width, height)
    zone_layer = draw.zone_layer(engine.zone, (height, width, 3)) if engine.zone is not None else None

    raw_path = out_dir / "annotated_raw.mp4"
    writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    hazards: list[tuple] = []
    frame_idx = 0
    while True:
        if settings.max_frames and frame_idx >= settings.max_frames:
            break
        ok, frame = cap.read()
        if not ok:
            break
        people = tracker(frame)
        check_hazards = frame_idx % settings.fire_every == 0
        if check_hazards:
            hazards = hazard_detector(frame, [p.box for p in people])
        engine.update(frame_idx, people, hazards if check_hazards else [])

        if zone_layer is not None:
            draw.draw_zone(frame, engine.zone, zone_layer)
        t = frame_idx / fps
        for p in people:
            st = engine.tracks[p.track_id]
            recent_alert = any(t - at < 2.0 for kind, at in st.last_alert.items())
            if st.posture == "lying" or recent_alert:
                color = draw.RED
            elif st.in_zone:
                color = draw.ORANGE
            else:
                color = draw.GREEN
            draw.draw_person(frame, p, st, color)
        for kind, conf, box in hazards:
            draw.draw_hazard(frame, kind, conf, box)
        recent = [e for e in engine.events if t - e.time_s < 3.0]
        draw.draw_hud(frame, t, len(people), recent)
        writer.write(frame)
        frame_idx += 1
        if progress:
            progress(frame_idx, total)
    writer.release()
    cap.release()

    video = to_h264(raw_path, out_dir / "annotated.mp4")
    events = pd.DataFrame([e.to_dict() for e in engine.events],
                          columns=["time_s", "frame", "type", "track_id", "detail", "severity"])
    timeline = pd.DataFrame(engine.timeline)
    summary = engine.summary()
    events.to_csv(out_dir / "events.csv", index=False)
    timeline.to_csv(out_dir / "timeline.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return {"video": video, "events": events, "timeline": timeline, "summary": summary}
