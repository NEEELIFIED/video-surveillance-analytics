"""Detectors: people with body keypoints (YOLO pose + ByteTrack) and fire/smoke."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class PersonObs:
    track_id: int
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels
    kpts: np.ndarray | None = None  # (17, 2) COCO keypoints
    kconf: np.ndarray | None = None  # (17,) keypoint confidences


class PersonPoseTracker:
    """YOLO pose model with ByteTrack, so every person keeps the same ID across frames."""

    def __init__(self, model: str = "yolo11n-pose.pt", conf: float = 0.35, imgsz: int = 640,
                 tracker: str = "bytetrack.yaml"):
        from ultralytics import YOLO  # imported here so the rest of the package works without it

        self.model = YOLO(model)
        self.conf, self.imgsz, self.tracker = conf, imgsz, tracker

    def __call__(self, frame: np.ndarray) -> list[PersonObs]:
        result = self.model.track(frame, persist=True, tracker=self.tracker, conf=self.conf,
                                  imgsz=self.imgsz, classes=[0], verbose=False)[0]
        if result.boxes is None or result.boxes.id is None:
            return []
        boxes = result.boxes.xyxy.cpu().numpy()
        ids = result.boxes.id.int().cpu().numpy()
        kpts = kconf = None
        if result.keypoints is not None:
            kpts = result.keypoints.xy.cpu().numpy()
            if result.keypoints.conf is not None:
                kconf = result.keypoints.conf.cpu().numpy()
        people = []
        for j, (box, tid) in enumerate(zip(boxes, ids)):
            people.append(PersonObs(
                track_id=int(tid),
                box=tuple(float(v) for v in box),
                kpts=None if kpts is None else kpts[j],
                kconf=None if kconf is None else kconf[j],
            ))
        return people


class FireSmokeDetector:
    """Fire and smoke detection.

    With ``weights`` (a YOLO model trained on fire/smoke images) it runs that model. Without weights it
    falls back to a colour-and-motion heuristic: flames are bright, saturated red-to-yellow pixels that
    flicker, and smoke is grey, low-texture and moving. People are masked out so clothing doesn't trigger
    alerts, and a region must persist across several checks before it is reported.
    """

    MIN_STREAK = {"fire": 2, "smoke": 3}

    def __init__(self, weights: str | None = None, conf: float = 0.4, min_area: float = 0.002):
        self.model = None
        if weights:
            from ultralytics import YOLO

            self.model = YOLO(weights)
        self.conf, self.min_area = conf, min_area
        self.prev_gray = None
        self.streak = {"fire": 0, "smoke": 0}

    def __call__(self, frame: np.ndarray, exclude: list[tuple] | None = None) -> list[tuple[str, float, tuple]]:
        if self.model is not None:
            return self._model(frame)
        return self._heuristic(frame, exclude or [])

    def _model(self, frame):
        result = self.model(frame, conf=self.conf, verbose=False)[0]
        names = result.names
        found = []
        for box, cls, score in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.cls.cpu().numpy(),
                                   result.boxes.conf.cpu().numpy()):
            kind = str(names[int(cls)]).lower().replace("flame", "fire")
            if kind in ("fire", "smoke"):
                found.append((kind, float(score), tuple(float(v) for v in box)))
        return found

    def _heuristic(self, frame, exclude):
        height, width = frame.shape[:2]
        small = cv2.resize(frame, (width // 2, height // 2), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hue, sat, val = cv2.split(hsv)
        blue, green, red = cv2.split(small)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        if self.prev_gray is None or self.prev_gray.shape != gray.shape:
            self.prev_gray = gray
            return []
        motion = (cv2.absdiff(gray, self.prev_gray) > 10).astype(np.uint8)
        self.prev_gray = gray
        motion = cv2.dilate(motion, np.ones((7, 7), np.uint8)) > 0

        flame_colour = ((hue <= 35) | (hue >= 170)) & (sat >= 90) & (val >= 170) & (red > green) & (green >= blue)
        texture = cv2.blur(np.abs(cv2.Laplacian(gray, cv2.CV_16S, ksize=3)).astype(np.uint8), (9, 9))
        smoke_colour = (sat < 40) & (val > 90) & (val < 230) & (texture < 12)

        people = np.zeros_like(gray, dtype=bool)
        for x1, y1, x2, y2 in exclude:
            people[max(int(y1 / 2) - 4, 0):int(y2 / 2) + 4, max(int(x1 / 2) - 4, 0):int(x2 / 2) + 4] = True

        found = []
        for kind, mask, scale in (("fire", flame_colour, 1), ("smoke", smoke_colour, 5)):
            m = ((mask & motion & ~people).astype(np.uint8)) * 255
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            n, _, stats, _ = cv2.connectedComponentsWithStats(m)
            min_px = self.min_area * m.size * scale
            regions = [s for s in stats[1:n] if s[cv2.CC_STAT_AREA] >= min_px]
            self.streak[kind] = self.streak[kind] + 1 if regions else 0
            if regions and self.streak[kind] >= self.MIN_STREAK[kind]:
                for x, y, w, h, area in regions:
                    conf = float(min(0.95, 0.5 + area / (m.size * 0.02)))
                    found.append((kind, conf, (2.0 * x, 2.0 * y, 2.0 * (x + w), 2.0 * (y + h))))
        return found
