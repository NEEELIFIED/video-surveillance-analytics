"""Settings for detection and alerts."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Settings:
    pose_model: str = "yolo11n-pose.pt"  # detects people and their 17 body keypoints
    fire_model: str | None = None  # optional YOLO weights trained on fire/smoke images
    conf: float = 0.25
    imgsz: int = 960  # raise to 1280 for small, distant people
    zone: list[tuple[float, float]] | None = None  # restricted zone, x,y in 0-1 image coordinates
    loiter_seconds: float = 8.0  # alert when someone stays in the zone this long
    run_speed: float = 1.5  # body heights per second that counts as running
    rapid_motion: float = 1.6  # limb movement (body heights per second) that counts as rapid movement
    fall_angle: float = 60.0  # torso angle from vertical, in degrees, that counts as lying down
    fall_confirm_seconds: float = 0.6  # how long someone must stay down before a fall alert
    fire_every: int = 2  # run fire/smoke detection every n frames
    fire_min_area: float = 0.002  # smallest flame region, as a share of the frame
    alert_cooldown: float = 5.0  # seconds before repeating an alert (or before a hazard counts as new)
    max_frames: int | None = None
