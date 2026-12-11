"""Small geometry helpers: zones, foot points and torso angle."""
from __future__ import annotations

import numpy as np

# COCO keypoint indices
L_SHOULDER, R_SHOULDER, L_HIP, R_HIP = 5, 6, 11, 12


def parse_zone(text: str) -> list[tuple[float, float]]:
    """Parse '0.1,0.5; 0.5,0.5; 0.5,0.9' into [(x, y), ...] with values between 0 and 1."""
    points = []
    for part in text.replace("|", ";").split(";"):
        part = part.strip()
        if not part:
            continue
        x, y = (float(v) for v in part.split(","))
        if not (0 <= x <= 1 and 0 <= y <= 1):
            raise ValueError(f"Zone point {part!r} is outside 0-1")
        points.append((x, y))
    if len(points) < 3:
        raise ValueError("A zone needs at least 3 points")
    return points


def to_pixels(polygon: list[tuple[float, float]], width: int, height: int) -> np.ndarray:
    return np.array([[x * width, y * height] for x, y in polygon], dtype=np.float32)


def point_in_polygon(x: float, y: float, polygon: np.ndarray) -> bool:
    """Ray casting test."""
    inside = False
    j = len(polygon) - 1
    for i in range(len(polygon)):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi:
            inside = not inside
        j = i
    return inside


def foot_point(box: tuple[float, float, float, float]) -> tuple[float, float]:
    """Bottom centre of a person's box: where they stand."""
    x1, _, x2, y2 = box
    return (x1 + x2) / 2, y2


def torso_angle(kpts: np.ndarray, kconf: np.ndarray, min_conf: float = 0.3) -> float | None:
    """Angle of the shoulder-to-hip line from vertical, in degrees: 0 is upright, 90 is lying flat."""
    shoulders = [kpts[i] for i in (L_SHOULDER, R_SHOULDER) if kconf[i] >= min_conf]
    hips = [kpts[i] for i in (L_HIP, R_HIP) if kconf[i] >= min_conf]
    if not shoulders or not hips:
        return None
    s = np.mean(shoulders, axis=0)
    h = np.mean(hips, axis=0)
    return float(np.degrees(np.arctan2(abs(h[0] - s[0]), abs(h[1] - s[1]) + 1e-9)))
