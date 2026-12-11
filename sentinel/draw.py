"""Overlays for the annotated video."""
from __future__ import annotations

import cv2
import numpy as np

SKELETON = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12),
            (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6)]
GREEN, ORANGE, RED, GREY, WHITE = (90, 200, 90), (0, 165, 255), (40, 40, 230), (170, 170, 170), (255, 255, 255)
SEVERITY_COLOR = {"critical": RED, "warning": ORANGE, "info": (230, 160, 60)}
FONT = cv2.FONT_HERSHEY_SIMPLEX


def label(frame, text, org, color, scale=0.45):
    (tw, th), _ = cv2.getTextSize(text, FONT, scale, 1)
    x, y = int(org[0]), max(int(org[1]), th + 6)
    cv2.rectangle(frame, (x, y - th - 6), (x + tw + 6, y + 2), color, -1)
    cv2.putText(frame, text, (x + 3, y - 3), FONT, scale, WHITE, 1, cv2.LINE_AA)


def zone_layer(zone_px: np.ndarray, shape) -> np.ndarray:
    """Draw the zone fill once; it is blended into every frame."""
    layer = np.zeros(shape, np.uint8)
    cv2.fillPoly(layer, [zone_px.astype(np.int32)], ORANGE)
    return layer


def draw_zone(frame, zone_px, layer):
    cv2.addWeighted(layer, 0.22, frame, 1.0, 0, dst=frame)
    cv2.polylines(frame, [zone_px.astype(np.int32)], True, ORANGE, 2, cv2.LINE_AA)


def draw_person(frame, person, state, color):
    x1, y1, x2, y2 = (int(v) for v in person.box)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
    if person.kpts is not None and person.kconf is not None:
        for a, b in SKELETON:
            if person.kconf[a] > 0.4 and person.kconf[b] > 0.4:
                pa = (int(person.kpts[a][0]), int(person.kpts[a][1]))
                pb = (int(person.kpts[b][0]), int(person.kpts[b][1]))
                cv2.line(frame, pa, pb, color, 2, cv2.LINE_AA)
    label(frame, f"#{person.track_id} {state.posture}", (x1, y1 - 2), color)


def draw_hazard(frame, kind, conf, box):
    x1, y1, x2, y2 = (int(v) for v in box)
    color = RED if kind == "fire" else GREY
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
    label(frame, f"{kind.upper()} {conf:.2f}", (x1, y1 - 2), color)


def draw_hud(frame, t, people, recent_events):
    lines = [f"{t:6.1f}s   people: {people}"] + [
        f"{e.type.replace('_', ' ')}{'' if e.track_id is None else f' #{e.track_id}'}" for e in recent_events[-3:]]
    width = 12 + max(cv2.getTextSize(s, FONT, 0.5, 1)[0][0] for s in lines)
    panel = frame[8:14 + 22 * len(lines), 8:8 + width]
    cv2.addWeighted(panel, 0.35, np.zeros_like(panel), 0.65, 0, dst=panel)
    for i, text in enumerate(lines):
        color = WHITE if i == 0 else SEVERITY_COLOR.get(recent_events[-3:][i - 1].severity, WHITE)
        cv2.putText(frame, text, (14, 28 + 22 * i), FONT, 0.5, color, 1, cv2.LINE_AA)
