"""Turns per-frame detections into events: falls, running, rapid movement, zone intrusion,
loitering, fire and smoke."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field

import numpy as np

from .config import Settings
from .detectors import PersonObs
from .geometry import foot_point, point_in_polygon, to_pixels, torso_angle


@dataclass
class Event:
    time_s: float
    frame: int
    type: str
    track_id: int | None
    detail: str
    severity: str  # info, warning or critical

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class TrackState:
    first_seen: float
    last_seen: float = 0.0
    posture: str = "upright"
    upright_at: float | None = None
    fallen_since: float | None = None
    fall_reported: bool = False
    in_zone: bool = False
    zone_since: float = 0.0
    zone_left_at: float | None = None
    loiter_reported: bool = False
    prev_center: tuple[float, float] | None = None
    prev_kpts: np.ndarray | None = None
    prev_kconf: np.ndarray | None = None
    prev_time: float | None = None
    speed: float = 0.0  # whole-body speed, body heights per second
    articulation: float = 0.0  # limb movement relative to the body, body heights per second
    last_alert: dict = field(default_factory=dict)


class EventEngine:
    def __init__(self, settings: Settings, fps: float, width: int, height: int):
        self.s = settings
        self.fps = fps or 25.0
        self.zone = to_pixels(settings.zone, width, height) if settings.zone else None
        self.tracks: dict[int, TrackState] = {}
        self.events: list[Event] = []
        self.timeline: list[dict] = []
        self._last_hazard: dict[str, float] = {}

    def update(self, frame_idx: int, people: list[PersonObs], hazards: list[tuple]) -> list[Event]:
        t = frame_idx / self.fps
        new: list[Event] = []
        for p in people:
            st = self.tracks.setdefault(p.track_id, TrackState(first_seen=t))
            st.last_seen = t
            self._movement(p, st, t, frame_idx, new)
            self._posture(p, st, t, frame_idx, new)
            if self.zone is not None:
                self._zone(p, st, t, frame_idx, new)
        for kind, conf, _box in hazards:
            # One alert per episode: report again only after the hazard has been gone for a while.
            last = self._last_hazard.get(kind)
            if last is None or t - last >= self.s.alert_cooldown:
                new.append(Event(round(t, 2), frame_idx, kind, None, f"{kind} detected (confidence {conf:.2f})", "critical"))
            self._last_hazard[kind] = t
        self.events.extend(new)
        self.timeline.append({
            "time_s": round(t, 2),
            "people": len(people),
            "in_zone": sum(self.tracks[p.track_id].in_zone for p in people),
            "hazards": len(hazards),
        })
        return new

    def _alert(self, new, st, t, frame_idx, kind, track_id, detail, severity):
        if t - st.last_alert.get(kind, -1e9) >= self.s.alert_cooldown:
            st.last_alert[kind] = t
            new.append(Event(round(t, 2), frame_idx, kind, track_id, detail, severity))

    def _movement(self, p, st, t, frame_idx, new):
        x1, y1, x2, y2 = p.box
        height = max(y2 - y1, 1.0)
        center = ((x1 + x2) / 2, (y1 + y2) / 2)
        if st.prev_time is not None:
            dt = max(t - st.prev_time, 1e-6)
            v = np.hypot(center[0] - st.prev_center[0], center[1] - st.prev_center[1]) / height / dt
            st.speed = 0.7 * st.speed + 0.3 * v
            if p.kpts is not None and st.prev_kpts is not None and p.kconf is not None and st.prev_kconf is not None:
                visible = (p.kconf > 0.4) & (st.prev_kconf > 0.4)
                if visible.sum() >= 8:
                    d = p.kpts[visible] - st.prev_kpts[visible]
                    limb = np.linalg.norm(d - d.mean(axis=0), axis=1).mean() / height / dt
                    st.articulation = 0.7 * st.articulation + 0.3 * limb
            if st.speed > self.s.run_speed:
                self._alert(new, st, t, frame_idx, "running", p.track_id,
                            f"moving at {st.speed:.1f} body heights/s", "warning")
            if st.articulation > self.s.rapid_motion:
                self._alert(new, st, t, frame_idx, "rapid_movement", p.track_id,
                            f"fast limb movement ({st.articulation:.1f} body heights/s)", "warning")
        st.prev_center, st.prev_kpts, st.prev_kconf, st.prev_time = center, p.kpts, p.kconf, t

    def _posture(self, p, st, t, frame_idx, new):
        x1, y1, x2, y2 = p.box
        angle = torso_angle(p.kpts, p.kconf) if p.kpts is not None and p.kconf is not None else None
        lying = angle > self.s.fall_angle if angle is not None else (x2 - x1) / max(y2 - y1, 1.0) > 1.4
        if not lying:
            st.posture, st.upright_at, st.fallen_since, st.fall_reported = "upright", t, None, False
            return
        st.posture = "lying"
        if st.fallen_since is None:
            st.fallen_since = t
        came_down_fast = st.upright_at is not None and st.fallen_since - st.upright_at <= 2.0
        if came_down_fast and not st.fall_reported and t - st.fallen_since >= self.s.fall_confirm_seconds:
            st.fall_reported = True
            new.append(Event(round(t, 2), frame_idx, "fall", p.track_id, "went from upright to lying down", "critical"))

    def _zone(self, p, st, t, frame_idx, new):
        inside = point_in_polygon(*foot_point(p.box), self.zone)
        if inside:
            # A new visit only counts after being outside for a second, so jitter at the edge isn't a new alert.
            if not st.in_zone and (st.zone_left_at is None or t - st.zone_left_at >= 1.0):
                st.zone_since, st.loiter_reported = t, False
                new.append(Event(round(t, 2), frame_idx, "zone_intrusion", p.track_id,
                                 "entered the restricted zone", "warning"))
            if not st.loiter_reported and t - st.zone_since >= self.s.loiter_seconds:
                st.loiter_reported = True
                new.append(Event(round(t, 2), frame_idx, "loitering", p.track_id,
                                 f"in the zone for {t - st.zone_since:.0f}s", "warning"))
        elif st.in_zone:
            st.zone_left_at = t
        st.in_zone = inside

    def summary(self) -> dict:
        visible = [st.last_seen - st.first_seen for st in self.tracks.values()]
        duration = self.timeline[-1]["time_s"] if self.timeline else 0.0
        return {
            "duration_s": round(duration, 1),
            "frames": len(self.timeline),
            "unique_people": len(self.tracks),
            "max_people_at_once": max((row["people"] for row in self.timeline), default=0),
            "avg_seconds_visible": round(float(np.mean(visible)) if visible else 0.0, 1),
            "events": dict(Counter(e.type for e in self.events)),
        }
