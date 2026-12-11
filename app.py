"""Sentinel Lite dashboard.

Run:  streamlit run app.py
"""
from __future__ import annotations

import json
import pathlib
import tempfile

import pandas as pd
import streamlit as st

from sentinel.config import Settings
from sentinel.geometry import parse_zone
from sentinel.pipeline import process_video

st.set_page_config(page_title="Sentinel Lite · video analytics", page_icon="🛰️", layout="wide")

ROOT = pathlib.Path(__file__).parent
SAMPLES = sorted(p for p in (ROOT / "samples").glob("*") if p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"})
ZONES = {
    "Road (for the sample clip)": "0.5,0.33;0.97,0.33;0.97,0.6;0.5,0.6",
    "Right half": "0.5,0;1,0;1,1;0.5,1",
    "Bottom third": "0,0.66;1,0.66;1,1;0,1",
    "No zone": "",
    "Custom": None,
}
ICONS = {"fall": "🚨", "fire": "🔥", "smoke": "💨", "zone_intrusion": "🚧", "loitering": "⏱️",
         "running": "🏃", "rapid_movement": "⚡"}

st.title("🛰️ Sentinel Lite")
st.markdown(
    "Video analytics for CCTV-style footage: **person detection and tracking**, **pose-based fall and "
    "movement alerts**, **restricted-zone intrusion and loitering**, and **fire/smoke alerts**, with an "
    "annotated video and an event log."
)

with st.sidebar:
    st.header("🎞️ Video")
    upload = st.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv"])
    sample = st.selectbox("…or pick a sample clip", ["(none)"] + [p.name for p in SAMPLES], index=1 if SAMPLES else 0)
    if not SAMPLES:
        st.caption("No samples yet: run `python scripts/download_sample.py` and `python scripts/make_demo_clip.py`.")
    st.header("🚧 Restricted zone")
    zone_name = st.selectbox("Zone", list(ZONES))
    zone_text = ZONES[zone_name]
    if zone_text is None:
        zone_text = st.text_input("Points as x,y between 0 and 1, separated by ;", "0.6,0.5;0.95,0.5;0.95,0.95;0.6,0.95")
    st.header("🔔 Alerts")
    loiter = st.slider("Loitering after (seconds in zone)", 2, 60, 6)
    run_speed = st.slider("Running speed (body heights per second)", 0.5, 4.0, 1.5, 0.1)
    rapid = st.slider("Rapid limb movement (body heights per second)", 0.5, 4.0, 1.6, 0.1)
    fall_angle = st.slider("Lying down when the torso tilts more than (°)", 30, 85, 60)
    fire_weights = st.text_input("Fire/smoke YOLO weights (optional)", "",
                                 help="Leave empty to use the built-in colour-and-motion flame detector.")
    st.header("⚙️ Processing")
    imgsz = st.select_slider("Detection resolution", [640, 960, 1280], 1280,
                             help="Higher finds small, distant people but runs slower.")
    max_frames = st.number_input("Frames to process (0 = whole video)", 0, 100_000, 300, step=50)
    run = st.button("▶ Analyze", type="primary", width="stretch")

if run:
    if upload is not None:
        tmp = pathlib.Path(tempfile.mkdtemp())
        source = tmp / upload.name
        source.write_bytes(upload.getbuffer())
    elif sample != "(none)":
        source = ROOT / "samples" / sample
    else:
        st.warning("Upload a video or pick a sample clip first.")
        st.stop()
    try:
        zone = parse_zone(zone_text) if zone_text else None
    except ValueError as err:
        st.error(f"Zone: {err}")
        st.stop()
    settings = Settings(zone=zone, loiter_seconds=loiter, run_speed=run_speed, rapid_motion=rapid,
                        fall_angle=fall_angle, fire_model=fire_weights or None, imgsz=imgsz,
                        max_frames=int(max_frames) or None)
    bar = st.progress(0.0, text="Starting…")
    out_dir = pathlib.Path(tempfile.mkdtemp(prefix="sentinel_"))
    st.session_state["result"] = process_video(
        source, out_dir, settings,
        progress=lambda i, n: bar.progress(min(i / n, 1.0) if n else 0.0, text=f"Frame {i} of {n or '?'}"))
    bar.empty()

result = st.session_state.get("result")
if result is None:
    st.info("Pick a video in the sidebar and press **Analyze**.")
    st.stop()

summary, events, timeline = result["summary"], result["events"], result["timeline"]
critical = int((events["severity"] == "critical").sum()) if len(events) else 0
c = st.columns(5)
c[0].metric("Duration", f"{summary['duration_s']:.0f}s")
c[1].metric("People tracked", summary["unique_people"])
c[2].metric("Most at once", summary["max_people_at_once"])
c[3].metric("Alerts", len(events))
c[4].metric("Critical alerts", critical)

left, right = st.columns([3, 2])
with left:
    st.video(str(result["video"]))
with right:
    st.markdown("**Event log**")
    if len(events):
        log = events.assign(event=events["type"].map(lambda t: f"{ICONS.get(t, '•')} {t.replace('_', ' ')}"))
        st.dataframe(log[["time_s", "event", "track_id", "detail"]], hide_index=True, height=360,
                     column_config={"time_s": st.column_config.NumberColumn("Time (s)", format="%.1f"),
                                    "track_id": st.column_config.NumberColumn("Person", format="#%d")})
    else:
        st.write("No alerts.")

st.markdown("**People in view over time**")
st.area_chart(timeline.set_index("time_s")[["people", "in_zone"]], height=220)
if len(events):
    st.markdown("**Alerts by type**")
    st.bar_chart(events["type"].value_counts(), height=220)

d1, d2 = st.columns(2)
d1.download_button("Download events (CSV)", events.to_csv(index=False), "events.csv", "text/csv")
d2.download_button("Download summary (JSON)", json.dumps(summary, indent=2), "summary.json", "application/json")
