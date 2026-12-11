"""Command line entry point.

Example:
    python -m sentinel.cli --source samples/vtest.avi --zone "0.55,0.45;0.98,0.45;0.98,0.98;0.55,0.98"
"""
from __future__ import annotations

import argparse
import json
import time

from .config import Settings
from .geometry import parse_zone
from .pipeline import process_video


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze a video for people, posture, zone and fire/smoke events.")
    parser.add_argument("--source", required=True, help="video file")
    parser.add_argument("--out", default="runs/latest", help="output folder")
    parser.add_argument("--zone", default=None, help='restricted zone, e.g. "0.5,0;1,0;1,1;0.5,1"')
    parser.add_argument("--fire-weights", default=None, help="YOLO weights trained on fire/smoke (optional)")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--loiter-seconds", type=float, default=8.0)
    parser.add_argument("--imgsz", type=int, default=960, help="detection resolution; 1280 helps with small people")
    args = parser.parse_args()

    settings = Settings(zone=parse_zone(args.zone) if args.zone else None, fire_model=args.fire_weights,
                        max_frames=args.max_frames, loiter_seconds=args.loiter_seconds, imgsz=args.imgsz)
    start = time.time()
    result = process_video(args.source, args.out, settings,
                           progress=lambda i, n: print(f"\rframe {i}/{n or '?'}", end="", flush=True) if i % 25 == 0 else None)
    print(f"\nDone in {time.time() - start:.1f}s. Annotated video: {result['video']}")
    print(json.dumps(result["summary"], indent=2))
    if len(result["events"]):
        print(result["events"].to_string(index=False, max_rows=30))


if __name__ == "__main__":
    main()
