"""Make a demo clip: the sample pedestrian video with a synthetic, flickering flame added part-way
through, so the fire alert can be tested without real fire footage.

Usage:  python scripts/download_sample.py && python scripts/make_demo_clip.py
"""
from __future__ import annotations

import argparse
import pathlib

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]

# BGR colours from the outer edge of the flame to its core
LAYERS = [(1.0, (20, 50, 220)), (0.78, (0, 120, 255)), (0.55, (40, 200, 255)), (0.3, (190, 245, 255))]


def flame_sprite(t: float, rng: np.random.Generator, w: int = 90, h: int = 140):
    color = np.zeros((h, w, 3), np.uint8)
    alpha = np.zeros((h, w), np.uint8)
    base = h - 6
    for scale, bgr in LAYERS:
        flicker = 1 + 0.16 * np.sin(t * 13 + scale * 7) + rng.normal(0, 0.06)
        fh = int(h * 0.85 * scale * flicker)
        fw = max(3, int(w * 0.4 * scale * (1 + rng.normal(0, 0.05))))
        cx = w // 2 + int(rng.normal(0, 2))
        belly = base - fh // 3
        tip = np.array([[cx - fw, belly], [cx + fw, belly], [cx + int(rng.normal(0, 5)), base - fh]], np.int32)
        for img, value in ((color, bgr), (alpha, 255)):
            cv2.ellipse(img, (cx, belly), (fw, max(2, fh // 3)), 0, 0, 360, value, -1, cv2.LINE_AA)
            cv2.fillPoly(img, [tip], value, cv2.LINE_AA)
    return cv2.GaussianBlur(color, (0, 0), 1.5), cv2.GaussianBlur(alpha, (0, 0), 2.5)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=str(ROOT / "samples" / "vtest.avi"))
    parser.add_argument("--out", default=str(ROOT / "samples" / "demo_with_flame.mp4"))
    parser.add_argument("--flame-start", type=float, default=10.0, help="seconds")
    parser.add_argument("--x", type=int, default=650)
    parser.add_argument("--y", type=int, default=400)
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.source)
    fps = cap.get(cv2.CAP_PROP_FPS) or 10
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    rng = np.random.default_rng(0)
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = i / fps
        if t >= args.flame_start:
            sprite, alpha = flame_sprite(t, rng)
            h, w = alpha.shape
            roi = frame[args.y:args.y + h, args.x:args.x + w]
            a = cv2.merge([alpha] * 3)
            inv = cv2.bitwise_not(a)
            frame[args.y:args.y + h, args.x:args.x + w] = cv2.add(cv2.multiply(roi, inv, scale=1 / 255),
                                                                  cv2.multiply(sprite, a, scale=1 / 255))
        writer.write(frame)
        i += 1
    writer.release()
    print(f"Wrote {args.out} ({i} frames, flame from {args.flame_start:.0f}s)")


if __name__ == "__main__":
    main()
