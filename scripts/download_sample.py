"""Download a public sample clip (OpenCV's pedestrian test video) into samples/.

Usage:  python scripts/download_sample.py
"""
from __future__ import annotations

import pathlib
import urllib.request

URL = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/vtest.avi"
ROOT = pathlib.Path(__file__).resolve().parents[1]


def main() -> None:
    out = ROOT / "samples" / "vtest.avi"
    out.parent.mkdir(exist_ok=True)
    if out.exists():
        print(f"Already downloaded: {out}")
        return
    print(f"Downloading {URL} ...")
    urllib.request.urlretrieve(URL, out)
    print(f"Saved {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
