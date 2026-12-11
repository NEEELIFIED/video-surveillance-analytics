"""Fine-tune a small YOLO model to detect fire and smoke, then use it with --fire-weights.

1. Download a public fire/smoke dataset in YOLO format, for example D-Fire
   (https://github.com/gaiasd/DFireDataset), and write a data.yaml with the classes smoke and fire.
2. python scripts/train_fire_smoke.py --data path/to/data.yaml --epochs 50
3. python -m sentinel.cli --source clip.mp4 --fire-weights runs/fire_smoke/weights/best.pt
"""
from __future__ import annotations

import argparse

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="YOLO data.yaml with classes smoke and fire")
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()
    YOLO(args.model).train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, project="runs", name="fire_smoke")


if __name__ == "__main__":
    main()
