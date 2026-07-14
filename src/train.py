"""Train YOLO for face-mask detection."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a face-mask detector.")
    parser.add_argument("--data", type=Path, required=True, help="Path to data.yaml")
    parser.add_argument("--model", default="yolo26n.pt", help="Initial YOLO weights")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--project", default="runs/face_mask_yolo")
    parser.add_argument("--name", default="train")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.data.exists():
        raise FileNotFoundError(f"Dataset configuration not found: {args.data}")

    device: int | str = 0 if torch.cuda.is_available() else "cpu"
    batch = args.batch or (16 if torch.cuda.is_available() else 4)

    try:
        model = YOLO(args.model)
    except Exception as exc:
        if args.model == "yolo26n.pt":
            print(f"Unable to load YOLO26n ({exc}). Falling back to YOLO11n.")
            model = YOLO("yolo11n.pt")
        else:
            raise

    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=batch,
        device=device,
        project=args.project,
        name=args.name,
        exist_ok=True,
        pretrained=True,
        patience=10,
        seed=args.seed,
        plots=True,
        workers=2,
    )


if __name__ == "__main__":
    main()
