"""Predict mask/no-mask objects from image, video, directory, or webcam."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run face-mask detection.")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument(
        "--source",
        required=True,
        help="Image, directory, video path, URL, or webcam index such as 0",
    )
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--project", default="runs/face_mask_yolo")
    parser.add_argument("--name", default="predict")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.weights.exists():
        raise FileNotFoundError(f"Weights not found: {args.weights}")

    source: str | int = int(args.source) if args.source.isdigit() else args.source
    model = YOLO(str(args.weights))

    results = model.predict(
        source=source,
        conf=args.conf,
        imgsz=args.imgsz,
        save=True,
        project=args.project,
        name=args.name,
        exist_ok=True,
        stream=False,
    )

    rows: list[dict[str, object]] = []
    total = Counter()

    for result in results:
        counts = Counter()
        if result.boxes is not None:
            for class_id in result.boxes.cls.int().tolist():
                label = result.names[class_id]
                counts[label] += 1
                total[label] += 1

        rows.append(
            {
                "source": Path(result.path).name,
                "mask": counts.get("mask", 0),
                "no_mask": counts.get("no_mask", 0),
                "total_faces": sum(counts.values()),
            }
        )

    output_dir = Path(args.project) / args.name
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "prediction_counts.csv"

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["source", "mask", "no_mask", "total_faces"],
        )
        writer.writeheader()
        writer.writerows(rows)

    print("Prediction completed.")
    print("Detection totals:", dict(total))
    print("Output directory:", output_dir)
    print("Count summary:", csv_path)


if __name__ == "__main__":
    main()
