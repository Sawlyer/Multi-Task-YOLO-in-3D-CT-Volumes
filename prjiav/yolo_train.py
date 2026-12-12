"""Train a single-task Ultralytics detection reference on axial CT triplets."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", default="yolo11n.yaml")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--device", default="0")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()
    from ultralytics import YOLO

    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    YOLO(args.model).train(
        data=str(args.data.resolve()), project=str(output.parent), name=output.name,
        epochs=args.epochs, imgsz=args.imgsz, device=args.device, seed=args.seed,
        batch=args.batch_size, workers=args.workers, optimizer="AdamW",
        amp=not args.no_amp, plots=False,
        fliplr=0.0, flipud=0.0, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,
        mosaic=0.0, scale=0.0, translate=0.0, bgr=0.0,
    )


if __name__ == "__main__":
    main()
