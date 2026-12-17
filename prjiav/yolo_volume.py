"""Reconstruct one box per organ from slice detections and evaluate 3D AP."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from prjiav.cohort import ORGANS
from prjiav.train import detection_metrics, iou3d


def reconstruct(slices, depth, stride):
    """Keep the highest-confidence box per slice and strongest contiguous run."""
    best = {}
    for z, confidence, box in slices:
        if z not in best or confidence > best[z][0]:
            best[z] = (confidence, box)
    runs = []
    for z in sorted(best):
        if not runs or z - runs[-1][-1] != stride:
            runs.append([])
        runs[-1].append(z)
    if not runs:
        return None
    run = max(runs, key=lambda group: sum(best[z][0] for z in group))
    boxes = np.array([best[z][1] for z in run])
    lo, hi = boxes[:, :2].min(axis=0), boxes[:, 2:].max(axis=0)
    lower_z = 0 if run[0] == 0 else (run[0] + (run[0] - stride) + 1) / 2
    upper_z = depth if run[-1] + stride >= depth else (2 * run[-1] + stride + 1) / 2
    box = np.array([*lo, lower_z / depth, *hi, upper_z / depth])
    return box, max(best[z][0] for z in run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="0")
    parser.add_argument("--confidence", type=float, default=0.001)
    parser.add_argument("--reconstruction-confidence", type=float, nargs="+",
                        help="Evaluate one or more minimum slice scores before assembling volumes")
    parser.add_argument("--evaluate-test", action="store_true")
    args = parser.parse_args()
    thresholds = args.reconstruction_confidence or [args.confidence]
    if not 0 <= args.confidence <= 1 or any(not args.confidence <= t <= 1 for t in thresholds):
        parser.error("reconstruction confidence must be in [confidence, 1]")
    from ultralytics import YOLO

    split = "test" if args.evaluate_test else "val"
    manifest = json.loads((args.export / "volumes.json").read_text())
    if tuple(manifest["organs"]) != ORGANS:
        raise ValueError("Unexpected export organ order")
    subjects = {s: item for s, item in manifest["subjects"].items() if item["partition"] == split}
    if not subjects:
        raise ValueError(f"No {split} volumes")
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    stride = manifest["stride"]
    model = YOLO(str(args.weights))
    images = args.export / "images" / split
    options = dict(stream=True, imgsz=args.imgsz, batch=args.batch_size, device=args.device,
                   conf=args.confidence, verbose=False)
    first = next(images.glob("*.png"))
    list(model.predict(str(first), **options))  # initialize predictor outside the timing
    if tuple(model.names.values()) != ORGANS:
        raise ValueError("Unexpected checkpoint organ order")
    device = model.predictor.device
    present, timings, peaks = [], [], []
    cases = {t: {} for t in thresholds}
    for subject, item in subjects.items():
        shape = np.array(item["shape_xyz"])
        slices = [[] for _ in ORGANS]
        z_indices = set(range(0, shape[2], stride))
        paths = [str(images / f"{subject}_{z:05d}.png") for z in sorted(z_indices)]
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = perf_counter()
        # A list of paths can be loaded eagerly by Ultralytics. Pass bounded batches.
        for offset in range(0, len(paths), args.batch_size):
            for prediction in model.predict(paths[offset:offset + args.batch_size], **options):
                z = int(Path(prediction.path).stem.rsplit("_", 1)[-1])
                z_indices.remove(z)
                boxes = prediction.boxes
                for label, confidence, box in zip(boxes.cls.int().tolist(), boxes.conf.tolist(),
                                                   boxes.xyxyn.tolist()):
                    slices[label].append((z, confidence, box))
        if z_indices:
            raise RuntimeError(f"Slices missing from predictions for {subject}")
        proposals = {t: [reconstruct([item for item in items if item[1] >= t], shape[2], stride)
                         for items in slices] for t in thresholds}
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        timings.append(perf_counter() - start)
        labels = item["organs"]
        known = [1 if label["status"] == "present" else -1 for label in labels]
        target = np.array([np.array(label["box_voxel_half_open"]).ravel() / np.tile(shape, 2)
                           if flag == 1 else np.zeros(6) for flag, label in zip(known, labels)])
        present.append(known)
        peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        peaks.append(peak)
        for threshold, predictions in proposals.items():
            boxes = np.array([p[0] if p else np.zeros(6) for p in predictions])
            cases[threshold][subject] = {"iou": iou3d(boxes, target).tolist(), "present": known,
                "scores": [p[1] if p else 0 for p in predictions], "boxes_xyz_normalized": boxes.tolist(),
                "detected": [p is not None for p in predictions], "cuda_peak_allocated_bytes": peak}
    metrics = {}
    for threshold, group in cases.items():
        scores, overlaps, detected = (np.array([row[key] for row in group.values()])
                                      for key in ("scores", "iou", "detected"))
        metrics[threshold] = detection_metrics(np.array(present), scores, overlaps, detected)
    result = {"partition": split, "stride": stride, "options": vars(args), "volumes": len(subjects),
              "ap3d": metrics[thresholds[0]],
              "reconstruction_confidence": thresholds[0],
              "ap3d_by_reconstruction_confidence": metrics,
              "seconds_per_volume": float(np.mean(timings)),
              "cuda_peak_allocated_bytes": max(peaks) if device.type == "cuda" else None,
              "by_subject": cases[thresholds[0]]}
    args.output.write_text(json.dumps(result, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
