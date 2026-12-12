"""Probe coverage inference on controlled axial crops of eligible source masks."""
import argparse
from itertools import islice, product
import json
from pathlib import Path

import numpy as np
import torch

from prjiav.cohort import ORGANS
from prjiav.dense_model import DenseModel, component_boxes
from prjiav.dense_prepare import resize
from prjiav.dense_train import predict
from prjiav.train import f1


CLASSES = ("covered_proxy", "partially_cropped", "cropped_outside")


def axial_crops(mask, rng):
    """Choose one partial crop by retained voxels and one possible full removal."""
    counts = mask.sum(axis=(1, 2))
    depth = len(counts)
    if not counts.any() or any(np.take(mask, [0, -1], axis=axis).any() for axis in range(3)):
        return []
    mass = counts.sum()
    fractions = counts.cumsum() / mass
    floor = max(int(depth * .25), 2)
    partial, outside = [], []
    for boundary in range(1, depth):
        prefix, suffix = fractions[boundary - 1], 1 - fractions[boundary - 1]
        for start, stop, fraction in ((0, boundary, prefix), (boundary, depth, suffix)):
            if stop - start < floor:
                continue
            if .15 <= fraction <= .85:
                partial.append((start, stop, float(fraction)))
            elif fraction == 0:
                outside.append((start, stop, float(fraction)))
    output = [(0, depth, 0, 1.)]
    for category, candidates in enumerate((partial, outside), 1):
        if candidates:
            start, stop, fraction = candidates[rng.integers(len(candidates))]
            output.append((start, stop, category, fraction))
    return output


def cases(data, subjects, partition, seed):
    for subject in subjects:
        with np.load(data / partition / f"{subject}.npz") as file:
            image, packed = file["ct"], file["masks"]
        for i, organ in enumerate(ORGANS):
            mask = (packed & (1 << i)) != 0
            rng = np.random.default_rng([seed, int(subject[1:]), i])
            for start, stop, label, retained in axial_crops(mask, rng):
                view = image if label == 0 else resize(image[start:stop], image.shape, 1)
                yield view, subject, i, organ, label, retained


def collect(model, case_iter, device, memory_format, threshold, batch_size):
    result = []
    while batch := list(islice(case_iter, batch_size)):
        ct = torch.from_numpy(np.stack([case[0] for case in batch])).to(device)
        volumes = predict(model, ct, len(batch), memory_format, device.type == "cuda")
        for volume, (_, subject, index, organ, label, retained) in zip(volumes, batch):
            boxes, scores, detected = component_boxes(volume, threshold)
            box = boxes[index]
            margin = float(min(box[2], 1 - box[5])) if detected[index] else 1.
            result.append({"subject": subject, "organ": organ, "target": label, "retained": retained,
                           "score": float(scores[index]), "axial_margin": margin})
    return result


def score(records, margin, confidence):
    actual = np.array([item["target"] for item in records])
    predictions = np.array([2 if item["score"] < confidence else
                            1 if item["axial_margin"] <= margin else 0 for item in records])
    matrix = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    np.add.at(matrix, (actual, predictions), 1)
    return {**f1(actual, predictions, range(len(CLASSES))), "confusion_true_by_predicted": matrix.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=12)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch size must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    device = torch.device(args.device)
    memory_format = torch.channels_last_3d if device.type == "cuda" else torch.contiguous_format
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    data = json.loads((args.data / "partitions.json").read_text())
    if data["shape_xyz"] != checkpoint["shape_xyz"]:
        raise ValueError("Prepared resolution differs from checkpoint")
    model = DenseModel().to(device=device, memory_format=memory_format)
    model.load_state_dict(checkpoint["model"])
    threshold = checkpoint["threshold"]
    tune = collect(model, cases(args.data, data["subjects"]["tune"], "tune", args.seed),
                   device, memory_format, threshold, args.batch_size)
    options = list(product((0., .025, .05, .075, .1, .15), (threshold, .5, .6, .7, .8)))
    margin, confidence = max(options, key=lambda pair: score(tune, *pair)["macro"])
    holdout = collect(model, cases(args.data, data["subjects"]["holdout"], "holdout", args.seed),
                      device, memory_format, threshold, args.batch_size)
    metrics = {"options": vars(args), "classes": CLASSES, "probability_threshold": threshold,
               "margin": margin, "minimum_confidence": confidence,
               "tune": score(tune, margin, confidence), "holdout": score(holdout, margin, confidence)}
    for name, result in (("metrics", metrics), ("holdout_predictions", holdout)):
        (args.output / f"{name}.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
    print(f"holdout simulated coverage macro F1 {metrics['holdout']['macro']:.4f}", flush=True)


if __name__ == "__main__":
    main()
