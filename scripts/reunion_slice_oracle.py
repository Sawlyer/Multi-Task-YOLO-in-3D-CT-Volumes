"""Replay the slice-to-volume rule using exact slice labels instead of predictions."""
import json
from pathlib import Path
import sys

import numpy as np

from prjiav.cohort import ORGANS
from prjiav.train import detection_metrics, iou3d
from prjiav.yolo_volume import reconstruct


export, output = map(Path, sys.argv[1:])
manifest = json.loads((export / "volumes.json").read_text())
stride = manifest["stride"]
present, scores, detected, overlap = [], [], [], []
for subject, item in manifest["subjects"].items():
    if item["partition"] != "test":
        continue
    slices = [[] for _ in ORGANS]
    shape = np.array(item["shape_xyz"])
    for z in range(0, shape[2], stride):
        labels = (export / "labels" / "test" / f"{subject}_{z:05d}.txt").read_text().splitlines()
        for line in labels:
            organ, x, y, width, height = map(float, line.split())
            box = [x - width / 2, y - height / 2, x + width / 2, y + height / 2]
            slices[int(organ)].append((z, 1., box))
    proposals = [reconstruct(organs, shape[2], stride) for organs in slices]
    flags = [1 if label["status"] == "present" else -1 for label in item["organs"]]
    truth = np.array([np.array(label["box_voxel_half_open"]).ravel() / np.tile(shape, 2)
                      if flag == 1 else np.zeros(6) for flag, label in zip(flags, item["organs"])])
    boxes = np.array([proposal[0] if proposal else np.zeros(6) for proposal in proposals])
    present.append(flags)
    scores.append([proposal[1] if proposal else 0. for proposal in proposals])
    detected.append([proposal is not None for proposal in proposals])
    overlap.append(iou3d(boxes, truth))
output.write_text(json.dumps({"stride": stride, "subjects": len(present),
    "ap3d": detection_metrics(np.array(present), np.array(scores), np.array(overlap), np.array(detected))}, indent=2))
