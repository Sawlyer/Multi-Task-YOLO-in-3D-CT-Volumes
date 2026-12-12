"""Export and score native third-party models on the reserved PRJIAV cohort."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import errno
import json
import os
from pathlib import Path
import shutil

import nibabel as nib
import numpy as np

from prjiav.cohort import ORGANS
from prjiav.dense_model import component_boxes
from prjiav.dense_train import report


def xyzwhd(box):
    corner = box.reshape(2, 3)
    return np.concatenate((corner.mean(axis=0), corner[1] - corner[0]))


def from_center(center):
    return np.r_[center[:3] - center[3:] / 2, center[:3] + center[3:] / 2]


def link_or_copy(source, destination):
    try:
        os.link(source, destination)
    except OSError as error:
        if error.errno != errno.EXDEV:
            raise
        shutil.copyfile(source, destination)


def export_case(data, out, partition, subject):
    with np.load(data / partition / f"{subject}.npz") as case:
        ct, masks, boxes, present = (case[k] for k in ("ct", "masks", "boxes", "present"))
    if partition != "holdout" and ((present != 1).any() or
                                  any(not np.any(masks & (1 << i)) for i in range(len(ORGANS)))):
        return None
    split = {"train": "train", "tune": "val", "holdout": "holdout"}[partition]
    source = out / "rad/images" / f"{subject}.nii.gz"
    nib.save(nib.Nifti1Image(ct.transpose(2, 1, 0), np.eye(4)), source)
    os.link(source, out / f"med/images/{split}/{subject}.nii.gz")
    group = "imagesTs" if partition == "holdout" else "imagesTr"
    os.link(source, out / f"nnunet/raw/Dataset701_PRJIAV/{group}/{subject}_0000.nii.gz")
    if partition == "holdout":
        os.link(source, out / "holdout" / source.name)
    rad, med = [], []
    for organ, (box, flag) in enumerate(zip(boxes, present)):
        if flag == 1:
            relative = xyzwhd(box)
            rad.append({"class": organ, "box_relative_xyzwhd": relative.tolist()})
            zxy = relative[[2, 0, 1, 5, 3, 4]]
            med.append(str(organ) + " " + " ".join(f"{value:.8f}" for value in zxy))
    (out / f"rad/labels/{subject}.json").write_text(json.dumps(rad), encoding="utf-8")
    (out / f"med/labels/{split}/{subject}.txt").write_text("\n".join(med), encoding="utf-8")
    overlaps = 0
    if partition != "holdout":
        joined = np.zeros_like(masks)
        for i in range(len(ORGANS)):
            mask = (masks & (1 << i)) != 0
            overlaps += int(np.count_nonzero(mask & (joined > 0)))
            joined[mask] = i + 1
        dest = out / f"nnunet/raw/Dataset701_PRJIAV/labelsTr/{subject}.nii.gz"
        nib.save(nib.Nifti1Image(joined.transpose(2, 1, 0), np.eye(4)), dest)
    return subject, overlaps


def export(args):
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    for path in ("rad/images", "rad/labels", "med/images/train", "med/images/val",
                 "med/images/holdout", "med/labels/train", "med/labels/val", "med/labels/holdout",
                 "nnunet/raw/Dataset701_PRJIAV/imagesTr", "nnunet/raw/Dataset701_PRJIAV/labelsTr",
                 "nnunet/raw/Dataset701_PRJIAV/imagesTs", "nnunet/preprocessed/Dataset701_PRJIAV",
                 "nnunet/results", "holdout", "dense-matched/train", "dense-matched/tune",
                 "dense-matched/holdout"):
        (out / path).mkdir(parents=True)
    metadata = json.loads((args.data / "partitions.json").read_text())
    groups = metadata["subjects"]
    kept = {}
    overlap_counts = {}
    with ThreadPoolExecutor(args.workers) as pool:
        for partition, subjects in groups.items():
            jobs = [pool.submit(export_case, args.data, out, partition, subject) for subject in subjects]
            cases = [item for job in jobs if (item := job.result()) is not None]
            kept[partition] = [subject for subject, _ in cases]
            for subject in kept[partition]:
                name = f"{subject}.npz"
                link_or_copy(args.data / partition / name, out / "dense-matched" / partition / name)
            overlap_counts[partition] = sum(count for _, count in cases)
            print(f"{partition}: {len(cases)}/{len(subjects)}", flush=True)
    configurations = {
        "rad/dataset.yaml": {"names": dict(enumerate(ORGANS)), "normalization": {0: "CT"}},
        "rad/data_splits.json": [{"train": kept["train"], "val": kept["tune"], "test": []}],
        "med/data.yaml": {"train": (out / "med/images/train").as_posix(),
                          "val": (out / "med/images/val").as_posix(), "nc": len(ORGANS), "names": ORGANS},
        "nnunet/raw/Dataset701_PRJIAV/dataset.json": {
            "channel_names": {"0": "CT"},
            "labels": {"background": 0, **{organ: i + 1 for i, organ in enumerate(ORGANS)}},
            "numTraining": len(kept["train"]) + len(kept["tune"]), "file_ending": ".nii.gz",
        },
        "nnunet/preprocessed/Dataset701_PRJIAV/splits_final.json": [
            {"train": kept["train"], "val": kept["tune"]}
        ],
        "dense-matched/partitions.json": {**metadata, "subjects": kept},
        "manifest.json": {"subjects": kept, "label_priority_overlapping_voxel_assignments": overlap_counts,
                          "grid": "PRJIAV normalized XYZ with artificial unit spacing"},
    }
    for path, obj in configurations.items():
        (out / path).write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def predictions(method, path, subject):
    if method == "nnunet":
        file = path / f"{subject}.nii.gz"
        mask = np.asarray(nib.load(file).dataobj).transpose(2, 1, 0)
        probabilities = [(mask == i) for i in range(1, len(ORGANS) + 1)]
        boxes, _, detected = component_boxes(probabilities, .5)
        probabilities_path = path / f"{subject}.npz"
        with np.load(probabilities_path) as data:
            prob = data["probabilities"]
            if prob.shape[1:] != mask.shape:
                raise ValueError(f"{subject}: probability geometry differs from labels")
            _, scores, _ = component_boxes(prob[1:] * probabilities, .000001)
        return boxes, scores, detected
    output = np.zeros((len(ORGANS), 6), dtype=np.float32)
    scores = np.zeros(len(ORGANS), dtype=np.float32)
    found = np.zeros(len(ORGANS), dtype=bool)
    if method == "rad":
        records = json.loads((path / f"{subject}.json").read_text())
        rows = ((item["class"], item["confidence"], item["box_relative_xyzxyz"]) for item in records)
    else:
        file = path / f"{subject}.txt"
        lines = file.read_text().splitlines() if file.exists() else []
        parsed = [np.fromstring(line, sep=" ") for line in lines]
        rows = ((int(row[0]), row[-1], from_center(row[[2, 3, 1, 5, 6, 4]])) for row in parsed)
    for organ, confidence, box in rows:
        if not found[organ] or confidence > scores[organ]:
            output[organ], scores[organ], found[organ] = np.clip(box, 0, 1), confidence, True
    return output, scores, found


def evaluate(args):
    subjects = json.loads((args.data / "partitions.json").read_text())["subjects"]["holdout"]
    targets, present = [], []
    for subject in subjects:
        with np.load(args.data / f"holdout/{subject}.npz") as item:
            targets.append(item["boxes"])
            present.append(item["present"])
    box, scores, found = [np.stack(items) for items in zip(*(
        predictions(args.method, args.predictions, subject) for subject in subjects
    ))]
    metrics, overlaps = report(np.stack(present), np.stack(targets), box, scores, found)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "metrics.json").write_text(json.dumps({
        "method": args.method, "subjects": len(subjects), "model": metrics,
        "scoring": "one highest ranked box per organ; unknown annotations ignored",
    }, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(args.output / "predictions.npz", subject=subjects, target=targets,
                        present=present, boxes=box, scores=scores, detected=found, iou=overlaps)
    print(f"{args.method} mAP50 {metrics['ap3d']['0.5']['mean']:.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    ext = sub.add_parser("export")
    ext.add_argument("data", type=Path)
    ext.add_argument("output", type=Path)
    ext.add_argument("--workers", type=int, default=8)
    score = sub.add_parser("evaluate")
    score.add_argument("data", type=Path)
    score.add_argument("method", choices=("rad", "med", "nnunet"))
    score.add_argument("predictions", type=Path)
    score.add_argument("output", type=Path)
    args = parser.parse_args()
    (export if args.action == "export" else evaluate)(args)


if __name__ == "__main__":
    main()
