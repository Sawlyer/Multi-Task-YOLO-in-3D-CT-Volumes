"""Prepare source CTs and aligned organ masks for a dense localization reference."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil

import nibabel as nib
import numpy as np
from prjiav.cohort import ORGANS
from prjiav.resampling import METHODS, output_affine, resample_hu, resize


def prepare_case(root, subject, destination, shape, method="linear"):
    folder = root / subject
    image = nib.load(folder / "ct.nii.gz")
    canonical = nib.as_closest_canonical(image)
    volume = canonical.get_fdata(dtype=np.float32)
    if volume.ndim != 3 or not np.isfinite(volume).all():
        raise ValueError(f"{subject}: invalid CT")
    ct = np.rint(resample_hu(volume, shape, method)).astype(np.int16)
    masks = np.zeros(shape, dtype=np.uint8)
    boxes = np.zeros((len(ORGANS), 6), dtype=np.float32)
    present = np.full(len(ORGANS), -1, dtype=np.int8)
    for index, organ in enumerate(ORGANS):
        label = nib.load(folder / "segmentations" / f"{organ}.nii.gz")
        if label.shape != image.shape or not np.allclose(label.affine, image.affine, atol=1e-4, rtol=0):
            raise ValueError(f"{subject}: CT and {organ} grids differ")
        mask = np.asarray(nib.as_closest_canonical(label).dataobj)
        if not ((mask == 0) | (mask == 1)).all():
            raise ValueError(f"{subject}: nonbinary {organ} mask")
        axes = [np.flatnonzero(mask.any(axis=tuple(j for j in range(3) if j != i))) for i in range(3)]
        if axes[0].size:
            bounds = np.array([[a[0] for a in axes], [a[-1] + 1 for a in axes]])
            boxes[index] = (bounds / np.asarray(volume.shape)).ravel()
            present[index] = 1
            masks |= resize(mask.astype(np.uint8, copy=False), shape, 0) << index
    path = destination / f"{subject}.npz"
    np.savez(path, ct=ct.transpose(2, 1, 0).copy(), masks=masks.transpose(2, 1, 0).copy(),
             boxes=boxes, present=present, affine_xyz=output_affine(canonical.affine, volume.shape, shape))
    return subject, present.tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--shape", type=int, nargs=3, default=(96, 96, 96))
    parser.add_argument("--resampling", choices=METHODS, default="linear")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--holdout", type=int, default=60, help="Subjects reserved from validation")
    parser.add_argument("--fixed-partitions", type=Path, help="Reuse train, tune and holdout from a prepared cohort")
    args = parser.parse_args()
    if min(*args.shape, args.workers, args.holdout) < 1:
        parser.error("shape, workers and holdout must be positive")
    manifest = json.loads(args.manifest.read_text())
    subjects = manifest["subjects"]
    train = sorted(s for s, row in subjects.items() if row["partition"] == "train")
    validation = sorted((s for s, row in subjects.items() if row["partition"] == "val"),
                        key=lambda s: hashlib.sha256(f"dense-holdout:{manifest['seed']}:{s}".encode()).digest())
    if args.fixed_partitions:
        assignments = json.loads(args.fixed_partitions.read_text())["subjects"]
        if set(assignments) != {"train", "tune", "holdout"} or not all(assignments.values()):
            parser.error("expected nonempty train, tune and holdout lists")
        for split, members in assignments.items():
            allowed = set(train if split == "train" else validation)
            if not set(members) <= allowed:
                parser.error(f"{split} contains subjects outside its source partition")
        if len(set().union(*assignments.values())) != sum(map(len, assignments.values())):
            parser.error("fixed partitions contain repeated subjects")
    else:
        if len(validation) <= args.holdout or not train:
            parser.error("need training and validation subjects beyond the holdout count")
        assignments = {"train": train, "tune": sorted(validation[args.holdout:]),
                       "holdout": sorted(validation[:args.holdout])}
    args.output.parent.mkdir(exist_ok=True, parents=True)
    bytes_required = 3 * int(np.prod(args.shape)) * sum(map(len, assignments.values()))
    if shutil.disk_usage(args.output.parent).free < bytes_required * 1.01:
        raise OSError("Insufficient disk space for dense preparation")
    args.output.mkdir()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for partition, members in assignments.items():
            destination = args.output / partition
            destination.mkdir()
            jobs = [pool.submit(prepare_case, args.root, subject, destination, tuple(args.shape), args.resampling)
                    for subject in members]
            counts = np.zeros(len(ORGANS), dtype=int)
            for job in jobs:
                subject, labels = job.result()
                counts += np.array(labels) == 1
            print(f"{partition}: {len(members)} subjects, positive organs {counts.tolist()}", flush=True)
    (args.output / "partitions.json").write_text(json.dumps({
        "subjects": assignments, "shape_xyz": args.shape, "seed": manifest["seed"],
        "resampling": args.resampling,
        "source_manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
