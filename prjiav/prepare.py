"""Prepare paired clean and simulated CT cases for a fixed-resolution pilot."""
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import zoom

from prjiav.cohort import ORGANS
from prjiav.corruptions import perturb_intensity


def model_array(volume, shape):
    """Resize canonical XYZ data and transpose it to the model's ZYX order."""
    scaled = zoom(np.clip(volume, -1200, 2000) / 2000,
                  np.divide(shape, volume.shape), order=1)
    return scaled.transpose(2, 1, 0).astype(np.float16)


def prepare_subject(subject, output, shape, rng):
    image = nib.load(subject / "ct.nii.gz")
    ct = nib.as_closest_canonical(image).get_fdata(dtype=np.float32)
    if ct.ndim != 3 or not np.isfinite(ct).all():
        raise ValueError(f"{subject.name}: invalid CT")
    masks = []
    for organ in ORGANS:
        path = subject / "segmentations" / f"{organ}.nii.gz"
        if not path.is_file():
            masks.append(None)
            continue
        label = nib.load(path)
        if label.shape != image.shape or not np.allclose(label.affine, image.affine, atol=1e-4, rtol=0):
            raise ValueError(f"{subject.name}: CT and {organ} grids differ")
        values = np.asarray(nib.as_closest_canonical(label).dataobj)
        if not ((values == 0) | (values == 1)).all():
            raise ValueError(f"{subject.name}: non-binary {organ} mask")
        masks.append(values == 1)

    known = [
        mask is not None and mask.any() and all(
            not np.take(mask, [0, -1], axis=axis).any() for axis in range(3)
        )
        for mask in masks
    ]
    limits = list(ct.shape)
    candidates = [m for m, reliable in zip(masks, known) if reliable]
    if candidates:
        selected = candidates[rng.integers(len(candidates))]
        slices = np.flatnonzero(selected.any(axis=(0, 1)))
        if len(slices) > 1:
            limits[2] = int(rng.integers(slices[0] + 1, slices[-1] + 1))

    for variant, volume, depth, quality in (
        ("source", ct, ct.shape[2], 0),
        ("crop", ct[:, :, :limits[2]], limits[2], 0),
        ("offset", perturb_intensity(ct, offset=float(rng.choice([-200, 200]))), ct.shape[2], 1),
        ("gain", perturb_intensity(ct, gain=0.5), ct.shape[2], 2),
        ("clip", perturb_intensity(ct, clip=(-150, 250)), ct.shape[2], 3),
        ("quantize", perturb_intensity(ct, step=64), ct.shape[2], 4),
    ):
        if variant == "crop" and depth == ct.shape[2]:
            continue
        boxes = np.zeros((len(ORGANS), 6), dtype=np.float32)
        present = np.full(len(ORGANS), -1, dtype=np.int64)
        completeness = np.full(len(ORGANS), -1, dtype=np.int64)
        for i, mask in enumerate(masks):
            if mask is None or not mask.any():
                continue
            cropped = mask[:, :, :depth]
            axes = [np.flatnonzero(cropped.any(axis=tuple(j for j in range(3) if j != k)))
                    for k in range(3)]
            visible = bool(len(axes[0]))
            present[i] = int(visible)
            if visible:
                bounds = np.array([[a[0] for a in axes], [a[-1] + 1 for a in axes]])
                boxes[i] = (bounds / np.asarray(volume.shape)).ravel()
            if known[i]:
                completeness[i] = (0 if np.count_nonzero(cropped) == np.count_nonzero(mask)
                                   else 1 if visible else 2)
        np.savez_compressed(output / f"{subject.name}_{variant}.npz",
                            image=model_array(volume, shape),
                            boxes=boxes, present=present, completeness=completeness, quality=quality)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int, help="Maximum subjects per partition")
    parser.add_argument("--shape", type=int, nargs=3, default=(96, 96, 64))
    parser.add_argument("--skip-test", action="store_true", help="Leave the official test unprocessed")
    args = parser.parse_args()
    if min(args.shape) < 1:
        parser.error("shape dimensions must be positive")
    manifest = json.loads(args.manifest.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    failures = {}
    for partition in ("train", "val", "test"):
        destination = args.output / partition
        destination.mkdir()
        if partition == "test" and args.skip_test:
            continue
        subjects = [s for s, row in manifest["subjects"].items() if row["partition"] == partition]
        for subject in sorted(subjects)[:args.limit]:
            rng = np.random.default_rng([manifest["seed"], int(subject[1:])])
            try:
                prepare_subject(args.root / subject, destination, args.shape, rng)
            except (OSError, ValueError, nib.filebasedimages.ImageFileError) as error:
                failures[subject] = str(error)
    (args.output / "failures.json").write_text(json.dumps(failures, indent=2))
    return bool(failures)


if __name__ == "__main__":
    raise SystemExit(main())
