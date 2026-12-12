"""Export canonical axial three-slice images and per-slice YOLO detection labels."""
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image

from prjiav.audit import mask_geometry
from prjiav.cohort import ORGANS


def export_subject(subject, images, labels, stride):
    source = nib.as_closest_canonical(nib.load(subject / "ct.nii.gz"))
    ct = source.get_fdata(dtype=np.float32)
    if ct.ndim != 3 or not np.isfinite(ct).all():
        raise ValueError(f"{subject.name}: invalid 3D CT")
    masks = []
    for organ in ORGANS:
        path = subject / "segmentations" / f"{organ}.nii.gz"
        if not path.is_file():
            raise ValueError(f"{subject.name}: missing {organ} mask")
        label = nib.as_closest_canonical(nib.load(path))
        if label.shape != source.shape or not np.allclose(label.affine, source.affine, atol=1e-4, rtol=0):
            raise ValueError(f"{subject.name}: CT and {organ} grids differ")
        values = np.asarray(label.dataobj)
        if not ((values == 0) | (values == 1)).all():
            raise ValueError(f"{subject.name}: non-binary {organ} mask")
        masks.append(values == 1)
    width, height, depth = ct.shape
    annotations = [mask_geometry(mask) for mask in masks]
    ct = np.rint((np.clip(ct, -200, 300) + 200) * (255.0 / 500)).astype(np.uint8)
    for z in range(0, depth, stride):
        positions = [max(z - 1, 0), z, min(z + 1, depth - 1)]
        rgb = ct[:, :, positions].transpose(1, 0, 2)
        name = f"{subject.name}_{z:05d}"
        lines = []
        for organ, mask in enumerate(masks):
            x, y = np.nonzero(mask[:, :, z])
            if not x.size:
                continue
            x0, x1, y0, y1 = x.min(), x.max() + 1, y.min(), y.max() + 1
            coords = ((x0 + x1) / (2 * width), (y0 + y1) / (2 * height),
                      (x1 - x0) / width, (y1 - y0) / height)
            lines.append(f"{organ} " + " ".join(f"{value:.8f}" for value in coords))
        Image.fromarray(rgb).save(images / f"{name}.png")
        (labels / f"{name}.txt").write_text("".join(line + "\n" for line in lines))
    return {"shape_xyz": [width, height, depth], "organs": annotations}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--skip-test", action="store_true", help="Leave the official test unprocessed")
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("stride must be positive")
    manifest = json.loads(args.manifest.read_text())
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    volumes = {}
    for partition in ("train", "val", "test"):
        images = output / "images" / partition
        labels = output / "labels" / partition
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        if partition == "test" and args.skip_test:
            continue
        subjects = [s for s, row in manifest["subjects"].items() if row["partition"] == partition]
        for subject in sorted(subjects)[:args.limit]:
            volumes[subject] = export_subject(args.root / subject, images, labels, args.stride)
            volumes[subject]["partition"] = partition
    config = {"train": "images/train", "val": "images/val",
              "test": "images/test", "names": list(ORGANS)}
    # JSON is a valid YAML document and avoids an extra dependency.
    (output / "data.yaml").write_text(json.dumps(config, indent=2) + "\n")
    (output / "volumes.json").write_text(json.dumps(
        {"stride": args.stride, "organs": ORGANS, "subjects": volumes}, indent=2
    ) + "\n")


if __name__ == "__main__":
    main()
