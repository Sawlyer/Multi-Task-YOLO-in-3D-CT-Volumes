"""Export native XY triplets on a common axial sampling grid."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image

from prjiav.audit import mask_geometry
from prjiav.cohort import ORGANS


def export(source, output, split, subject, depth, stride, amos_orientation=None, amos_triplets=False):
    folder = source / subject
    image = nib.as_closest_canonical(nib.load(folder / "ct.nii.gz"))
    ct = image.get_fdata(dtype=np.float32)
    masks = []
    for organ in ORGANS:
        mask = nib.as_closest_canonical(nib.load(folder / "segmentations" / f"{organ}.nii.gz"))
        if mask.shape != ct.shape or not np.allclose(mask.affine, image.affine):
            raise ValueError(f"{subject}: CT / mask grid mismatch")
        masks.append(np.asarray(mask.dataobj) != 0)
    width, height, native_depth = ct.shape
    geometry = [mask_geometry(mask) for mask in masks]
    for organ in geometry:
        if organ["status"] == "present":
            box = np.array(organ["box_voxel_half_open"], dtype=float)
            box[..., 2] *= depth / native_depth
            organ["box_voxel_half_open"] = box.tolist()
    for index in range(0, depth, stride):
        samples = np.clip(np.floor((np.arange(index - 1, index + 2) + .5)
                                   * native_depth / depth).astype(int), 0, native_depth - 1)
        name = f"{subject}_{index:05d}"
        if amos_orientation:
            from prjiav.fast_filter import input_slice, input_triplet
            rgb = input_triplet(ct,samples[1],amos_orientation) if amos_triplets else input_slice(ct[:, :, samples[1]], amos_orientation)
        else:
            rgb = np.rint((np.clip(ct[:, :, samples], -200, 300) + 200) * .51).astype(np.uint8).transpose(1, 0, 2)
        Image.fromarray(rgb).save(output / "images" / split / f"{name}.png")
        lines = []
        for i, mask in enumerate(masks):
            x, y = np.nonzero(mask[:, :, samples[1]])
            if x.size:
                x0, x1, y0, y1 = x.min(), x.max() + 1, y.min(), y.max() + 1
                cx, cy = (x0+x1)/(2*width), (y0+y1)/(2*height)
                sx, sy = (x1-x0)/width, (y1-y0)/height
                if amos_orientation in ("yx", "flip"):
                    cx, cy, sx, sy = cy, cx, sy, sx
                    if amos_orientation == "flip":
                        cx, cy = 1-cx, 1-cy
                lines.append(f"{i} {cx} {cy} {sx} {sy}\n")
        (output / "labels" / split / f"{name}.txt").write_text("".join(lines))
    return subject, {"partition": split, "shape_xyz": [width, height, depth], "organs": geometry}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "partitions", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--amos-orientation", choices=("yx", "xy", "flip"),
                        help="Use the previous AMOS grayscale input convention")
    parser.add_argument("--amos-triplets", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    partitions = json.loads(args.partitions.read_text())["subjects"]
    subjects = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for group, split in (("train", "train"), ("tune", "val"), ("holdout", "test")):
            for kind in ("images", "labels"):
                (args.output / kind / split).mkdir(parents=True)
            jobs = [pool.submit(export, args.source, args.output, split, subject, 96, args.stride, args.amos_orientation, args.amos_triplets)
                    for subject in partitions[group]]
            subjects.update(job.result() for job in jobs)
            print(split, len(jobs), flush=True)
    (args.output / "volumes.json").write_text(json.dumps({"stride": args.stride, "organs": ORGANS, "subjects": subjects}))
    (args.output / "data.yaml").write_text(json.dumps({"path": str(args.output.resolve()), "train": "images/train",
        "val": "images/val", "test": "images/test", "names": ORGANS}))


if __name__ == "__main__":
    main()
