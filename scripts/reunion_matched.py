"""Export the frozen benchmark cohort for fixed-slot and slice models."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from prjiav.cohort import ORGANS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--single-slice", action="store_true")
    args = parser.parse_args()
    partitions = json.loads((args.source / "partitions.json").read_text())["subjects"]
    assert sum(map(len, partitions.values())) == len(set().union(*partitions.values()))
    stride = 4
    subjects = {}
    for split, names in partitions.items():
        fixed_split = args.output / "fixed" / {"train": "train", "tune": "val", "holdout": "test"}[split]
        slice_split = {"train": "train", "tune": "val", "holdout": "test"}[split]
        slices = args.output / "slices"
        images = slices / "images" / slice_split
        labels = slices / "labels" / slice_split
        for folder in (fixed_split, images, labels):
            folder.mkdir(parents=True, exist_ok=True)
        for subject in names:
            with np.load(args.source / split / f"{subject}.npz") as data:
                ct, masks, boxes, present = (data[key] for key in ("ct", "masks", "boxes", "present"))
            if not args.single_slice:
                np.savez(fixed_split / f"{subject}_source.npz", image=((np.clip(ct, -200, 300).astype(np.float32) - 50) / 250).astype(np.float16),
                         boxes=boxes, present=present, completeness=np.full(4, -1), quality=np.array(0))
            zsize, height, width = ct.shape
            dims = np.array([width, height, zsize])
            organs = [{"status": "present", "box_voxel_half_open": (box.reshape(2, 3) * dims).tolist()}
                      if flag == 1 else {"status": "indeterminate"} for box, flag in zip(boxes, present)]
            subjects[subject] = {"shape_xyz": dims.tolist(), "partition": slice_split, "organs": organs}
            ct = np.rint((np.clip(ct, -200, 300) + 200) * (255 / 500)).astype(np.uint8)
            for z in range(0, zsize, stride):
                name = f"{subject}_{z:05d}"
                indices = np.clip([z - 1, z, z + 1], 0, zsize - 1)
                if args.single_slice:
                    indices[:] = z
                Image.fromarray(ct[indices].transpose(1, 2, 0)).save(images / f"{name}.png")
                lines = []
                for organ in range(len(ORGANS)):
                    ys, xs = np.nonzero(masks[z] & (1 << organ))
                    if len(xs):
                        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
                        lines.append(f"{organ} {(x0+x1)/(2*width)} {(y0+y1)/(2*height)} {(x1-x0)/width} {(y1-y0)/height}\n")
                (labels / f"{name}.txt").write_text("".join(lines))
        print(split, len(names), flush=True)
    (slices / "data.yaml").write_text(json.dumps({"path": str(slices.resolve()), "train": "images/train",
                                                  "val": "images/val", "test": "images/test", "names": ORGANS}))
    (slices / "volumes.json").write_text(json.dumps({"stride": stride, "organs": ORGANS, "subjects": subjects}))


if __name__ == "__main__":
    main()
