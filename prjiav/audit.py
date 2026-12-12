"""Inspect TotalSegmentator CT images and masks in their native voxel grid."""
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from prjiav.annotations import physical_box

ORGANS = ("liver", "kidney_left", "kidney_right", "spleen")


def mask_geometry(mask):
    """Return a half-open voxel box and identify contact with image faces."""
    occupied = [np.flatnonzero(mask.any(axis=tuple(j for j in range(3) if j != i)))
                for i in range(3)]
    if not occupied[0].size:
        return {"status": "empty"}
    lo = [int(axis[0]) for axis in occupied]
    hi = [int(axis[-1]) + 1 for axis in occupied]
    return {
        "status": "present",
        "box_voxel_half_open": [lo, hi],
        "touches_low_face": [x == 0 for x in lo],
        "touches_high_face": [x == n for x, n in zip(hi, mask.shape)],
    }


def audit(subject, output, organs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    image = nib.load(subject / "ct.nii.gz")
    ct = image.get_fdata(dtype=np.float32)
    if ct.ndim != 3:
        raise ValueError(f"Expected a 3D CT, got {ct.shape}")
    finite = ct[np.isfinite(ct)]
    if not finite.size:
        raise ValueError("CT contains no finite voxel")
    status = {
        "subject": subject.name,
        "shape": ct.shape,
        "spacing_mm": [float(value) for value in image.header.get_zooms()[:3]],
        "orientation": nib.aff2axcodes(image.affine),
        "affine": image.affine.tolist(),
        "stored_dtype": str(image.get_data_dtype()),
        "scale": [float(image.dataobj.slope), float(image.dataobj.inter)],
        "intensity_percentiles": dict(zip(
            ("0", "1", "50", "99", "100"),
            np.percentile(finite, [0, 1, 50, 99, 100]).tolist(),
        )),
        "nonfinite_voxels": int(ct.size - finite.size),
        "organs": {},
    }
    fig, panels = plt.subplots(1, 4, figsize=(15, 4))
    center = tuple(n // 2 for n in ct.shape)
    for axis, panel in enumerate(panels[:3]):
        panel.imshow(np.take(ct, center[axis], axis=axis).T,
                     cmap="gray", origin="lower", vmin=-200, vmax=300)
        panel.set_title(f"Voxel axis {axis} · slice {center[axis]}")
    for organ in organs:
        path = subject / "segmentations" / f"{organ}.nii.gz"
        if not path.is_file():
            status["organs"][organ] = {"status": "missing"}
            continue
        try:
            label = nib.load(path)
            if label.shape != image.shape or not np.allclose(
                label.affine, image.affine, atol=1e-4, rtol=0
            ):
                status["organs"][organ] = {"status": "grid_mismatch"}
                continue
            values = np.asarray(label.dataobj)
            if not np.all((values == 0) | (values == 1)):
                status["organs"][organ] = {"status": "nonbinary_mask"}
                continue
            mask = values == 1
            status["organs"][organ] = mask_geometry(mask)
            geometry = status["organs"][organ]
            if geometry["status"] == "present":
                geometry["box_world_mm"] = physical_box(
                    geometry["box_voxel_half_open"], image.affine
                )
            for axis, panel in enumerate(panels[:3]):
                plane = np.take(mask, center[axis], axis=axis).T
                if plane.any() and not plane.all():
                    panel.contour(plane, levels=[0.5], linewidths=0.8)
        except (OSError, ValueError, nib.filebasedimages.ImageFileError) as error:
            status["organs"][organ] = {"status": "error", "error": str(error)}
    panels[3].hist(finite[::max(1, finite.size // 200_000)], bins=100)
    panels[3].set_xlabel("Scaled CT intensity")
    output.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output / f"{subject.name}.png", dpi=120)
    plt.close(fig)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("subjects", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--organs", nargs="+", default=ORGANS)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    reports = []
    for subject in args.subjects:
        try:
            reports.append(audit(subject, args.output, args.organs))
        except (OSError, ValueError, nib.filebasedimages.ImageFileError) as error:
            reports.append({"subject": subject.name, "error": str(error)})
    (args.output / "audit.json").write_text(json.dumps(reports, indent=2))
    return int(any("error" in report for report in reports))


if __name__ == "__main__":
    raise SystemExit(main())
