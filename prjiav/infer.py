"""Run the pilot on one NIfTI volume or one classic DICOM CT series."""
import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

import nibabel as nib
import numpy as np
import torch

from prjiav.annotations import physical_box
from prjiav.cohort import ORGANS
from prjiav.dicom import load_series
from prjiav.model import PilotModel
from prjiav.prepare import model_array


def load_volume(source):
    if source.is_dir():
        volume, affine = load_series(sorted(source.glob("*.dcm")))
        image = nib.Nifti1Image(volume, affine)
    else:
        image = nib.load(source)
    canonical = nib.as_closest_canonical(image)
    volume = canonical.get_fdata(dtype=np.float32)
    if volume.ndim != 3 or not np.isfinite(volume).all():
        raise ValueError("Expected finite volumetric CT data")
    return volume, canonical.affine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--min-component-score", type=float, help="Optional dense model abstention threshold")
    parser.add_argument("--shape", nargs=3, type=int,
                        metavar=("X", "Y", "Z"), help="Resolution for legacy fixed-box checkpoints")
    args = parser.parse_args()
    if args.min_component_score is not None and not 0 <= args.min_component_score <= 1:
        parser.error("--min-component-score must be between 0 and 1")
    volume, affine = load_volume(args.source)
    checkpoint = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
    if "threshold" in checkpoint and "shape_xyz" in checkpoint:
        from prjiav.dense_infer import localize
        if args.shape and args.shape != checkpoint["shape_xyz"]:
            parser.error("--shape must match the dense checkpoint resolution")
        print(json.dumps(localize(checkpoint, volume, affine, torch.device(args.device),
                                  min_component_score=args.min_component_score), indent=2))
        return
    if args.min_component_score is not None:
        parser.error("--min-component-score requires a dense checkpoint")
    if args.shape is None:
        parser.error("--shape is required for legacy fixed-box checkpoints")
    with redirect_stdout(sys.stderr):
        model = PilotModel(checkpoint["mode"]).to(args.device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    with torch.inference_mode():
        image_tensor = torch.from_numpy(model_array(volume, args.shape))
        box, presence, completeness, quality = model(
            image_tensor[None, None].to(device=args.device, dtype=torch.float32)
        )
        bounds = box[0].cpu().numpy().reshape(4, 2, 3) * np.asarray(volume.shape)
        probability = presence[0].sigmoid().tolist()
        categories = completeness[0].softmax(-1).tolist()
        quality_scores = quality[0].softmax(-1).tolist()
    result = {"organs": {}}
    for i, organ in enumerate(ORGANS):
        item = {
            "presence_probability": probability[i],
            "box_voxel_half_open": bounds[i].tolist(),
            "box_ras_mm": physical_box(bounds[i], affine),
        }
        if checkpoint.get("multitask", True):
            item["completeness_probabilities"] = dict(zip(
                ("covered_proxy", "truncated", "outside"), categories[i]
            ))
        result["organs"][organ] = item
    if checkpoint.get("multitask", True):
        result["quality_probabilities"] = dict(zip(
            ("source", "offset", "gain", "clip", "quantize"), quality_scores
        ))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
