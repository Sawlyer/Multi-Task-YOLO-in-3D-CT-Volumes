"""Light residual axial coverage head sharing the YOLO detector's forward pass."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from prjiav.annotations import physical_box
from prjiav.cohort import ORGANS
from prjiav.fast_filter import assemble
from prjiav.hu_reference import CLASSES, intensity_features
from prjiav.infer import load_volume
from prjiav.joint_yolo import JointYOLO, decode, sampled_input


class AxialCoverageResidual(nn.Module):
    """Learn short-range evidence and preserve relative position along the scan."""

    def __init__(self, feature_dim=256, bins=6):
        super().__init__()
        self.bins = bins
        self.slice_embedding = nn.Sequential(nn.LayerNorm(feature_dim), nn.Linear(feature_dim, 8), nn.SiLU())
        self.local = nn.Conv1d(13, 16, 3, padding=1)
        self.context = nn.Conv1d(16, 16, 3, padding=2, dilation=2)
        self.readout = nn.Linear(16 * bins, 4 * 3)
        # With a zero residual, the transferred v3 is unchanged at epoch zero.
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self, visual, confidence):
        batch, slices, _ = visual.shape
        position = torch.linspace(0, 1, slices, device=visual.device, dtype=visual.dtype)
        position = position[None, None].expand(batch, 1, -1)
        embedding = self.slice_embedding(visual).transpose(1, 2)
        sequence = torch.cat((embedding, confidence, position), dim=1)
        local = F.silu(self.local(sequence))
        contextual = local + F.silu(self.context(local))
        pooled = F.adaptive_avg_pool1d(contextual, self.bins).flatten(1)
        return self.readout(pooled).reshape(batch, 4, 3)


class AxialJointYOLO(JointYOLO):
    """Joint detector, coverage and HU model with one additional axial head."""

    def __init__(self, base_checkpoint):
        super().__init__(base_checkpoint, variant=2)
        self.axial = AxialCoverageResidual()

    def forward(self, gray, hu):
        predictions, coverage, quality = super().forward(gray, hu)
        batch, slices = gray.shape[:2]
        maps = predictions if self.detector.training else predictions[1]
        confidence = torch.stack([x[:, -4:].float().sigmoid().amax((2, 3)) for x in maps]).amax(0)
        confidence = confidence.reshape(batch, slices, 4).transpose(1, 2)
        delta = self.axial(self.feature.reshape(batch, slices, -1), confidence)
        return predictions, coverage + delta, quality


def load_architecture(base_checkpoint, state, architecture=None):
    """Load both original and axial checkpoints; allow only new axial weights missing."""
    architecture_type = architecture or state.get("architecture", "reference")
    if architecture_type not in {"reference", "axial"}:
        raise ValueError(f"Unknown joint architecture: {architecture_type}")
    model = AxialJointYOLO(base_checkpoint) if architecture_type == "axial" else JointYOLO(base_checkpoint, 2)
    if architecture_type == "axial" and state.get("architecture") != "axial":
        missing, unexpected = model.load_state_dict(state["model"], strict=False)
        expected = {key for key, _ in model.named_parameters() if key.startswith("axial.")}
        if set(missing) != expected or unexpected:
            raise RuntimeError(f"Unexpected transfer mismatch: {missing}, {unexpected}")
    else:
        model.load_state_dict(state["model"])
    return model


@torch.inference_mode()
def infer_scan(model, state, volume, affine, device):
    config = state["config"]
    gray, _ = sampled_input(volume, config["size"], config["count"])
    values = volume.ravel(order="K")
    raw = torch.tensor(intensity_features(values[::max(1, values.size // 80000)]))
    raw = (raw - state["hu_mean"]) / state["hu_scale"]
    with torch.autocast(device.type, enabled=device.type == "cuda"):
        prediction, cover, quality = model(torch.from_numpy(gray)[None].to(device), raw[None].to(device))
    if "coverage_bias" in config:
        cover = cover + torch.tensor(config["coverage_bias"], device=device)
    if "hu_bias" in config:
        quality = quality + torch.tensor(config["hu_bias"], device=device)
    records = decode(prediction, config["count"], config["size"])
    coverage_labels = ("covered_proxy", "partially_cropped", "cropped_outside")
    organs = {}
    for i, organ in enumerate(ORGANS):
        proposal = assemble(records[i], config["count"], config["threshold"], config["gap"])
        p = dict(zip(coverage_labels, cover[0, i].softmax(0).tolist()))
        bounds = np.asarray(proposal["box"]).reshape(2, 3) * volume.shape if proposal else None
        organs[organ] = {
            "box_ras_mm": physical_box(bounds, affine) if bounds is not None else None,
            "coverage_proxy": max(p, key=p.get) if proposal else "indeterminate",
            "coverage_scores": p,
            "score": proposal["score"] if proposal else None,
        }
    return {"organs": organs, "quality_scores": dict(zip(CLASSES, quality[0].softmax(0).tolist()))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "base", "checkpoint"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = load_architecture(args.base, state).to(device).eval()
    volume, affine = load_volume(args.source)
    print(json.dumps(infer_scan(model, state, volume, affine, device), indent=2))


if __name__ == "__main__":
    main()
