"""Measure frozen-checkpoint sensitivity to CT resampling and profile HU checks."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import torch
from torch import nn

from prjiav.dense_model import DenseModel, component_boxes, windows
from prjiav.hu_reference import intensity_features
from prjiav.resampling import output_affine, resample_hu
from prjiav.train import detection_metrics, iou3d


def hu_profile(weights, source, subjects):
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    center, scale = checkpoint["center"], checkpoint["scale"]
    model = nn.Sequential(nn.Linear(center.numel(), 48), nn.SiLU(), nn.Linear(48, 5)).eval()
    model.load_state_dict(checkpoint["model"])
    stages = {"load": [], "features": [], "forward": []}
    for subject in subjects:
        start = perf_counter()
        volume = nib.load(source / subject / "ct.nii.gz").get_fdata(dtype=np.float32)
        stages["load"].append((perf_counter() - start) * 1000)
        values = volume.ravel(order="K")
        sample = values[::max(1, values.size // 80_000)]
        start = perf_counter()
        features = (torch.from_numpy(intensity_features(sample[np.isfinite(sample)])) - center) / scale
        stages["features"].append((perf_counter() - start) * 1000)
    with torch.inference_mode():
        for _ in range(50):
            model(features)
        for _ in range(20):
            start = perf_counter()
            for _ in range(500):
                model(features)
            stages["forward"].append((perf_counter() - start) * 2)
    return {"parameters": sum(p.numel() for p in model.parameters()), "checkpoint_bytes": weights.stat().st_size,
            "scans": len(subjects), "cpu_threads": torch.get_num_threads(),
            "ms": {key: np.percentile(values, [50, 95]).tolist() for key, values in stages.items()}}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "prepared", "dense", "hu", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    part = json.loads((args.prepared / "partitions.json").read_text())["subjects"]
    subjects = part["holdout"]
    device = torch.device(args.device)
    cuda = device.type == "cuda"
    memory_format = torch.channels_last_3d if cuda else torch.contiguous_format
    ckpt = torch.load(args.dense, map_location="cpu", weights_only=True)
    model = DenseModel().to(device=device, memory_format=memory_format).eval()
    model.load_state_dict(ckpt["model"])
    modes = ("Linéaire 96³", "Gaussien 96³", "Lanczos 96³", "Lanczos 128³", "Lanczos ≈4 mm")
    results = {name: [] for name in modes}
    for idx, subject in enumerate(subjects):
        source = nib.as_closest_canonical(nib.load(args.source / subject / "ct.nii.gz"))
        ct = source.get_fdata(dtype=np.float32)
        spacing = nib.affines.voxel_sizes(source.affine)
        shapes = [(96, 96, 96)] * 3 + [(128, 128, 128),
                  tuple(np.maximum(1, np.rint(np.asarray(ct.shape) * spacing / 4).astype(int)))]
        with np.load(args.prepared / "holdout" / f"{subject}.npz") as labels:
            target, present = labels["boxes"], labels["present"]
        if idx == 0:
            fig, axes = plt.subplots(1, 4, figsize=(13, 4), layout="constrained")
            axes[0].imshow(ct[:, :, ct.shape[2] // 2].T, cmap="gray", vmin=-200, vmax=300,
                           origin="lower", aspect=spacing[1] / spacing[0])
            axes[0].set_title("Grille native")
            axes[0].axis("off")
        for j, (name, method, shape) in enumerate(zip(modes, ("linear", "gaussian", "lanczos", "lanczos", "lanczos"), shapes)):
            start = perf_counter()
            resized = resample_hu(ct, shape, method)
            cpu_ms = (perf_counter() - start) * 1000
            actual_spacing = nib.affines.voxel_sizes(output_affine(source.affine, ct.shape, shape))
            if idx == 0 and j < 3:
                ax = axes[j + 1]
                ax.imshow(resized[:, :, shape[2] // 2].T, cmap="gray", vmin=-200, vmax=300,
                          origin="lower", aspect=actual_spacing[1] / actual_spacing[0])
                ax.set_title(name)
                ax.axis("off")
            array = np.rint(resized).astype(np.int16).transpose(2, 1, 0).copy()
            if method == "linear":
                with np.load(args.prepared / "holdout" / f"{subject}.npz") as baseline:
                    np.testing.assert_array_equal(array, baseline["ct"])
            image = windows(torch.from_numpy(array)[None].to(device)).contiguous(memory_format=memory_format)
            if cuda:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            with torch.autocast(device.type, enabled=cuda):
                logits = model(image)
            if cuda:
                torch.cuda.synchronize()
            elapsed = (perf_counter() - start) * 1000
            vram = torch.cuda.max_memory_allocated() if cuda else None
            boxes, scores, detected = component_boxes(logits.float().sigmoid()[0].cpu().numpy(), ckpt["threshold"])
            results[name].append((present, scores, iou3d(boxes, target), detected, actual_spacing, shape,
                                  cpu_ms, elapsed, vram))
            del image, logits
        if idx == 0:
            fig.suptitle("Même scanner, même champ de vue · fenêtre [−200, 300] HU")
            fig.savefig(args.output / "reechantillonnage.png", dpi=180)
            plt.close(fig)
        print(f"{idx+1}/{len(subjects)}", flush=True)
    report = {}
    for name, records in results.items():
        present, scores, overlap, detected, spacing, shape, cpu, forward, vram = map(np.array, zip(*records))
        report[name] = {"ap3d": detection_metrics(present, scores, overlap, detected),
                        "spacing_mm_10_50_90": np.percentile(spacing, [10, 50, 90], axis=0).tolist(),
                        "shape_10_50_90": np.percentile(shape, [10, 50, 90], axis=0).tolist(),
                        "resample_p50_ms": float(np.median(cpu)), "forward_p50_ms": float(np.median(forward[1:])),
                        "forward_peak_mib": float(max(vram) / 2**20) if cuda else None}
    checker = np.indices((192, 192, 24)).sum(axis=0) % 2 * 1000
    # Odd output ratio: linear interpolation folds the checkerboard into lower frequencies.
    alias = {method: float(np.std(resample_hu(checker, (77, 77, 24), method)[3:-3, 3:-3]))
             for method in ("linear", "gaussian", "lanczos")}
    hu = hu_profile(args.hu, args.source, subjects[:20])
    (args.output / "geometry.json").write_text(json.dumps({"subjects": len(subjects), "options": vars(args),
        "torch": torch.__version__, "alias_std_hu": alias, "hu": hu, "model": report}, default=str, indent=2))


if __name__ == "__main__":
    main()
