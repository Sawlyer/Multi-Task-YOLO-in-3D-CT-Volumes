"""Evaluate slice counts on tuning subjects only; no training or checkpoint changes."""
import argparse
import gzip
import json
import platform
import subprocess
from pathlib import Path
from time import perf_counter

import nibabel as nib
import numpy as np
import torch

from prjiav.audit import mask_geometry
from prjiav.cohort import ORGANS
from prjiav.corruptions import perturb_intensity
from prjiav.fast_filter import assemble
from prjiav.hu_reference import intensity_features
from prjiav.joint_yolo import JointYOLO, decode, sampled_input
from scripts.improve_joint_filter import choose, metrics
from scripts.shared_filter_heads import transformations


def scenarios(source, subject):
    folder = source / subject
    image = nib.as_closest_canonical(nib.load(folder / "ct.nii.gz"))
    ct = image.get_fdata(dtype=np.float32)
    masks = []
    for organ in ORGANS:
        mask = nib.as_closest_canonical(nib.load(folder / "segmentations" / f"{organ}.nii.gz"))
        if mask.shape != ct.shape or not np.allclose(mask.affine, image.affine):
            raise ValueError("Incompatible CT/mask grids")
        masks.append(np.asarray(mask.dataobj) != 0)
    depth = ct.shape[2]
    rng = np.random.default_rng([2032, int(subject[1:])])
    remove = int(depth * rng.choice([.25, .4]))
    cut = (remove, depth) if rng.integers(2) else (0, depth - remove)
    variants = [(0, depth, 0, {}, True), (*cut, 0, {}, False),
                (0, depth - int(depth * .55), 0, {}, False)]
    variants.extend((0, depth, i + 1, p, False) for i, p in enumerate(transformations(rng, False)))
    for start, stop, quality, corruption, original in variants:
        crop = ct[:, :, start:stop]
        cover, boxes, present = [], [], []
        for mask in masks:
            cropped = mask[:, :, start:stop]
            total, kept = int(mask.sum()), int(cropped.sum())
            cover.append(-1 if not total else 2 if not kept else 0 if kept == total else 1)
            present.append(1 if kept else -1)
            geom = mask_geometry(cropped)
            boxes.append((np.array(geom["box_voxel_half_open"]) / crop.shape).ravel().tolist()
                         if kept else [0.] * 6)
        transform = (lambda v: perturb_intensity(v, **corruption)) if corruption else None
        values = crop.ravel(order="K")
        sample = values[::max(1, values.size // 80000)]
        hu = intensity_features(transform(sample) if transform else sample)
        case = dict(subject=subject, original=original, quality=quality, cover=cover,
                    present=present, boxes=boxes, hu=hu)
        yield case, crop, transform


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "partitions", "base", "checkpoint", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--counts", type=int, nargs="+", default=[8, 12, 16, 20, 24, 26, 32, 40, 48])
    parser.add_argument("--size", type=int, help="Override square slice resolution (multiple of 32)")
    args = parser.parse_args()
    if args.size is not None and (args.size < 32 or args.size % 32):
        parser.error("--size must be a positive multiple of 32")
    if any(count < 1 for count in args.counts) or len(set(args.counts)) != len(args.counts):
        parser.error("--counts must contain distinct positive integers")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(2032)
    subjects = json.loads(args.partitions.read_text())["subjects"]["tune"]
    if len(subjects) != 25:
        raise ValueError("Expected the frozen 25-subject tuning partition")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = JointYOLO(args.base, state["variant"]).cuda().eval()
    model.load_state_dict(state["model"])
    config = state["config"]
    size = args.size or config["size"]
    rows = {count: [] for count in args.counts}
    times = {count: [] for count in args.counts}
    files = {count: gzip.open(args.output / f"cases-{count}.jsonl.gz", "wt", encoding="utf-8")
             for count in args.counts}
    started = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    try:
        for subject in subjects:
            for case, crop, transform in scenarios(args.source, subject):
                hu = (torch.from_numpy(case["hu"]) - state["hu_mean"]) / state["hu_scale"]
                hu = hu[None].cuda()
                for count in args.counts:
                    gray, _ = sampled_input(crop, size, count, transform)
                    gray = torch.from_numpy(gray)[None].cuda()
                    if case["original"]:
                        torch.cuda.synchronize()
                        tick = perf_counter()
                    with torch.autocast("cuda"):
                        prediction, cover, quality = model(gray, hu)
                    records = decode(prediction, count, size)
                    cover = cover + torch.tensor(config.get("coverage_bias", [0.] * 3), device="cuda")
                    quality = quality + torch.tensor(config.get("hu_bias", [0.] * 5), device="cuda")
                    cover = cover[0].cpu().numpy()
                    quality = quality[0].cpu().numpy()
                    if case["original"]:
                        for organ in records:
                            assemble(organ, count, config["threshold"], config["gap"])
                        torch.cuda.synchronize()
                        times[count].append((perf_counter() - tick) * 1000)
                    cover_pred, hu_pred = cover.argmax(-1), int(quality.argmax())
                    target = {key: value for key, value in case.items() if key != "hu"}
                    target.update(coverage_logits=cover.tolist(), hu_logits=quality.tolist(),
                                  coverage_prediction=cover_pred.tolist(), hu_prediction=hu_pred,
                                  detections=records)
                    files[count].write(json.dumps(target) + "\n")
                    rows[count].append((case, records, cover_pred, hu_pred))
            print(f"tune {subject} complete", flush=True)
    finally:
        for file in files.values():
            file.close()
    report = dict(subjects=subjects, seed=2032, size=size, checkpoint_config=config,
                  gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  python=platform.python_version(), peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                  latency_scope="Preprocessed input already on GPU; forward, decode, logits transfer and fixed-threshold assembly; no warmup exclusion",
                  elapsed_seconds=perf_counter() - started, results={})
    for count in args.counts:
        selected = choose(rows[count], count)
        selected["size"] = size
        fixed = {**config, "count": count, "size": size}
        report["results"][str(count)] = dict(selected_config=selected, tuned=metrics(rows[count], selected),
                                             fixed_config=fixed, fixed=metrics(rows[count], fixed),
                                             latency_ms=dict(p50=float(np.median(times[count])),
                                                             p95=float(np.percentile(times[count], 95)),
                                                             samples=times[count]))
        (args.output / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("count", count, "config", selected, "AP50", report["results"][str(count)]["tuned"]["ap3d"]["0.5"]["mean"], flush=True)


if __name__ == "__main__":
    main()
