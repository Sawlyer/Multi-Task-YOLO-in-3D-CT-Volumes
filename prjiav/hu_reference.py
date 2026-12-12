"""Fit an intensity-only reference on paired synthetic CT corruptions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from prjiav.corruptions import perturb_intensity


CLASSES = ("source", "offset", "gain", "clip", "quantize")
BINS = np.linspace(-1600, 2400, 101)


def intensity_features(values):
    percentiles = np.quantile(values, [0, .001, .01, .05, .1, .25, .5, .75, .9, .95, .99, .999, 1])
    hist = np.histogram(values, bins=BINS)[0] / len(values)
    modes = BINS[:-1]
    air = (modes >= -1400) & (modes <= -400)
    air_mode = modes[air][hist[air].argmax()] if hist[air].sum() else 0
    plates = [np.mean(np.abs(values - edge) <= .125) for edge in (percentiles[0], percentiles[-1])]
    lattice = [np.mean(np.abs(values / step - np.rint(values / step)) < 0.125 / step)
               for step in (8, 16, 24, 32, 48, 64, 80)]
    return np.concatenate((percentiles / 1000, hist, [air_mode / 1000], plates, lattice)).astype(np.float32)


def variants(values, rng, protocol):
    sign = rng.choice([-1, 1])
    if protocol == "stress":
        shift = sign * rng.uniform(60, 100)
        gain = rng.choice([.8, 1.2])
        bounds = (-350., 550.)
        step = 16
    elif protocol == "wide":
        shift = sign * rng.uniform(45, 260)
        gain = rng.uniform(.45, .90) if rng.random() < .7 else rng.uniform(1.10, 1.35)
        bounds = (rng.uniform(-450, -100), rng.uniform(200, 650))
        step = int(rng.choice([12, 16, 24, 32, 48, 64, 80]))
    else:
        shift = sign * rng.uniform(140, 260)
        gain = rng.uniform(.45, .65)
        bounds = (rng.uniform(-200, -100), rng.uniform(200, 300))
        step = int(rng.choice([48, 64, 80]))
    return (values, perturb_intensity(values, offset=shift), perturb_intensity(values, gain=gain),
            perturb_intensity(values, clip=bounds), perturb_intensity(values, step=step))


def subject_features(root, subject, seed, protocols):
    image = nib.load(root / subject / "ct.nii.gz")
    values = image.get_fdata(dtype=np.float32).ravel(order="K")
    rng = np.random.default_rng([seed, int(subject[1:])])
    spacing = max(1, values.size // 80_000)
    sample = values[rng.integers(spacing)::spacing]
    sample = sample[np.isfinite(sample)]
    if not sample.size:
        raise ValueError(f"{subject}: no finite voxel samples")
    return tuple(np.stack([intensity_features(case) for case in variants(sample, rng, protocol)])
                 for protocol in protocols)


def run(args):
    import torch
    from torch import nn
    from prjiav.train import f1

    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    subjects = json.loads(args.partitions.read_text())["subjects"]
    if args.external_holdout is not None:
        held = json.loads((args.external_holdout / "manifest.json").read_text())["subjects"]
        if not held or any(item["partition"] != "val" for item in held.values()):
            raise ValueError("External HU holdout must contain validation subjects")
        previous = {s for members in subjects.values() for s in members}
        if previous.intersection(held):
            raise ValueError("External HU holdout overlaps the development cohort")
        subjects["holdout"] = sorted(held)
    groups = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for partition, members in subjects.items():
            root = args.external_holdout if partition == "holdout" and args.external_holdout else args.root
            protocols = ("original", "stress") if partition == "holdout" else (args.protocol,)
            jobs = [pool.submit(subject_features, root, subject, args.seed, protocols) for subject in members]
            measurements = tuple(zip(*(job.result() for job in jobs)))
            groups[partition] = np.concatenate(measurements[0])
            if partition == "holdout":
                groups["holdout_stress"] = np.concatenate(measurements[1])
            print(f"{partition}: {len(members)} subjects", flush=True)
    features = torch.from_numpy(groups["train"])
    center = features.mean(dim=0)
    scale = features.std(dim=0).clamp_min(.01)
    targets = torch.arange(len(CLASSES)).repeat(len(subjects["train"]))
    model = nn.Sequential(nn.Linear(features.shape[1], 48), nn.SiLU(), nn.Linear(48, len(CLASSES)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    for _ in range(60):
        model.train()
        for ids in torch.randperm(len(features)).split(128):
            optimizer.zero_grad(set_to_none=True)
            logits = model((features[ids] - center) / scale)
            loss = nn.functional.cross_entropy(logits, targets[ids])
            loss.backward()
            optimizer.step()
    model.eval()
    result = {"options": vars(args), "classes": CLASSES, "counts": {p: len(s) for p, s in subjects.items()},
              "torch": torch.__version__, "metrics": {}}
    for name in ("tune", "holdout", "holdout_stress"):
        with torch.inference_mode():
            features = (torch.from_numpy(groups[name]) - center) / scale
            predictions = model(features).argmax(1).numpy()
        actual = np.tile(np.arange(len(CLASSES)), len(features) // len(CLASSES))
        matrix = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
        np.add.at(matrix, (actual, predictions), 1)
        result["metrics"][name] = {
            **f1(actual, predictions, range(len(CLASSES))),
            "confusion_true_by_predicted": matrix.tolist(),
        }
        print(f"{name} macro F1 {result['metrics'][name]['macro']:.4f}", flush=True)
    torch.save({"model": model.state_dict(), "center": center, "scale": scale,
                "labels": CLASSES}, args.output / "model.pt")
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2, default=str) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("partitions", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--protocol", choices=("original", "wide"), default="original")
    parser.add_argument("--external-holdout", type=Path)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    run(args)


if __name__ == "__main__":
    main()
