"""Fit compact coverage-only geometry corrections on frozen development predictions."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from prjiav.coverage_geometry import apply_geometry, centered_logits, matrix, predict_proba
from prjiav.research_policy import proposals, softmax
from prjiav.train import f1
from scripts.research_policy import metrics


CONFIG = {"size": 320, "count": 40, "threshold": .1, "gap": 0, "mode": "baseline"}


def load_rows(path):
    with gzip.open(path, "rt", encoding="utf-8-sig") as file:
        return [json.loads(line) for line in file]


def feature_set(rows, mode):
    clean = [row for row in rows if row["quality"] == 0]
    features = np.concatenate([matrix(row, CONFIG, mode) for row in clean])
    base = np.concatenate([centered_logits(row) for row in clean])
    labels = np.asarray([row["cover"] for row in clean]).ravel()
    known = labels >= 0
    return features[known], base[known], labels[known]


def classification(target, pred):
    report = f1(target, pred, range(3))
    confusion = np.zeros((3, 3), dtype=int)
    np.add.at(confusion, (target, pred), 1)
    report["confusion"] = confusion.tolist()
    return report


def uncertainty(rows):
    clean = [row for row in rows if row["quality"] == 0]
    target = np.asarray([row["cover"] for row in clean]).ravel()
    known = target >= 0
    target = target[known]
    probability = softmax(np.concatenate([row["coverage_logits"] for row in clean]))[known]
    one_hot = np.eye(3)[target]
    confidence = probability.max(axis=1)
    correct = probability.argmax(axis=1) == target
    ece = 0.
    bins = []
    for low, high in zip(np.linspace(0, 1, 6)[:-1], np.linspace(0, 1, 6)[1:]):
        mask = (confidence >= low) & (confidence < high if high < 1 else confidence <= high)
        n = int(mask.sum())
        accuracy = float(correct[mask].mean()) if n else None
        average = float(confidence[mask].mean()) if n else None
        if n:
            ece += n / len(target) * abs(accuracy - average)
        bins.append(dict(low=float(low), high=float(high), count=n, accuracy=accuracy, confidence=average))
    return {"nll": float(-np.log(np.maximum(probability[np.arange(len(target)), target], 1e-12)).mean()),
            "brier": float(np.square(probability - one_hot).sum(axis=1).mean()), "ece_5_bins": ece, "bins": bins}


def evaluated(row_set, bundle, all_boxes):
    timings, changes = [], []
    for row, boxes in zip(row_set, all_boxes):
        start = perf_counter()
        corrected = apply_geometry(row, bundle, boxes)
        timings.append((perf_counter() - start) * 1000.)
        changes.append(corrected)
    return metrics(changes, all_boxes), uncertainty(changes), {"median_ms": float(np.median(timings)),
                                        "p95_ms": float(np.percentile(timings, 95))}


def serialize(model, mean, scale, mode, residual):
    layers = [{"weight": layer.weight.detach().tolist(), "bias": layer.bias.detach().tolist()}
              for layer in model if isinstance(layer, nn.Linear)]
    return {"config": CONFIG, "mode": mode, "residual": residual, "mean": mean.tolist(),
            "scale": scale.tolist(), "layers": layers, "parameters": sum(p.numel() for p in model.parameters())}


def fit(train, tune, mode, hidden, residual, balance, seed):
    x, old, target = train
    vx, vold, vtarget = tune
    mean = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), .02)
    x = torch.from_numpy(np.clip((x-mean)/scale, -8, 8))
    vx = torch.from_numpy(np.clip((vx-mean)/scale, -8, 8))
    old, vold = torch.from_numpy(old), torch.from_numpy(vold)
    target = torch.tensor(target, dtype=torch.long)
    torch.manual_seed(seed)
    if hidden:
        model = nn.Sequential(nn.Linear(x.shape[1], hidden), nn.ReLU(), nn.Linear(hidden, 3))
    else:
        model = nn.Sequential(nn.Linear(x.shape[1], 3))
    if residual:
        nn.init.zeros_(model[-1].weight)
        nn.init.zeros_(model[-1].bias)
    counts = torch.bincount(target, minlength=3).float()
    if (counts == 0).any():
        raise ValueError("Training data missing coverage class")
    weights = (counts.mean()/counts) ** balance
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.015, weight_decay=.02)
    chosen = None
    trajectory = []
    for epoch in range(1, 151):
        model.train()
        for idx in torch.randperm(len(x)).split(128):
            y = model(x[idx])
            if residual:
                y = y + old[idx]
            loss = criterion(y, target[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if epoch not in (15, 50, 100, 150):
            continue
        model.eval()
        with torch.no_grad():
            output = model(vx) + (vold if residual else 0.)
            report = classification(vtarget, output.argmax(-1).numpy())
        trajectory.append({"epoch": epoch, "coverage": report})
        key = (report["macro"], report["by_class"]["1"], -epoch)
        if chosen is None or key > chosen[0]:
            chosen = (key, epoch, report, serialize(model, mean, scale, mode, residual))
    return chosen, trajectory


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("train", "tune", "partitions", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--seed", type=int, default=2032)
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    train, tune = load_rows(args.train), load_rows(args.tune)
    partitions = json.loads(args.partitions.read_text())["subjects"]
    train_subjects = {row["subject"] for row in train}
    tune_subjects = {row["subject"] for row in tune}
    if train_subjects - set(partitions["train"]) or tune_subjects != set(partitions["tune"]) or train_subjects & tune_subjects:
        raise ValueError("Unexpected split; geometry fit requires training and all frozen tuning subjects")
    boxes = [proposals(row, CONFIG) for row in tune]
    base = metrics(tune, boxes)
    arrays = {mode: (feature_set(train, mode), feature_set(tune, mode)) for mode in ("logits", "geometry")}
    report = {"train_subjects": len(train_subjects), "tune_subjects": len(tune_subjects), "seed": args.seed,
              "train_sha256": sha(args.train), "tune_sha256": sha(args.tune), "partitions_sha256": sha(args.partitions),
              "config": CONFIG, "baseline": base, "baseline_uncertainty": uncertainty(tune), "candidates": {},
              "known_train": len(arrays["geometry"][0][2]), "known_tune": len(arrays["geometry"][1][2])}
    variants = [("calibration", "logits", 0, True, 0.),
                ("calibration_balanced", "logits", 0, True, .5),
                ("geometry_linear", "geometry", 0, False, 0.),
                ("geometry_residual", "geometry", 0, True, .5),
                ("geometry_mlp8", "geometry", 8, True, .5),
                ("geometry_mlp16", "geometry", 16, True, .5),
                ("geometry_direct8", "geometry", 8, False, .5)]
    for name, mode, hidden, residual, balance in variants:
        chosen, trajectory = fit(*arrays[mode], mode, hidden, residual, balance, args.seed)
        _, epoch, score, bundle = chosen
        result, calibration, latency = evaluated(tune, bundle, boxes)
        if result["ap3d"] != base["ap3d"] or result["hu"] != base["hu"]:
            raise AssertionError("Coverage-only correction must preserve localization and HU")
        if abs(result["coverage"]["macro"] - score["macro"]) > 1e-7:
            raise AssertionError("Exported NumPy correction differs from trained model")
        path = args.output / f"{name}.json"
        path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
        report["candidates"][name] = {"epoch": epoch, "metrics": result, "trajectory": trajectory,
                                     "confusion": score["confusion"], "uncertainty": calibration, "latency": latency, "parameters": bundle["parameters"],
                                     "checkpoint_sha256": sha(path), "hidden": hidden, "residual": residual, "balance": balance}
        print(name, epoch, f"F1={score['macro']:.4f}", score["by_class"], "params", bundle["parameters"], flush=True)
        (args.output / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    ranked = sorted(report["candidates"], key=lambda name: (report["candidates"][name]["metrics"]["coverage"]["macro"],
                                                            -report["candidates"][name]["parameters"]), reverse=True)
    report["selection"] = {"best": ranked[0], "ranking": ranked,
                           "criterion": "highest tuning macro F1, fewer parameters on tie; report F1 per class as well"}
    (args.output / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    bundle = json.loads((args.output / f"{ranked[0]}.json").read_text(encoding="utf-8"))
    with gzip.open(args.output / "tune_probabilities.jsonl.gz", "wt", encoding="utf-8") as file:
        for index, (row, proposed) in enumerate(zip(tune, boxes)):
            record = {"index": index, "subject": row["subject"], "original": row["original"],
                      "quality": row["quality"], "cover": row["cover"],
                      "coverage_probability": predict_proba(row, bundle, proposed).tolist()}
            file.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
