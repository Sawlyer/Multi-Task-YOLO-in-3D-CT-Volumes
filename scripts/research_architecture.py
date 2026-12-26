"""Ablate a small axial temporal head on the existing joint YOLO (development only)."""
import argparse
import gc
import hashlib
import json
import pickle
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from prjiav.infer import load_volume
from prjiav.research_architecture import infer_scan, load_architecture
from scripts.improve_joint_filter import choose, metrics, rank
from scripts.joint_yolo_study import batch, predict, prepare


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare_cache(args, split):
    """Keep local cached CT slices and labels outside source control."""
    rng = np.random.default_rng(args.seed)
    train_subjects = sorted(rng.choice(split["train"], args.subjects, replace=False).tolist())
    cache = args.output / "cases.pkl"
    metadata = args.output / "preparation.json"
    settings = {
        "dataset": "TotalSegmentator-v3",
        "partitions_sha256": digest(args.partitions),
        "source": str(args.source.resolve()),
        "seed": args.seed,
        "train_subjects": train_subjects,
        "tune_subjects": sorted(split["tune"]),
        "size": 320,
        "count": args.count,
    }
    if cache.exists():
        if json.loads(metadata.read_text()) != settings:
            raise ValueError("Cache does not match the requested experiment")
        # This cache is produced locally by prepare, never downloaded.
        with cache.open("rb") as f:
            return pickle.load(f)
    cases = {
        "train": prepare(args.source, train_subjects, "train", count=args.count),
        "tune": prepare(args.source, settings["tune_subjects"], "tune", count=args.count),
    }
    temp = cache.with_suffix(".tmp")
    with temp.open("wb") as f:
        pickle.dump(cases, f, protocol=pickle.HIGHEST_PROTOCOL)
    temp.replace(cache)
    metadata.write_text(json.dumps(settings, indent=2))
    return cases


def evaluate(model, tune, old, device, count):
    rows = predict(model, tune, old["hu_mean"], old["hu_scale"], device)
    config = choose(rows, count)
    result = metrics(rows, config)
    return config, result


def profile(model, state, source, tune_subjects, device):
    times, peaks = [], []
    model.eval()
    for i, subject in enumerate(tune_subjects):
        begin = perf_counter()
        volume, affine = load_volume(source / subject / "ct.nii.gz")
        loaded = perf_counter()
        torch.cuda.reset_peak_memory_stats(device)
        infer_scan(model, state, volume, affine, device)
        torch.cuda.synchronize(device)
        end = perf_counter()
        if i >= 2:
            times.append([1000 * (loaded-begin), 1000 * (end-loaded), 1000 * (end-begin)])
            peaks.append(torch.cuda.max_memory_allocated(device) / 2**20)
    return {
        "volumes": len(times),
        "warmup": 2,
        "load_processing_total_p50_ms": np.percentile(times, 50, axis=0).tolist(),
        "load_processing_total_p95_ms": np.percentile(times, 95, axis=0).tolist(),
        "peak_mib": max(peaks),
    }


def optimizer(model, architecture):
    groups = [
        {"params": [p for p in model.detector.parameters() if p.requires_grad], "lr": 3e-5},
        {"params": model.auxiliary.shared.parameters(), "lr": 8e-4},
        {"params": model.visual_norm.parameters(), "lr": 8e-4},
        {"params": model.auxiliary.coverage.parameters(), "lr": 8e-4},
        {"params": model.auxiliary.hu.parameters(), "lr": 1e-4},
    ]
    if architecture == "axial":
        groups.append({"params": model.axial.parameters(), "lr": 8e-4})
    return torch.optim.AdamW(groups)


def checkpoint(model, architecture, old, config, epoch):
    return {
        "model": model.state_dict(), "hu_mean": old["hu_mean"], "hu_scale": old["hu_scale"],
        "architecture": architecture, "variant": 2, "config": config, "epoch": epoch,
    }


def train_arm(args, architecture, cases, old, device):
    torch.manual_seed(args.seed)
    # Data order is independent of the additional head's random initialization.
    order_rng = torch.Generator().manual_seed(args.seed)
    model = load_architecture(args.base, old, architecture=architecture).to(device)
    train, tune = cases["train"], cases["tune"]
    cover = torch.tensor([c["cover"] for c in train]).flatten()
    counts = torch.bincount(cover[cover >= 0], minlength=3).float()
    cover_weight = (counts.sum() / (3 * counts.clamp_min(1))).sqrt().to(device)
    qcount = torch.bincount(torch.tensor([c["quality"] for c in train]), minlength=5).float()
    quality_weight = (qcount.sum() / (5 * qcount.clamp_min(1))).sqrt().to(device)
    opt = optimizer(model, architecture)
    scaler = torch.amp.GradScaler("cuda")
    history = []
    initial_config, initial = evaluate(model, tune, old, device, args.count)
    selected_config, selected_rank = initial_config, rank(initial)
    selected_epoch = 0
    path = args.output / f"{architecture}.pt"
    torch.save(checkpoint(model, architecture, old, initial_config, 0), path)
    print(architecture, "epoch0", selected_rank, initial_config, flush=True)
    torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(1, args.epochs+1):
        started = perf_counter()
        model.train()
        for layer in model.detector.model[:10]:
            layer.eval()
        loss_totals = []
        for i in torch.randperm(len(train), generator=order_rng):
            case = train[int(i)]
            gray, hu, target = batch(case, old["hu_mean"], old["hu_scale"], device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                p, c, q = model(gray, hu)
                det = model.detector.loss(target, p)[0].sum() / gray.shape[1]
                coverage_target = torch.tensor(case["cover"], device=device)
                if (coverage_target >= 0).any():
                    coverage = nn.functional.cross_entropy(c[0], coverage_target, weight=cover_weight, ignore_index=-1)
                else:
                    coverage = c.sum()*0
                quality = nn.functional.cross_entropy(q, torch.tensor([case["quality"]], device=device),
                                                       weight=quality_weight)
                loss = det + .8*coverage + .35*quality
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            loss_totals.append([float(det.detach()), float(coverage.detach()), float(quality.detach())])
        record = {"epoch": epoch, "train_losses_det_cov_hu": np.mean(loss_totals, axis=0).tolist(),
                  "seconds": perf_counter()-started}
        if epoch % 2 == 0 or epoch == args.epochs:
            config, result = evaluate(model, tune, old, device, args.count)
            record.update({"config": config, "tune": result, "rank": rank(result)})
            print(architecture, "epoch", epoch, "rank", record["rank"], flush=True)
            if rank(result) > selected_rank:
                selected_rank, selected_config, selected_epoch = rank(result), config, epoch
                torch.save(checkpoint(model, architecture, old, config, epoch), path)
        history.append(record)
        (args.output / f"{architecture}-history.json").write_text(json.dumps(history, indent=2))
    peak = torch.cuda.max_memory_allocated(device) / 2**20
    del opt, scaler
    model.zero_grad(set_to_none=True)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    model.eval()
    result = metrics(predict(model, tune, old["hu_mean"], old["hu_scale"], device), selected_config)
    tune_subjects = sorted({c["subject"] for c in tune})
    timing = profile(model, state, args.source, tune_subjects, device)
    report = {
        "checkpoint": str(path),
        "checkpoint_sha256": digest(path),
        "architecture": architecture,
        "config": selected_config,
        "selected_epoch": selected_epoch,
        "initial_tune": initial,
        "selected_tune": result,
        "selected_rank": rank(result),
        "training_peak_mib": peak,
        "parameters": sum(p.numel() for p in model.parameters()),
        "timing": timing,
        "history": history,
    }
    del model, state
    gc.collect()
    torch.cuda.empty_cache()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "partitions", "base", "previous", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--subjects", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2032)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    splits = json.loads(args.partitions.read_text())["subjects"]
    if set(splits["train"]) & set(splits["tune"]):
        raise ValueError("Train/tune overlap")
    cases = prepare_cache(args, splits)
    if args.prepare_only:
        print("Prepared local cache", len(cases["train"]), len(cases["tune"]), flush=True)
        return
    device = torch.device("cuda")
    old = torch.load(args.previous, map_location="cpu", weights_only=True)
    if old.get("variant") != 2 or old.get("architecture", "reference") != "reference":
        raise ValueError("Expected initial v3 reference checkpoint")
    result = {
        "design": "Matched warm-start from v3-final, no final-test data",
        "reference_source_sha256": digest(args.previous),
        "base_sha256": digest(args.base),
        "partitions_sha256": digest(args.partitions),
        "count": args.count,
        "subjects": {"train": args.subjects, "tune": len(splits["tune"])},
        "seed": args.seed,
        "epochs": args.epochs,
        "environment": {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(device)},
        "arms": {},
    }
    for architecture in ("reference", "axial"):
        result["arms"][architecture] = train_arm(args, architecture, cases, old, device)
        (args.output / "results.json").write_text(json.dumps(result, indent=2))
        print(architecture, "selected", result["arms"][architecture]["selected_rank"], flush=True)


if __name__ == "__main__":
    main()
