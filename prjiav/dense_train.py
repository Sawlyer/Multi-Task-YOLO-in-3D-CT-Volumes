"""Fit the dense organ model and select a checkpoint on the tuning partition."""
import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from prjiav.cohort import ORGANS
from prjiav.dense_model import DenseModel, component_boxes, dense_loss, windows
from prjiav.train import detection_metrics, iou3d


THRESHOLDS = (0.50, 0.35, 0.65)


def load_partition(data, partition, device):
    subjects = json.loads((data / "partitions.json").read_text())["subjects"][partition]
    samples = []
    for subject in subjects:
        with np.load(data / partition / f"{subject}.npz") as item:
            samples.append(tuple(item[key] for key in ("ct", "masks", "boxes", "present")))
    ct, masks, boxes, present = (np.stack(items) for items in zip(*samples))
    return subjects, torch.from_numpy(ct).to(device), torch.from_numpy(masks).to(device), boxes, present


def transform(ct, packed):
    moves = torch.rand((len(ct), 3, 2), device=ct.device)
    matrix = torch.cat((torch.diag_embed(0.85 + moves[:, :, 0] * 0.3),
                        (moves[:, :, 1:] - 0.5) * 0.24), dim=2)
    grid = F.affine_grid(matrix, (len(ct), 1, *ct.shape[1:]), align_corners=False)
    image = F.grid_sample(ct[:, None].float() + 1000, grid, align_corners=False)[:, 0] - 1000
    labels = F.grid_sample(packed[:, None].float(), grid, mode="nearest",
                           align_corners=False)[:, 0].to(torch.uint8)
    return image, labels


def mask_targets(packed, shifts):
    masks = ((packed[:, None] >> shifts) & 1).float()
    return F.avg_pool3d(masks, 2, ceil_mode=True)


@torch.inference_mode()
def predict(model, ct, batch_size, memory_format, amp):
    model.eval()
    predictions = []
    for batch in ct.split(batch_size):
        image = windows(batch).contiguous(memory_format=memory_format)
        with torch.autocast(ct.device.type, enabled=amp):
            prediction = model(image)
        predictions.append(prediction.float().sigmoid().cpu().numpy())
    return np.concatenate(predictions)


def report(present, target, boxes, scores, detected):
    overlaps = iou3d(boxes, target)
    known = present == 1
    mean_iou = [float(overlaps[known[:, i], i].mean()) if known[:, i].any() else None
                for i in range(len(ORGANS))]
    recall = {}
    for threshold in (0.25, 0.5, 0.75):
        hits = ((overlaps >= threshold) & known & detected).sum(0)
        recall[str(threshold)] = dict(zip(ORGANS, [float(hit / n) if n else None
                                                   for hit, n in zip(hits, known.sum(0))]))
    return {
        "ap3d": detection_metrics(present, scores, overlaps, detected),
        "mean_iou_by_organ": dict(zip(ORGANS, mean_iou)),
        "mean_iou": float(np.mean([item for item in mean_iou if item is not None])),
        "recall_by_organ": recall, "positive_organs": dict(zip(ORGANS, known.sum(0).tolist())),
    }, overlaps


def evaluate(predictions, target, present, threshold):
    boxes, scores, detected = (np.stack(items) for items in zip(*(
        component_boxes(volume, threshold) for volume in predictions
    )))
    metrics, overlaps = report(present, target, boxes, scores, detected)
    return metrics, {"boxes": boxes, "scores": scores, "detected": detected, "iou": overlaps}


def prior_boxes(target, present):
    return np.stack([np.median(target[present[:, i] == 1, i], axis=0)
                     for i in range(len(ORGANS))])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--evaluate-every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--init", type=Path)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.evaluate_every, args.lr) <= 0:
        parser.error("epochs, batch size, learning rate and evaluation interval must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    partition_file = args.data / "partitions.json"
    resampling = json.loads(partition_file.read_text()).get("resampling", "linear") if partition_file.exists() else "linear"
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    cuda = device.type == "cuda"
    memory_format = torch.channels_last_3d if cuda else torch.contiguous_format
    model = DenseModel().to(device=device, memory_format=memory_format)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location="cpu", weights_only=True)["model"])
    _, ct, packed, target, present = load_partition(args.data, "train", device)
    tune, tune_ct, tune_packed, tune_target, tune_present = load_partition(args.data, "tune", device)
    del tune_packed
    if not (present == 1).any(axis=0).all() or not (tune_present == 1).any(axis=0).all():
        raise ValueError("Each organ needs positive training and tuning support")
    prior = prior_boxes(target, present)
    known = torch.from_numpy(present == 1).to(device)
    shifts = torch.arange(len(ORGANS), device=device, dtype=torch.uint8).view(1, -1, 1, 1, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=args.lr / 10)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    best = (-1.0, -1.0)
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        start = perf_counter()
        total = torch.zeros((), device=device)
        for indices in torch.randperm(len(ct), device=device).split(args.batch_size):
            scans, labels = transform(ct[indices], packed[indices])
            image = windows(scans).contiguous(memory_format=memory_format)
            targets = mask_targets(labels, shifts)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=cuda):
                logits = model(image)
            objective = dense_loss(logits, targets, known[indices])
            scaler.scale(objective).backward()
            scaler.step(optimizer)
            scaler.update()
            total += objective.detach() * len(indices)
        scheduler.step()
        loss = total.item() / len(ct)
        if not math.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at epoch {epoch}")
        record = {"epoch": epoch, "train_loss": loss, "train_seconds": perf_counter() - start}
        print(f"epoch {epoch} loss {loss:.4f} seconds {record['train_seconds']:.1f}", flush=True)
        if epoch % args.evaluate_every == 0 or epoch == args.epochs:
            predictions = predict(model, tune_ct, args.batch_size, memory_format, cuda)
            record["tune"] = {}
            for threshold in THRESHOLDS:
                metrics, _ = evaluate(predictions, tune_target, tune_present, threshold)
                record["tune"][str(threshold)] = metrics
                ap = metrics["ap3d"]["0.5"]["mean"]
                rank = (ap, metrics["mean_iou"])
                if rank > best:
                    best = rank
                    torch.save({"model": model.state_dict(), "threshold": threshold, "epoch": epoch,
                                "shape_xyz": list(reversed(ct.shape[-3:])),
                                "resampling": resampling,
                                "median_boxes": torch.from_numpy(prior)}, args.output / "model.pt")
            print(f"tune best AP50 {best[0]:.4f}, mIoU {best[1]:.4f}", flush=True)
        history.append(record)
        (args.output / "history.json").write_text(json.dumps({
            "options": vars(args), "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(device) if cuda else None,
            "counts": {"train": len(ct), "tune": len(tune)}, "history": history,
        }, default=str, indent=2) + "\n")


if __name__ == "__main__":
    main()
