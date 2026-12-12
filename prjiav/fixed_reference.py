"""Re-fit the original 3D fixed-box detector on the dense model's cohort."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from prjiav.dense_train import load_partition, report
from prjiav.model import PilotModel, loss


@torch.inference_mode()
def evaluate_fixed(model, image, batch_size, target, present):
    model.eval()
    outputs = [model(batch)[:2] for batch in image.split(batch_size)]
    boxes, scores = (torch.cat(tensors).cpu().numpy() for tensors in zip(*outputs))
    metrics, overlaps = report(present, target, boxes, scores, np.ones_like(present, dtype=bool))
    return metrics, {"boxes": boxes, "scores": scores, "iou": overlaps}


def partition(data, name, device):
    subjects, ct, masks, boxes, present = load_partition(data, name, device)
    del masks
    image = ct[:, None].float().div_(2000)
    return subjects, image, boxes, present


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1:
        parser.error("epochs and batch size must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    _, image, target, present = partition(args.data, "train", device)
    _, tune, tune_target, tune_present = partition(args.data, "tune", device)
    target_tensor = torch.from_numpy(target).to(device)
    present_tensor = torch.from_numpy(present).to(device)
    model = PilotModel("3d").to(device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    history = []
    best = (-1., -1.)
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = torch.zeros((), device=device)
        for ids in torch.randperm(len(image), device=device).split(args.batch_size):
            batch = {"present": present_tensor[ids], "boxes": target_tensor[ids]}
            optimizer.zero_grad(set_to_none=True)
            objective = loss(model(image[ids]), batch, multitask=False)
            objective.backward()
            optimizer.step()
            total += objective.detach() * len(ids)
        value = total.item() / len(image)
        if not math.isfinite(value):
            raise FloatingPointError(f"Nonfinite loss at epoch {epoch}")
        record = {"epoch": epoch, "train_loss": value}
        if epoch % 5 == 0 or epoch == args.epochs:
            metrics, _ = evaluate_fixed(model, tune, args.batch_size, tune_target, tune_present)
            rank = metrics["ap3d"]["0.5"]["mean"], metrics["mean_iou"]
            if rank > best:
                best = rank
                torch.save({"mode": "3d", "multitask": False, "model": model.state_dict(), "epoch": epoch},
                           args.output / "model.pt")
            record["tune"] = metrics
            print(f"epoch {epoch} loss {value:.4f}, best tuning mAP50 {best[0]:.4f}", flush=True)
        history.append(record)
    del image, tune, optimizer, target_tensor, present_tensor
    checkpoint = torch.load(args.output / "model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    subjects, holdout, target, present = partition(args.data, "holdout", device)
    metrics, arrays = evaluate_fixed(model, holdout, args.batch_size, target, present)
    result = {"options": vars(args), "torch": torch.__version__, "history": history,
              "selected_epoch": checkpoint["epoch"], "held_out_subjects": len(subjects), "model": metrics}
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
    np.savez_compressed(args.output / "predictions.npz", subject=subjects, target=target,
                        present=present, **arrays)
    print(f"holdout mAP50 {metrics['ap3d']['0.5']['mean']:.4f}", flush=True)


if __name__ == "__main__":
    main()
