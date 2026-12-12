"""Train and evaluate the fixed-slot 2.5D and 3D research baselines."""
import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from prjiav.cohort import ORGANS
from prjiav.model import MODES, PilotModel, loss


class Cases(Dataset):
    def __init__(self, path, pattern="*.npz"):
        self.files = sorted(path.glob(pattern))
        if not self.files:
            raise ValueError(f"No prepared cases in {path}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        with np.load(self.files[index]) as case:
            batch = {key: torch.from_numpy(case[key]) for key in case.files}
        batch["image"] = batch["image"].float().unsqueeze(0)
        return batch


def iou3d(predicted, target):
    low = np.maximum(predicted[..., :3], target[..., :3])
    high = np.minimum(predicted[..., 3:], target[..., 3:])
    intersection = np.prod(np.maximum(high - low, 0), axis=-1)
    union = (np.prod(predicted[..., 3:] - predicted[..., :3], axis=-1)
             + np.prod(target[..., 3:] - target[..., :3], axis=-1) - intersection)
    return intersection / np.maximum(union, 1e-12)


def average_precision(present, score, iou, threshold):
    positives = np.count_nonzero(present == 1)
    if not positives:
        return None
    known = np.flatnonzero((present >= 0) & np.isfinite(score))
    order = known[np.argsort(-score[known], kind="stable")]
    matches = (present[order] == 1) & (iou[order] >= threshold)
    recall = np.cumsum(matches) / positives
    precision = np.cumsum(matches) / np.arange(1, len(matches) + 1)
    return float(np.mean([max(precision[recall >= r], default=0.0)
                          for r in np.linspace(0, 1, 101)]))


def detection_metrics(present, score, overlaps, detected=None):
    if detected is not None:
        # Suppressed predictions do not enter the ranking, but their targets
        # still count toward recall. NaN scores are filtered by average_precision.
        score = np.where(detected, score, np.nan)
    metrics = {}
    for threshold in (0.25, 0.50, 0.75):
        values = [average_precision(present[:, i], score[:, i], overlaps[:, i], threshold)
                  for i in range(len(ORGANS))]
        supported = [value for value in values if value is not None]
        metrics[str(threshold)] = {"by_organ": values, "organs": dict(zip(ORGANS, values)),
                                   "mean": float(np.mean(supported)) if supported else None}
    return metrics


def f1(target, prediction, labels):
    known = target >= 0
    target, prediction = target[known], prediction[known]
    scores = {}
    support = {}
    for label in labels:
        actual, predicted = target == label, prediction == label
        denominator = actual.sum() + predicted.sum()
        support[str(label)] = int(actual.sum())
        scores[str(label)] = (float(2 * (actual & predicted).sum() / denominator)
                              if denominator else None)
    supported = [score for score in scores.values() if score is not None]
    return {"by_class": scores, "macro": float(np.mean(supported)) if supported else None,
            "support": support, "ignored": int(np.count_nonzero(~known))}


@torch.inference_mode()
def evaluate(model, loader, device, multitask, *, warmup=0, repetitions=1, predictions_path=None):
    model.eval()
    outputs, targets = [], []
    timings = []
    for batch in loader:
        image = batch["image"].to(device)
        if not timings:
            for _ in range(warmup):
                model(image)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        for _ in range(repetitions):
            start = perf_counter()
            predictions = model(image)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            timings.append((perf_counter() - start) / len(image))
        outputs.append(tuple(t.cpu().numpy() for t in predictions))
        targets.append(batch)
    box, score, complete, quality = [np.concatenate(parts) for parts in zip(*outputs)]
    box_target, present, complete_target, quality_target = [
        torch.cat([batch[key] for batch in targets]).numpy()
        for key in ("boxes", "present", "completeness", "quality")
    ]
    overlaps = iou3d(box, box_target)
    names = [path.stem for path in loader.dataset.files]
    variants = np.array([name.rsplit("_", 1)[-1] for name in names])
    groups = {"source": variants == "source", "simulated_crop": variants == "crop",
              "simulated_hu": np.isin(variants, ("offset", "gain", "clip", "quantize"))}
    elapsed = sum(time * len(batch["image"]) for batch, times in
                  zip(targets, np.reshape(timings, (-1, repetitions))) for time in times)
    result = {"ap3d": detection_metrics(present, score, overlaps), "cases": len(box),
              "seconds_per_case": elapsed / (len(box) * repetitions),
              "cases_per_second": len(box) * repetitions / elapsed,
              "batch_latency_per_case_ms_p50": float(np.median(timings) * 1000),
              "batch_latency_per_case_ms_p95": float(np.percentile(timings, 95) * 1000),
              "forward_warmup_batches": warmup, "forward_repetitions_per_batch": repetitions,
              "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device)
              if device.type == "cuda" else None}
    result["by_variant_group"] = {
        group: {"cases": int(selected.sum()),
                "ap3d": detection_metrics(present[selected], score[selected], overlaps[selected])}
        for group, selected in groups.items() if selected.any()
    }
    if multitask:
        result["completeness"] = f1(complete_target, complete.argmax(-1), range(3))
        result["quality"] = f1(quality_target, quality.argmax(-1), range(5))
    if predictions_path is not None:
        np.savez_compressed(predictions_path, case=names, box=box, target_box=box_target,
                            iou=overlaps, presence_logit=score, present=present,
                            completeness=complete.argmax(-1), target_completeness=complete_target,
                            quality=quality.argmax(-1), target_quality=quality_target)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--detection-only", action="store_true")
    parser.add_argument("--evaluate-test", action="store_true")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--timing-repetitions", type=int, default=3)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.timing_repetitions) < 1 or args.warmup < 0:
        parser.error("epochs, batch size and repetitions must be positive, warmup nonnegative")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    model = PilotModel(args.mode).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    train = DataLoader(Cases(args.data / "train"), batch_size=args.batch_size, shuffle=True)
    split = "test" if args.evaluate_test else "val"
    evaluation = DataLoader(Cases(args.data / split), batch_size=args.batch_size)
    multitask = not args.detection_only
    history = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for _ in range(args.epochs):
        model.train()
        total = 0.0
        for batch in train:
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            objective = loss(model(batch["image"]), batch, multitask)
            objective.backward()
            optimizer.step()
            total += objective.item() * len(batch["image"])
        history.append(total / len(train.dataset))
        if not math.isfinite(history[-1]):
            raise FloatingPointError(f"Nonfinite training loss in epoch {len(history)}")
        print(f"epoch {len(history)} loss {history[-1]:.5f}", flush=True)
    peak_training = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    train_cases = len(train.dataset)
    updates = len(train) * args.epochs
    del optimizer, train, batch, objective
    model.zero_grad(set_to_none=True)
    metrics = evaluate(model, evaluation, device, multitask, warmup=args.warmup,
                       repetitions=args.timing_repetitions, predictions_path=args.output / "predictions.npz")
    torch.save({"mode": args.mode, "model": model.state_dict(), "multitask": multitask}, args.output / "model.pt")
    result = {"options": vars(args), "torch": torch.__version__, "evaluation_split": split,
              "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
              "train_loss": history, "train_cases": train_cases, "optimizer_updates": updates,
              "training_cuda_peak_allocated_bytes": peak_training, "metrics": metrics}
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
