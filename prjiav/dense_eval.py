"""Evaluate one frozen dense checkpoint and a training-set median box prior."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from prjiav.dense_model import DenseModel, component_boxes, windows
from prjiav.dense_train import evaluate, load_partition, predict, report
from prjiav.train import average_precision


def intervals(present, scores, detected, overlaps, seed):
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(500):
        i = rng.integers(len(present), size=len(present))
        each = [average_precision(present[i, organ], np.where(detected[i, organ], scores[i, organ],
                                                              np.nan), overlaps[i, organ], 0.5)
                for organ in range(present.shape[1])]
        stats.append(np.mean([score for score in each if score is not None]))
    return np.percentile(stats, [2.5, 97.5]).tolist()


@torch.inference_mode()
def timing(model, ct, memory_format, amp, threshold):
    cuda = ct.device.type == "cuda"
    image = windows(ct[:1]).contiguous(memory_format=memory_format)
    with torch.autocast(ct.device.type, enabled=amp):
        for _ in range(10):
            model(image)
        if cuda:
            torch.cuda.synchronize(ct.device)
            torch.cuda.reset_peak_memory_stats(ct.device)
        times = []
        end_to_end = []
        for batch in ct.split(1):
            image = windows(batch).contiguous(memory_format=memory_format)
            if cuda:
                torch.cuda.synchronize(ct.device)
            started = perf_counter()
            logits = model(image)
            if cuda:
                torch.cuda.synchronize(ct.device)
            times.append((perf_counter() - started) * 1000)
            component_boxes(logits.float().sigmoid()[0].cpu().numpy(), threshold)
            end_to_end.append((perf_counter() - started) * 1000)
    return {
        "forward_ms_p50_p95": np.percentile(times, [50, 95]).tolist(),
        "forward_and_boxes_ms_p50_p95": np.percentile(end_to_end, [50, 95]).tolist(),
        "peak_cuda_allocated_bytes_including_cached_input": torch.cuda.max_memory_allocated(ct.device)
        if cuda else None,
        "cuda_input_cache_bytes": ct.nbytes if cuda else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--partition", choices=("tune", "holdout"), default="tune")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch size must be positive")
    evaluate_checkpoint(args)


def evaluate_checkpoint(args):
    args.output.mkdir(parents=True, exist_ok=False)
    device = torch.device(args.device)
    cuda = device.type == "cuda"
    memory_format = torch.channels_last_3d if cuda else torch.contiguous_format
    model = DenseModel().to(device=device, memory_format=memory_format)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    preparation = json.loads((args.data / "partitions.json").read_text())
    if preparation.get("resampling", "linear") != checkpoint.get("resampling", "linear"):
        raise ValueError("Prepared resampling method differs from checkpoint")
    subjects, ct, packed, target, present = load_partition(args.data, args.partition, device)
    del packed
    if list(reversed(ct.shape[-3:])) != checkpoint["shape_xyz"]:
        raise ValueError("Prepared resolution differs from checkpoint")
    predictions = predict(model, ct, args.batch_size, memory_format, cuda)
    threshold = checkpoint["threshold"]
    metrics, arrays = evaluate(predictions, target, present, threshold)
    metrics["ap50_subject_bootstrap_95ci"] = intervals(
        present, arrays["scores"], arrays["detected"], arrays["iou"], args.seed
    )
    prior = np.broadcast_to(checkpoint["median_boxes"].numpy(), target.shape)
    prior_metrics, _ = report(present, target, prior, np.ones_like(present), np.ones_like(present, dtype=bool))
    result = {"options": vars(args), "epoch": checkpoint["epoch"], "mask_threshold": threshold,
              "subjects": len(subjects), "model": metrics, "train_median": prior_metrics,
              "timing": timing(model, ct, memory_format, cuda, threshold)}
    with (args.output / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(result, file, default=str, indent=2)
    np.savez_compressed(args.output / "predictions.npz", subject=subjects, target=target,
                        present=present, **arrays)
    print(f"{args.partition} mAP50 {metrics['ap3d']['0.5']['mean']:.4f}, "
          f"median-box prior {prior_metrics['ap3d']['0.5']['mean']:.4f}", flush=True)
    return result


if __name__ == "__main__":
    main()
