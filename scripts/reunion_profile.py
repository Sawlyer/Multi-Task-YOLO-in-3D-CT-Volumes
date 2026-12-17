"""Time a single GPU forward with each trained checkpoint."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    family = args.family
    shape = (1, 1, 96, 96, 96)
    if family == "dense":
        from prjiav.dense_model import DenseModel
        model = DenseModel()
        checkpoint = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
        model.load_state_dict(checkpoint["model"])
        shape = (1, 2, *reversed(checkpoint["shape_xyz"]))
    elif family == "rad":
        from radyolo.models.model import load_checkpoint_model
        model = load_checkpoint_model(args.checkpoint, device_override="0").model
    elif family == "med":
        from models3D.model import attempt_load
        model = attempt_load(str(args.checkpoint), map_location="cuda")
    elif family == "nn":
        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
        predictor = nnUNetPredictor(device=torch.device("cuda"), use_mirroring=False)
        predictor.initialize_from_trained_model_folder(str(args.checkpoint), (0,), "checkpoint_best.safetensors")
        model = predictor.network
        shape = (1, 1, *predictor.configuration_manager.patch_size)
    elif family.startswith("slice"):
        from ultralytics import YOLO
        model = YOLO(str(args.checkpoint)).model
        shape = (24, 3, 96, 96)
    else:
        from prjiav.model import PilotModel
        ckpt = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
        model = PilotModel(ckpt["mode"])
        model.load_state_dict(ckpt["model"])
    model = model.float().cuda().eval()
    sample = torch.zeros(shape, device="cuda")
    batches = sample.split(16) if family.startswith("slice") else (sample,)
    with torch.inference_mode():
        for _ in range(10):
            for batch in batches:
                model(batch)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        timings = []
        for _ in range(50):
            start = perf_counter()
            for batch in batches:
                model(batch)
            torch.cuda.synchronize()
            timings.append((perf_counter() - start) * 1000)
    args.output.write_text(json.dumps({"model": family, "shape": list(shape), "precision": "float32",
        "parameters": sum(p.numel() for p in model.parameters()), "p50_ms": float(np.median(timings)),
        "p95_ms": float(np.percentile(timings, 95)), "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(), "checkpoint": str(args.checkpoint)},
        indent=2))


if __name__ == "__main__":
    main()
