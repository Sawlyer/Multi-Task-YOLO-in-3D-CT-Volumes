"""Re-evaluate a volumetric checkpoint and time repeated batch-1 forwards."""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from prjiav.model import PilotModel
from prjiav.train import Cases, evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("prepared_partition", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repetitions", type=int, default=30)
    args = parser.parse_args()
    if args.warmup < 0 or args.repetitions < 1:
        parser.error("warmup must be nonnegative and repetitions positive")
    if args.output.exists():
        raise FileExistsError(args.output)
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = PilotModel(checkpoint["mode"]).to(device)
    model.load_state_dict(checkpoint["model"])
    loader = DataLoader(Cases(args.prepared_partition, "*_source.npz"), batch_size=1)
    metrics = evaluate(model, loader, device, checkpoint.get("multitask", True),
                       warmup=args.warmup, repetitions=args.repetitions)
    result = {
        "options": vars(args), "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "variants": [path.name for path in loader.dataset.files], "metrics": metrics,
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, default=str)
        file.write("\n")


if __name__ == "__main__":
    main()
