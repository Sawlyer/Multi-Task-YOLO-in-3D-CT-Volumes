"""Export per-case volume proposals from saved slice detections, without GPU."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from prjiav.fast_filter import assemble
from prjiav.train import iou3d


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    summary = json.loads((args.results / "summary.json").read_text(encoding="utf-8"))
    output = args.results / "proposals"
    output.mkdir(exist_ok=True)
    for count, result in summary["results"].items():
        config = result["selected_config"]
        with gzip.open(args.results / f"cases-{count}.jsonl.gz", "rt", encoding="utf-8") as source, \
             gzip.open(output / f"proposals-{count}.jsonl.gz", "wt", encoding="utf-8") as destination:
            for line in source:
                case = json.loads(line)
                proposals = [assemble(records, int(count), config["threshold"], config["gap"])
                             for records in case.pop("detections")]
                boxes = np.array([proposal["box"] if proposal else [0.] * 6 for proposal in proposals])
                overlaps = iou3d(boxes, np.asarray(case["boxes"]))
                for proposal, overlap in zip(proposals, overlaps):
                    if proposal is not None:
                        proposal["iou3d"] = float(overlap)
                case.update(proposals=proposals, config=config)
                destination.write(json.dumps(case) + "\n")


if __name__ == "__main__":
    main()
