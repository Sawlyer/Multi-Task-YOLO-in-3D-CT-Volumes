"""Paired subject bootstrap for the locked YOLO resolution comparison."""
import json
from pathlib import Path
import sys

import numpy as np

from prjiav.train import average_precision


run = Path(sys.argv[1])
rng = np.random.default_rng(2027)


def load(name, subjects=None):
    rows = json.loads((run / f"{name}-tuned.json").read_text())["by_subject"]
    if subjects is None:
        subjects = sorted(rows)
    if set(rows) != set(subjects):
        raise ValueError("Inconsistent evaluation cohorts")
    present, iou, scores, detected = (np.array([rows[s][key] for s in subjects])
                                      for key in ("present", "iou", "scores", "detected"))
    return subjects, (present, iou, np.where(detected, scores, np.nan))


def score(arrays, indices, threshold):
    present, iou, scores = (a[indices] for a in arrays)
    values = [average_precision(p, s, q, threshold) for p, s, q in zip(present.T, scores.T, iou.T)]
    return float(np.mean([v for v in values if v is not None]))


report = {}
for suffix in ("", "-12ep"):
    subjects, low = load(f"n-96{suffix}")
    _, high = load(f"n-320{suffix}", subjects)
    np.testing.assert_array_equal(low[0], high[0])
    n = len(subjects)
    draws = rng.integers(n, size=(500, n))
    for iou in (.5, .75):
        delta = score(high, np.arange(n), iou) - score(low, np.arange(n), iou)
        pairs = [score(high, idx, iou) - score(low, idx, iou) for idx in draws]
        report[f"{12 if suffix else 3}ep IoU {iou}"] = {"delta": delta,
            "ci95": np.percentile(pairs, [2.5, 97.5]).tolist()}
(run / "yolo-paired.json").write_text(json.dumps(report, indent=2))
