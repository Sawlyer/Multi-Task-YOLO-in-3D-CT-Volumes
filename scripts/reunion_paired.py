"""Estimate paired subject bootstrap intervals for dense ablations."""
import json
from pathlib import Path
import sys

import numpy as np

from prjiav.train import average_precision


root = Path(sys.argv[1])
run = root / "prjiav-local/reunion"
external = root / "prjiav-local/external"
paths = {"linear96": external / "dense-matched-held", "lanczos96": run / "lanczos-holdout",
         "linear128": run / "linear-128-holdout", "lanczos128": run / "lanczos-128-holdout"}
contrasts = [("lanczos96", "linear96"), ("linear128", "linear96"),
             ("lanczos128", "lanczos96"), ("lanczos128", "linear128")]

cohorts = {}
for name, path in paths.items():
    with np.load(path / "predictions.npz") as data:
        cohorts[name] = {key: data[key] for key in ("subject", "present", "scores", "detected", "iou")}
first = cohorts["linear96"]
for cohort in cohorts.values():
    np.testing.assert_array_equal(cohort["subject"], first["subject"])
    np.testing.assert_array_equal(cohort["present"], first["present"])


def ap(cohort, indices, threshold):
    p, score, iou = (cohort[key][indices] for key in ("present", "scores", "iou"))
    score = np.where(cohort["detected"][indices], score, np.nan)
    return np.mean([average_precision(a, b, c, threshold) for a, b, c in zip(p.T, score.T, iou.T)])


size = len(first["subject"])
draws = np.random.default_rng(2027).integers(size, size=(1000, size))
report = {}
for threshold in (.5, .75):
    samples = {name: np.array([ap(cohort, draw, threshold) for draw in draws])
               for name, cohort in cohorts.items()}
    point = {name: ap(cohort, np.arange(size), threshold) for name, cohort in cohorts.items()}
    report[str(threshold)] = {f"{a} vs {b}": {"delta": point[a] - point[b],
                                              "bootstrap_ci95": np.percentile(samples[a] - samples[b], [2.5, 97.5]).tolist()}
                              for a, b in contrasts}
(run / "dense-paired.json").write_text(json.dumps(report, indent=2))
