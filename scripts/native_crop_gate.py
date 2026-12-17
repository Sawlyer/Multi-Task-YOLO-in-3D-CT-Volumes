"""Fit simple abstention rules on native-space simulated crops."""
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from prjiav.cohort import ORGANS
from prjiav.dense_model import DenseModel, component_boxes, windows
from prjiav.resampling import resample_hu


@torch.inference_mode()
def collect(source, subjects, checkpoint, model, fractions, device):
    rows = []
    for subject in subjects:
        folder = source / subject
        image = nib.as_closest_canonical(nib.load(folder / "ct.nii.gz"))
        ct = image.get_fdata(dtype=np.float32)
        depth = ct.shape[2]
        counts = []
        for organ in ORGANS:
            mask = nib.as_closest_canonical(nib.load(folder / "segmentations" / f"{organ}.nii.gz"))
            if mask.shape != ct.shape or not np.allclose(mask.affine, image.affine):
                raise ValueError(f"{subject}: CT / mask grid mismatch")
            counts.append(np.count_nonzero(np.asarray(mask.dataobj), axis=(0, 1)))
        cuts = [(0., "source", 0, depth)]
        for fraction in fractions:
            removed = int(depth * fraction)
            cuts.extend([(fraction, "bas", removed, depth), (fraction, "haut", 0, depth - removed)])
        for fraction, side, start, stop in cuts:
            values = np.rint(resample_hu(ct[:, :, start:stop], checkpoint["shape_xyz"],
                                         checkpoint.get("resampling", "linear"))).astype(np.int16)
            image = windows(torch.from_numpy(values.transpose(2, 1, 0).copy())[None].to(device))
            if device.type == "cuda":
                image = image.contiguous(memory_format=torch.channels_last_3d)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                logits = model(image)
            prob = logits.float().sigmoid()[0].cpu().numpy()
            boxes, scores, detected = component_boxes(prob, checkpoint["threshold"])
            for idx, (mass, box, score, found) in enumerate(zip(counts, boxes, scores, detected)):
                total = int(mass.sum())
                if total == 0:
                    continue
                retained = int(mass[start:stop].sum())
                size = np.maximum(0, box[3:] - box[:3])
                margin = min(box[2], 1 - box[5]) if found else 0
                features = [float(score), float(np.prod(size)), float(margin), float(prob[idx].max()),
                            float(prob[idx].mean()), *np.eye(len(ORGANS))[idx].tolist()]
                rows.append(dict(subject=subject, organ=ORGANS[idx], fraction=fraction, side=side,
                                 retained=retained / total, found=bool(found), features=features))
        print(subject, flush=True)
    return rows


def fit(rows):
    x = torch.tensor([r["features"] for r in rows], dtype=torch.float64)
    y = torch.tensor([r["retained"] > 0 for r in rows], dtype=torch.float64)
    center, scale = x.mean(0), x.std(0).clamp_min(1e-5)
    x = (x - center) / scale
    classifier = torch.nn.Linear(x.shape[1], 1, dtype=torch.float64)
    with torch.no_grad():
        classifier.weight.zero_()
        classifier.bias.zero_()
    opt = torch.optim.LBFGS(classifier.parameters(), max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(classifier(x).squeeze(1), y)
        loss += .02 * classifier.weight.square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    return {key: value.detach().tolist() for key, value in
            dict(center=center, scale=scale, weight=classifier.weight[0], bias=classifier.bias[0]).items()}


def scores(rows, params):
    values = np.array([r["features"] for r in rows])
    logit = ((values - params["center"]) / params["scale"]) @ params["weight"] + params["bias"]
    return values[:, 0], logit


def threshold(rows, values, min_recall=.95):
    positive = np.array([r["retained"] > 0 for r in rows])
    found = np.array([r["found"] for r in rows])
    candidates = [t for t in sorted(set(values)) if np.mean((found & (values >= t))[positive]) >= min_recall]
    return float(max(candidates)) if candidates else None


def measure(rows, values, cutoff):
    found = np.array([r["found"] for r in rows])
    keep = found & (values >= cutoff) if cutoff is not None else found
    categories = [("hors champ", lambda r: r["retained"] == 0),
                  ("partiel", lambda r: 0 < r["retained"] < 1),
                  ("entier", lambda r: r["retained"] == 1)]
    return {name: {"n": int(sum(selection)), "kept": int(sum(keep & selection))}
            for name, check in categories for selection in [np.array([check(r) for r in rows])]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "partitions", "checkpoint", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    model = DenseModel().to(device).eval()
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last_3d)
    model.load_state_dict(checkpoint["model"])
    split = json.loads(args.partitions.read_text())["subjects"]
    if set(split["holdout"]) & (set(split["tune"]) | set(split["train"])):
        raise ValueError("Overlapping cohorts")
    tune = collect(args.source, split["tune"], checkpoint, model, (.25, .40), device)
    params = fit(tune)
    thresholds = [threshold(tune, s) for s in scores(tune, params)]
    held = collect(args.source, split["holdout"], checkpoint, model, (.25, .40, .55), device)
    groups = {"tune": tune, "holdout_25": [r for r in held if r["fraction"] in (0, .25)],
              "holdout_40": [r for r in held if r["fraction"] == .40],
              "holdout_55": [r for r in held if r["fraction"] == .55]}
    results = {}
    for name, rows in groups.items():
        score, logit = scores(rows, params)
        results[name] = {method: measure(rows, values, cutoff) for method, values, cutoff in
                         [("raw", score, None), ("score_080", score, .8),
                          ("score_tuned", score, thresholds[0]), ("logistic_tuned", logit, thresholds[1])]}
    args.output.write_text(json.dumps({"thresholds": thresholds, "params": params, "results": results,
        "subjects": {k: len(v) for k, v in split.items()}, "options": vars(args), "torch": torch.__version__,
        "tune_records": tune, "held_records": held}, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
