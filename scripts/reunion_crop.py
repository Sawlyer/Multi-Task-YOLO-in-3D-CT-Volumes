"""Probe native-space axial crops with the frozen dense checkpoint."""
import json
from pathlib import Path
import sys

import nibabel as nib
import numpy as np
import torch

from prjiav.cohort import ORGANS
from prjiav.dense_model import DenseModel, component_boxes, windows
from prjiav.resampling import resample_hu
from prjiav.train import iou3d


@torch.inference_mode()
def main(root):
    p = root / "prjiav-local"
    cohort = p / "dense-cohort"
    run = p / "reunion"
    d = p / "external"
    ckpt = torch.load(d / "dense-matched-run/model.pt", map_location="cpu", weights_only=True)
    subjects = json.loads((d / "datasets/dense-matched/partitions.json").read_text())["subjects"]["holdout"]
    model = DenseModel().cuda().to(memory_format=torch.channels_last_3d).eval()
    model.load_state_dict(ckpt["model"])
    rows = []
    for subject in subjects:
        folder = cohort / subject
        volume = nib.as_closest_canonical(nib.load(folder / "ct.nii.gz")).get_fdata(dtype=np.float32)
        masks = [np.asarray(nib.as_closest_canonical(nib.load(folder / "segmentations" / f"{organ}.nii.gz")).dataobj)
                 for organ in ORGANS]
        depth = volume.shape[2]
        cuts = {"entier": (0, depth), "retrait inférieur": (depth // 4, depth),
                "retrait supérieur": (0, depth - depth // 4)}
        baseline = {}
        for scenario, (start, stop) in cuts.items():
            scan = volume[:, :, start:stop]
            array = np.rint(resample_hu(scan, ckpt["shape_xyz"])).astype(np.int16).transpose(2, 1, 0).copy()
            image = windows(torch.from_numpy(array)[None].cuda()).contiguous(memory_format=torch.channels_last_3d)
            with torch.autocast("cuda"):
                logits = model(image)
            boxes, scores, detected = component_boxes(logits.float().sigmoid()[0].cpu().numpy(), ckpt["threshold"])
            for organ, mask, box, score, found in zip(ORGANS, masks, boxes, scores, detected):
                initial = np.count_nonzero(mask)
                if not initial:
                    continue
                retained = mask[:, :, start:stop]
                count = np.count_nonzero(retained)
                visibility = "entier" if count == initial else ("partiel" if count else "hors champ")
                if count:
                    ranges = [np.flatnonzero(retained.any(axis=tuple(j for j in range(3) if j != i))) for i in range(3)]
                    target = np.array([[a[0] for a in ranges], [a[-1] + 1 for a in ranges]])
                    overlap = float(iou3d(box, (target / np.asarray(scan.shape)).ravel())) if found else 0.
                else:
                    overlap = None
                if scenario == "entier":
                    baseline[organ] = overlap
                rows.append({"subject": subject, "organ": organ, "scenario": scenario, "visibility": visibility,
                             "fraction": count / initial, "iou": overlap, "baseline_iou": baseline[organ],
                             "detected": bool(found), "score": float(score)})
        print(subject, flush=True)
    summary = {}
    for scenario in cuts:
        for visibility in ("entier", "partiel", "hors champ"):
            subset = [r for r in rows if r["scenario"] == scenario and r["visibility"] == visibility]
            if not subset:
                continue
            summary[f"{scenario} / {visibility}"] = {"organs": len(subset),
                "detected_rate": float(np.mean([r["detected"] for r in subset])),
                "mean_iou_visible": float(np.mean([r["iou"] for r in subset])) if visibility != "hors champ" else None,
                "mean_iou_full_same_organs": float(np.mean([r["baseline_iou"] for r in subset]))}
    (run / "native-crop.json").write_text(json.dumps({"subjects": len(subjects), "summary": summary, "rows": rows}, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
