"""Show selected paired YOLO boxes in the same native coronal plane."""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import nibabel as nib
import numpy as np

from prjiav.cohort import ORGANS


root = Path(sys.argv[1]).resolve()
p = root / "prjiav-local"
run = p / "suivi"
output = root / "Rapport_PRJIAV/suivi_reunion"
models = [json.loads((run / f"n-{size}-12ep-tuned.json").read_text())["by_subject"] for size in (96, 320)]
volumes = json.loads((run / "native-triplets/volumes.json").read_text())["subjects"]
choices = []
for subject, a in models[0].items():
    b = models[1][subject]
    for organ, known in enumerate(a["present"]):
        if known == 1:
            choices.append((b["iou"][organ] - a["iou"][organ], subject, organ))
choices.sort()
chosen = []
for quantile in (.1, .5, .9):
    offset = round(quantile * (len(choices) - 1))
    chosen.append(next(item for item in choices[offset:] if item[1] not in {case[1] for case in chosen}))

fig, axes = plt.subplots(2, 3, figsize=(12, 9), layout="constrained")
for column, (delta, subject, organ) in enumerate(chosen):
    source = nib.as_closest_canonical(nib.load(p / "dense-cohort" / subject / "ct.nii.gz"))
    ct = source.get_fdata(dtype=np.float32)
    span = nib.affines.voxel_sizes(source.affine) * np.array(ct.shape)
    item = volumes[subject]
    target = np.array(item["organs"][organ]["box_voxel_half_open"]) / item["shape_xyz"]
    plane = int(target[:, 1].mean() * ct.shape[1])
    for row, (size, records) in enumerate(zip((96, 320), models)):
        values = records[subject]
        ax = axes[row, column]
        ax.imshow(ct[:, plane, :].T, origin="lower", cmap="gray", vmin=-200, vmax=300,
                  extent=(0, span[0], 0, span[2]))
        for box, color, linestyle in [(target, "#61dcf4", "-"),
                                       (np.array(values["boxes_xyz_normalized"][organ]).reshape(2, 3), "#ffba62", "--")]:
            if color == "#ffba62" and not values["detected"][organ]:
                continue
            bounds = box * span
            ax.add_patch(Rectangle((bounds[0, 0], bounds[0, 2]), bounds[1, 0] - bounds[0, 0],
                                   bounds[1, 2] - bounds[0, 2], fill=False, linewidth=1.6,
                                   linestyle=linestyle, edgecolor=color))
        ax.set_title(f"{ORGANS[organ].replace('_', ' ')} · {size} px · IoU {values['iou'][organ]:.2f}")
        ax.axis("off")
fig.suptitle("Trois écarts d’IoU sélectionnés (10e, 50e, 90e percentiles)\n"
             "Cible cyan, prédiction orange · projection des boîtes dans le plan coronal XZ")
fig.savefig(output / "yolo_exemples_resolution.png", dpi=160)
