"""Plot the follow-up CT coverage and YOLO pilot metrics."""
import csv
import json
from pathlib import Path
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


root = Path(sys.argv[1]).resolve()
run = root / "prjiav-local/suivi"
output = root / "Rapport_PRJIAV/suivi_reunion"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})

rows = []
for variant in ("n-96", "n-320", "m-320", "x-320", "n-96-12ep", "n-320-12ep"):
    path = run / f"{variant}-tuned.json"
    if not path.exists():
        continue
    result = json.loads(path.read_text())
    with (run / variant / "results.csv").open(newline="") as file:
        history = list(csv.DictReader(file))
    log = (run / f"{variant}.log").read_text(encoding="utf-8", errors="replace")
    mem = [float(v) for v in re.findall(r"\b\d+/\d+\s+([\d.]+)G", log)]
    baseline = run / f"{variant}.json"
    rows.append({"variant": variant, "AP50_3D": result["ap3d"]["0.5"]["mean"],
                 "AP75_3D": result["ap3d"]["0.75"]["mean"], "subjects": result["volumes"],
                 "inference_ms_volume": result["seconds_per_volume"] * 1000,
                 "eval_peak_allocated_MiB": result["cuda_peak_allocated_bytes"] / 2**20,
                 "slice_threshold": result["reconstruction_confidence"],
                 "AP50_3D_default": json.loads(baseline.read_text())["ap3d"]["0.5"]["mean"] if baseline.exists() else None,
                 "train_reported_peak_G": max(mem) if mem else None, "epochs": len(history),
                 "wall_train_s": float(history[-1]["time"]),
                 **{f"AP50_{organ}": value for organ, value in result["ap3d"]["0.5"]["organs"].items()}})
if rows:
    with (output / "yolo_resolution.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), delimiter=";")
        writer.writeheader()
        writer.writerows(rows)
    labels = [r["variant"].replace("-12ep", "\n12 ép.").replace("-", " · ") for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    x = np.arange(len(rows))
    for metric, color, pos in [("AP50_3D", "#18736d", -.16), ("AP75_3D", "#b7713c", .16)]:
        bars = axes[0].bar(x + pos, [r[metric] for r in rows], width=.30, color=color, label=metric)
        axes[0].bar_label(bars, fmt="%.3f", fontsize=8)
    axes[0].set(ylim=(0, 1), ylabel="mAP 3D")
    axes[0].legend()
    bars = axes[1].bar(x, [r["inference_ms_volume"] for r in rows], color="#41657d", width=.52)
    axes[1].bar_label(bars, fmt="%.0f", padding=3)
    axes[1].margins(y=.16)
    axes[1].set(ylabel="Temps moyen du pipeline par CT (ms)")
    for ax in axes:
        ax.set_xticks(x, labels)
    fig.suptitle("YOLO11 sur triplets natifs · seuil réglé sur 25 CT · 60 CT réservés\n3 époques sauf mention contraire")
    fig.savefig(output / "yolo_resolution.png", dpi=180)
    plt.close(fig)

gate = run / "crop-gate.json"
if gate.exists():
    result = json.loads(gate.read_text(encoding="utf-8"))
    names = {"raw": "Localisateur brut", "score_080": "Score ≥ 0,80",
             "score_tuned": "Score réglé", "logistic_tuned": "Filtre logistique"}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), layout="constrained", sharey=True)
    for ax, group in zip(axes, ("holdout_25", "holdout_40", "holdout_55")):
        data = result["results"][group]
        x = np.arange(len(names))
        for offset, state, color in [(-.23, "hors champ", "#b7713c"), (0, "partiel", "#41657d"), (.23, "entier", "#18736d")]:
            denom = data["raw"][state]["n"]
            values = [data[k][state]["kept"] / denom if denom else 0 for k in names]
            ax.bar(x + offset, values, width=.21, color=color, label=f"{state} (n={denom})")
        ax.set_xticks(x, list(names.values()), rotation=32, ha="right")
        ax.set_title(f"Retrait de {group[-2:]} %" + (" + CT sources" if group.endswith("25") else ""))
        ax.legend(fontsize=8, loc="upper right")
    axes[0].set_ylabel("Fraction de boîtes conservées")
    fig.suptitle("Troncatures axiales simulées sur CT natifs · seuils réglés sur 25 CT · 60 CT réservés")
    fig.savefig(output / "filtre_troncature.png", dpi=180)
    plt.close(fig)
    with (output / "filtre_troncature.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file, delimiter=";")
        writer.writerow(["groupe", "méthode", "masque", "cas", "boîtes conservées"])
        for group, methods in result["results"].items():
            for method, categories in methods.items():
                for category, data in categories.items():
                    writer.writerow([group, method, category, data["n"], data["kept"]])
