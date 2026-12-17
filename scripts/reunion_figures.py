"""Collect run metrics and render figures for the meeting follow-up."""
import csv
import json
from pathlib import Path
import shutil
import sys
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


root = Path(sys.argv[1]).resolve()
local = root / "prjiav-local"
run = local / "reunion"
external = local / "external"
output = root / "Rapport_PRJIAV" / "suivi_reunion"
output.mkdir(parents=True, exist_ok=True)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def model_row(label, path, location, profile=None):
    if not path.exists():
        return None
    record = read(path)
    result = record
    if location:
        result = result[location]
    ap = result["ap3d"]
    row = {"Modèle": label, **{f"mAP3D IoU {t}": ap[t]["mean"] for t in ("0.25", "0.5", "0.75")}}
    row.update({f"AP50 {name}": score for name, score in ap["0.5"]["organs"].items()})
    if "training_cuda_peak_allocated_bytes" in record:
        row["Pic entraînement PyTorch (MiB)"] = record["training_cuda_peak_allocated_bytes"] / 2**20
    if "seconds_per_volume" in record:
        row["Pipeline coupes moyen (ms/volume)"] = record["seconds_per_volume"] * 1000
    if profile and (run / f"profile-{profile}.json").exists():
        perf = read(run / f"profile-{profile}.json")
        row.update({"Paramètres": perf["parameters"], "Forward médian FP32 (ms)": perf["p50_ms"],
                    "Pic forward FP32 (MiB)": perf["peak_allocated_mib"]})
    return row


rows = [
    model_row("Dense linéaire 96³", external / "dense-matched-held/metrics.json", "model", "dense"),
    model_row("Dense Lanczos 96³", run / "lanczos-holdout/metrics.json", "model", "lanczos-dense"),
    model_row("Dense linéaire 128³", run / "linear-128-holdout/metrics.json", "model", "linear-128-dense"),
    model_row("Dense Lanczos 128³", run / "lanczos-128-holdout/metrics.json", "model", "lanczos-128-dense"),
    model_row("RadYOLO", external / "rad-held/metrics.json", "model", "rad"),
    model_row("MedYOLO", external / "med-final-held/metrics.json", "model", "med"),
    model_row("nnU-Net", external / "nn-held/metrics.json", "model", "nn"),
    model_row("YOLO11n triplets", run / "yolo-slice-volumes.json", None, "slice"),
    model_row("YOLO11n coupe seule", run / "yolo-2d-volumes.json", None, "slice-2d"),
]
for name in ("2.5d", "3d", "yolo-2.5d", "yolo-3d"):
    rows.append(model_row(name, run / name / "metrics.json", "metrics", name))
rows = sorted((row for row in rows if row), key=lambda row: row["mAP3D IoU 0.5"])
fields = list(dict.fromkeys(key for row in rows for key in row))
with (output / "benchmark.csv").open("w", newline="", encoding="utf-8-sig") as file:
    writer = csv.DictWriter(file, fieldnames=fields, delimiter=";")
    writer.writeheader()
    writer.writerows(rows)

plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.labelcolor": "#22323e", "text.color": "#22323e"})
fig, axes = plt.subplots(1, 2, figsize=(12, 6), layout="constrained", sharey=True)
y = np.arange(len(rows))
axes[0].set_yticks(y, [row["Modèle"] for row in rows])
for i, row in enumerate(rows):
    for ax, key, color in zip(axes, ("mAP3D IoU 0.5", "Pic forward FP32 (MiB)"), ("#18736d", "#8b5a2c")):
        if key in row:
            value = row[key]
            ax.barh(i, value, color=color, height=.64)
            ax.annotate(f"{value:.3f}" if ax is axes[0] else f"{value:.0f}",
                        (value, i), xytext=(4, 0), textcoords="offset points", va="center")
        else:
            ax.text(.02, i, "non mesuré", transform=ax.get_yaxis_transform(), va="center")
axes[0].set(xlim=(0, 1), xlabel="mAP 3D à IoU 0,50")
axes[1].set(xlabel="Pic mémoire PyTorch en MiB (forward FP32 seul)")
axes[1].margins(x=.2)
fig.suptitle("TotalSegmentator (256 CT pour l’entraînement, 25 pour le réglage, 60 réservés)")
fig.savefig(output / "benchmark.png", dpi=180)
plt.close(fig)

geometry = read(run / "geometry/geometry.json")
fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
alias = geometry["alias_std_hu"]
axes[0].bar(["Linéaire", "Gaussien", "Lanczos"], list(alias.values()), color="#305365")
axes[0].set(ylabel="Écart type résiduel (HU)", title="Damier synthétique après réduction")
labels = list(geometry["model"])
locs = np.arange(len(labels))
for offset, threshold, color in [(-.18, "0.5", "#18736d"), (.18, "0.75", "#ad632b")]:
    scores = [item["ap3d"][threshold]["mean"] for item in geometry["model"].values()]
    axes[1].bar(locs + offset, scores, width=.34, color=color, label=f"IoU {threshold}")
axes[1].set(ylim=(0, 1), ylabel="mAP 3D", title="Checkpoint figé évalué sur 60 CT")
axes[1].set_xticks(locs, labels, rotation=24, ha="right")
axes[1].legend()
fig.savefig(output / "resolution_aliasing.png", dpi=180)
plt.close(fig)
shutil.copyfile(run / "geometry/reechantillonnage.png", output / "reechantillonnage.png")

if (run / "dense-paired.json").exists():
    paired = read(run / "dense-paired.json")
    labels = ["Linéaire 128³ vs 96³", "Lanczos 128³ vs 96³", "Lanczos vs linéaire à 96³", "Lanczos vs linéaire à 128³"]
    keys = ["linear128 vs linear96", "lanczos128 vs lanczos96", "lanczos96 vs linear96", "lanczos128 vs linear128"]
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    y = np.arange(len(keys))
    for offset, threshold, color in [(-.14, "0.5", "#18736d"), (.14, "0.75", "#ad632b")]:
        values = [paired[threshold][key] for key in keys]
        delta = np.array([v["delta"] for v in values])
        bounds = np.array([v["bootstrap_ci95"] for v in values]).T
        ax.errorbar(delta, y + offset, xerr=[delta - bounds[0], bounds[1] - delta],
                    fmt="o", capsize=4, color=color, label=f"IoU {threshold}")
    ax.axvline(0, color="#637781", linestyle="--")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set(xlabel="Différence de mAP 3D (IC à 95 % apparié par scanner)",
           title="Effet de la taille et du filtre après réentraînement sur 60 CT")
    ax.legend(loc="lower right")
    fig.savefig(output / "resolution_reentrainement.png", dpi=180)
    plt.close(fig)

if (run / "native-crop.json").exists():
    crop = read(run / "native-crop.json")["summary"]
    keys = [f"retrait {side} / {state}" for side in ("inférieur", "supérieur") for state in ("entier", "partiel")]
    labels = [f"{side}\nMasque {state} (n={crop[key]['organs']})"
              for key in keys for side, state in [key.split(" / ")]]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained", gridspec_kw={"width_ratios": [2, 1]})
    pos = np.arange(len(keys))
    for i, (metric, legend, color) in enumerate((
        ("mean_iou_full_same_organs", "Scanner entier", "#305365"),
        ("mean_iou_visible", "Scanner recadré", "#18736d"),
    )):
        axes[0].bar(pos + (i - .5) * .34, [crop[key][metric] for key in keys], width=.33,
                    color=color, label=legend)
    axes[0].set_xticks(pos, labels)
    axes[0].set(ylabel="IoU 3D moyenne", ylim=(0, 1), title="Mêmes organes, avant et après retrait")
    axes[0].legend()
    absent = [crop[f"retrait {side} / hors champ"] for side in ("inférieur", "supérieur")]
    axes[1].bar([0, 1], [c["detected_rate"] for c in absent], color="#ad632b", width=.52)
    axes[1].set_xticks([0, 1], [f"Bas (n={absent[0]['organs']})", f"Haut (n={absent[1]['organs']})"])
    axes[1].set(ylabel="Fraction de boîtes émises", ylim=(0, 1), title="Masques entièrement retirés")
    fig.suptitle("Retrait simulé de 25 % des coupes natives sur 60 scanners")
    fig.savefig(output / "troncature_native.png", dpi=180)
    plt.close(fig)

amos_archive = root / "Mail/yolo-evals-lichir.zip"
if amos_archive.exists():
    with ZipFile(amos_archive) as archive:
        rows = []
        for name in ("yolo11n", "yolo11_medium", "yolo11_xlarge"):
            with archive.open(f"yolo/{name}.csv") as member:
                records = list(csv.DictReader(line.decode("utf-8-sig") for line in member))
            total, = [record for record in records if record["Class_Name"] == "mAP"]
            rows.append((name, float(total["AP50"]), float(total["AP"])))
    fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
    x = np.arange(3)
    for i, (metric, color) in enumerate((("mAP50 2D", "#18736d"), ("mAP50–95 2D", "#ad632b")), 1):
        bars = ax.bar(x + (i - 1.5) * .32, [row[i] for row in rows], width=.31, label=metric, color=color)
        ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set_xticks(x, ["YOLO11 Nano", "YOLO11 Medium", "YOLO11 XLarge"])
    ax.set(ylim=(0, 1.14), title="Résultats transmis sur AMOS22 (200 CT d’entraînement, 100 de validation)")
    ax.legend(loc="lower right")
    fig.savefig(output / "amos22_yolo11.png", dpi=180)
