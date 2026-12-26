"""Plot paired confirmation results and resource costs for the joint model."""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


root=Path(sys.argv[1]).resolve()
p=root/"prjiav-local/fast-filter-v1"
out=root/"Rapport_PRJIAV/filtre_yolo"
old=json.loads((p/"joint-end-to-end-v2/results.json").read_text())["joint"]
new=json.loads((p/"joint-v3/results.json").read_text())
confirmation=json.loads((p/"joint-v3-confirmation-final/results.json").read_text())
plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"font.family":"DejaVu Sans"})


def scores(row):
    return [row["ap3d"]["0.5"]["mean"],row["coverage"]["macro"],row["hu"]["macro"]]


fig,axes=plt.subplots(1,2,figsize=(11,4.2),layout="constrained",sharey=True)
x=np.arange(3)
for ax,a,b,title,new_label in [
    (axes[0],old,new["held"],"60 CT exploratoires","Entraînement v3 · 24 coupes"),
    (axes[1],confirmation["previous"]["metrics"],confirmation["candidate"]["metrics"],"30 CT nouveaux · paramètres figés","Modèle sélectionné · 24 coupes")]:
    for offset,row,label,color in [(-.17,a,"Ancien · 12 coupes","#607785"),(.17,b,new_label,"#18736d")]:
        bars=ax.bar(x+offset,scores(row),width=.32,label=label,color=color)
        ax.bar_label(bars,fmt="%.3f",fontsize=9,padding=2)
    ax.set_xticks(x,["mAP50 3D","Couverture F1","HU F1"])
    ax.set_title(title)
    ax.set_ylim(0,1.14)
for ax in axes: ax.legend(loc="upper left",fontsize=8)
fig.suptitle("Amélioration du YOLO multitâche · même architecture, contexte accru")
fig.savefig(out/"multitache_v3_scores.png",dpi=180)
plt.close(fig)

fig,axes=plt.subplots(1,2,figsize=(9,4.2),layout="constrained")
methods=("previous","candidate")
labels=("12 coupes","24 coupes")
load=np.array([confirmation[k]["load_processing_total_p50_ms"][0] for k in methods])
proc=np.array([confirmation[k]["load_processing_total_p50_ms"][1] for k in methods])
axes[0].bar(labels,load,label="Décodage",color="#aebac0")
axes[0].bar(labels,proc,bottom=load,label="Filtre complet",color="#18736d")
axes[0].set_ylabel("Somme des médianes (ms)")
axes[0].legend()
bars=axes[1].bar(labels,[confirmation[k]["peak_mib"] for k in methods],color="#476a9b")
axes[1].bar_label(bars,fmt="%.0f",padding=3)
axes[1].set_ylabel("Pic alloué PyTorch (Mio)")
fig.suptitle("Coût en inférence · nouveaux CT · RTX 5080")
fig.savefig(out/"multitache_v3_cout.png",dpi=180)
plt.close(fig)
