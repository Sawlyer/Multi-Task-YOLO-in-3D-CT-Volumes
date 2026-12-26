"""Figures for the transferred YOLO study, using recorded experiments only."""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import nibabel as nib
import numpy as np

from prjiav.fast_filter import assemble
from prjiav.train import iou3d
from prjiav.cohort import ORGANS


root=Path(sys.argv[1]).resolve()
run=root/"prjiav-local/fast-filter-v1"
out=root/"Rapport_PRJIAV/filtre_yolo"
out.mkdir(parents=True,exist_ok=True)
study=json.loads((run/"study-v2/results.json").read_text())
shared=json.loads((run/"shared-heads/results.json").read_text())
plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"font.family":"DejaVu Sans"})
colors=dict(n="#18736d",m="#ad632b",x="#476a9b")
fig,ax=plt.subplots(figsize=(8,5),layout="constrained")
for row in study["tune"]:
    c=row["config"]
    x=row["detect_p50_p95_ms"][0]
    y=row["ap3d"]["0.5"]["mean"]
    ax.scatter(x,y,color=colors[c["model"]],s=65)
    ax.annotate(f"{c['model']} {c['size']} / {c['count']}",(x,y),xytext=(4,4),textcoords="offset points",fontsize=9)
ax.set(xlabel="Temps médian localisation (ms/CT, volume déjà décodé)",ylabel="mAP 3D à IoU 0,50",
       title="Poids AMOS22 · réglage sur 25 CT · taille / nombre de coupes",ylim=(0,1))
fig.savefig(out/"frontiere_precision_cout.png",dpi=180)
plt.close(fig)

labels=["Nano 48","Medium 24","XLarge 24","Nano 24"]
rows=[r["ap3d"] for r in study["holdout"]]+[shared["localization_ap"]]
for file in ("finetune/results.json","finetune-triplets/results.json"):
    if (run/file).exists():
        finetune=json.loads((run/file).read_text())
        for name,value in finetune.items():
            labels.append({"transfer":"Nano affiné","scratch":"Nano aléatoire","triplets":"Nano 2,5D"}[name])
            rows.append(value["holdout"]["ap3d"])
fig,ax=plt.subplots(figsize=(10,4.7),layout="constrained")
x=np.arange(len(labels))
for offset,metric,color in [(-.17,"0.5","#18736d"),(.17,"0.75","#ad632b")]:
    bars=ax.bar(x+offset,[r[metric]["mean"] for r in rows],.32,color=color,label=f"IoU {metric}")
    ax.bar_label(bars,fmt="%.3f",fontsize=8,padding=2)
ax.set(ylim=(0,1.08),ylabel="mAP 3D",title="Localisation · mêmes 60 CT exploratoires")
ax.set_xticks(x,labels,rotation=14,ha="right")
ax.legend()
fig.savefig(out/"comparaison_amos.png",dpi=180)
plt.close(fig)

if (run/"official/results.json").exists():
    official=json.loads((run/"official/results.json").read_text())
    dense=json.loads((root/"prjiav-local/test-officiel-v1/evaluation/summary.json").read_text())
    variants=[("YOLO Nano 24",official["raw_ap"]),("Dense 96³",dense["models"]["linear96"]["model"]["ap3d"]),
              ("Dense 128³",dense["models"]["linear128"]["model"]["ap3d"]),
              ("Dense Lanczos 128³",dense["models"]["lanczos128"]["model"]["ap3d"])]
    fig,ax=plt.subplots(figsize=(8,4.4),layout="constrained")
    x=np.arange(len(variants))
    for offset,metric,color in [(-.17,"0.5","#18736d"),(.17,"0.75","#ad632b")]:
        bars=ax.bar(x+offset,[a[metric]["mean"] for _,a in variants],.32,color=color,label=f"IoU {metric}")
        ax.bar_label(bars,fmt="%.3f",padding=3)
    ax.set(ylim=(0,1.05),ylabel="mAP 3D",title="109 CT officiels · protocoles figés avant évaluation")
    ax.set_xticks(x,[label for label,_ in variants],rotation=12,ha="right")
    ax.legend()
    fig.savefig(out/"test_officiel.png",dpi=180)
    plt.close(fig)

if (run/"rule-ablation.json").exists():
    rule=json.loads((run/"rule-ablation.json").read_text())
    official=json.loads((run/"official/results.json").read_text())
    fig,ax=plt.subplots(figsize=(7,4),layout="constrained")
    categories=["Masque conservé","Partiel","Retiré"]
    x=np.arange(3)
    for i,(scores,label,color) in enumerate(((rule["official"]["simulated_outside_proxy"]["by_class"],
        "Règle géométrique (absence comme proxy)","#18736d"),
        (official["coverage_clean"]["coverage"]["by_class"],"Têtes partagées","#ad632b"))):
        bars=ax.bar(x+(i-.5)*.34,[scores[str(k)] for k in range(3)],.32,label=label,color=color)
        ax.bar_label(bars,fmt="%.2f",padding=3)
    ax.set_xticks(x,categories)
    ax.set(ylim=(0,1.15),ylabel="F1",title="Couverture simulée · 109 CT officiels")
    ax.legend(fontsize=8,loc="upper right")
    fig.savefig(out/"couverture_officielle.png",dpi=180)
    plt.close(fig)

if (run/"local-hu-overlap/results.json").exists():
    offgrid=json.loads((run/"local-hu-offgrid.json").read_text())
    overlap=json.loads((run/"local-hu-overlap/results.json").read_text())
    fig,ax=plt.subplots(figsize=(8,4.2),layout="constrained")
    keys=("0.0625","0.125","0.25")
    x=np.arange(3)
    for i,(label,color,values) in enumerate([
        ("HU global","#82939e",[offgrid["held"][k]["global"]["macro"] for k in keys]),
        ("8 zones","#ad632b",[overlap["disjoint"]["held"][k]["macro"] for k in keys]),
        ("15 zones chevauchantes","#18736d",[overlap["overlap"]["held"][k]["macro"] for k in keys])]):
        bars=ax.bar(x+(i-1)*.25,values,.24,label=label,color=color)
        ax.bar_label(bars,fmt="%.2f",fontsize=8,padding=2)
    ax.set_xticks(x,["6,25 %","12,5 %","25 %"])
    ax.set(ylim=(0,1.1),ylabel="F1 macro · 5 classes",xlabel="Fraction axiale corrompue",
           title="Corruptions HU décalées des limites de zone · 60 CT exploratoires")
    ax.legend()
    fig.savefig(out/"hu_defauts_localises.png",dpi=180)
    plt.close(fig)

if (run/"cost.json").exists():
    cost=json.loads((run/"cost.json").read_text())
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    labels=[k for k in cost if cost[k]["peak_mib"] is not None]
    positions=np.arange(len(labels))
    bottom=np.zeros(len(labels))
    for key,label,color in [("load_ms_p50_p95","Décodage","#aebac0"),
             ("localization_and_coverage_ms_p50_p95","Localisation + couverture","#18736d"),
             ("hu_ms_p50_p95","HU (si séparé)","#ad632b")]:
        values=np.array([cost[k][key][0] for k in labels])
        axes[0].bar(positions,values,bottom=bottom,label=label,color=color)
        bottom+=values
    axes[0].set_ylabel("Somme des médianes de chaque étape (ms)")
    axes[0].legend(fontsize=8)
    bars=axes[1].bar(positions,[cost[k]["peak_mib"] for k in labels],color="#476a9b")
    axes[1].bar_label(bars,fmt="%.0f",padding=3)
    axes[1].set_ylabel("Pic alloué PyTorch (Mio)")
    for ax in axes: ax.set_xticks(positions,labels,rotation=18,ha="right")
    fig.suptitle("Coût du filtre complet · 60 CT · RTX 5080")
    fig.savefig(out/"cout_complet.png",dpi=180)
    plt.close(fig)

records=json.loads((run/"study-v2/held-n.json").read_text())
cfg=study["holdout"][0]["config"]
examples=[]
for row in records:
    for index,(known,native,org) in enumerate(zip(row["present"],row["target"],row["records"])):
        if known!=1: continue
        proposal=assemble(org,row["count"],cfg["threshold"],cfg["gap"])
        box=np.array(proposal["box"]) if proposal else np.zeros(6)
        examples.append((float(iou3d(box,np.array(native))),row["subject"],index,np.array(native),box,proposal is not None))
examples.sort(key=lambda x:x[0])
fig,axes=plt.subplots(1,3,figsize=(11,5),layout="constrained")
chosen=set()
for ax,q in zip(axes,(.1,.5,.9)):
    start=int(q*(len(examples)-1))
    case=next(x for x in examples[start:] if x[1] not in chosen)
    overlap,subject,organ,target,predicted,found=case
    chosen.add(subject)
    image=nib.as_closest_canonical(nib.load(root/"prjiav-local/dense-cohort"/subject/"ct.nii.gz"))
    ct=image.get_fdata(dtype=np.float32)
    extent=np.array(ct.shape)*nib.affines.voxel_sizes(image.affine)
    plane=int(target.reshape(2,3)[:,1].mean()*ct.shape[1])
    ax.imshow(ct[:,plane,:].T,origin="lower",extent=(0,extent[0],0,extent[2]),cmap="gray",vmin=-160,vmax=240)
    for box,color,ls in ((target,"#4dd5ee","-"),(predicted,"#ffb653","--")):
        if color=="#ffb653" and not found: continue
        b=box.reshape(2,3)*extent
        ax.add_patch(Rectangle((b[0,0],b[0,2]),b[1,0]-b[0,0],b[1,2]-b[0,2],
                              fill=False,color=color,linestyle=ls,linewidth=2))
    ax.set_title(f"{ORGANS[organ].replace('_',' ')}\nIoU {overlap:.2f}")
    ax.axis("off")
fig.suptitle("Nano AMOS · exemples aux 10e, 50e et 90e percentiles\nCible cyan, prédiction orange · projection coronale")
fig.savefig(out/"exemples_amos.png",dpi=180)
plt.close(fig)
