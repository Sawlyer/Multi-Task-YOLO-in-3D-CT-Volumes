"""Tune reconstruction variants and adaptive sampling from cached tuning predictions."""
import argparse
import gzip
import json
from pathlib import Path
from itertools import product

import numpy as np

from prjiav.research_policy import proposals,softmax
from prjiav.train import detection_metrics,f1,iou3d


def load_rows(path):
    with gzip.open(path,"rt",encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def local_score(rows,proposed):
    present,overlap,scores,detected=[],[],[],[]
    for row,boxes in zip(rows,proposed):
        if not row["original"]:
            continue
        xyz=np.asarray([p["box"] if p else np.zeros(6) for p in boxes])
        present.append(row["present"])
        overlap.append(iou3d(xyz,np.asarray(row["boxes"])))
        scores.append([p["score"] if p else 0 for p in boxes])
        detected.append([p is not None for p in boxes])
    return detection_metrics(np.asarray(present),np.asarray(scores),np.asarray(overlap),np.asarray(detected))


def metrics(rows,proposed):
    clean=[r for r in rows if r["quality"]==0]
    intensity=[r for r in rows if r["original"] or r["quality"]!=0]
    return {"ap3d":local_score(rows,proposed),
            "coverage":f1(np.asarray([r["cover"] for r in clean]).ravel(),
                          np.asarray([r["coverage_prediction"] for r in clean]).ravel(),range(3)),
            "hu":f1(np.asarray([r["quality"] for r in intensity]),
                    np.asarray([r["hu_prediction"] for r in intensity]),range(5))}


def utility(m):
    return .5*m["ap3d"]["0.5"]["mean"]+.25*m["coverage"]["macro"]+.25*m["hu"]["macro"]


def evidence(rows,proposed):
    values=[]
    for row,boxes in zip(rows,proposed):
        cover=softmax(row["coverage_logits"])
        hu=softmax(row["hu_logits"])
        consistent=True
        confidence=[]
        for i,p in enumerate(boxes):
            if cover[i].argmax()==2:
                consistent &= p is None
            else:
                consistent &= p is not None
                confidence.append(p["score"] if p else 0.)
        values.append([consistent,float(cover.max(-1).min()),min(confidence,default=1.),float(hu.max())])
    return np.asarray(values)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sampling",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    sampling=json.loads((args.sampling/"summary.json").read_text())
    counts=sorted(int(k) for k in sampling["results"])
    data={}
    reference=[]
    configs={}
    recon={}
    timings={}
    all_static=[]
    for count in counts:
        rows=load_rows(args.sampling/f"cases-{count}.jsonl.gz")
        key=[(r["subject"],r["original"],r["quality"],r["cover"],r["boxes"]) for r in rows]
        if reference and reference!=key: raise ValueError("Sampling scenarios differ")
        reference=key
        data[count]=rows
        static=sampling["results"][str(count)]
        config=dict(static["selected_config"],mode="baseline")
        originals=[r for r in rows if r["original"]]
        timings[count]=static["latency_ms"]["p50"]
        # Keep threshold and gap search bounded on the same tuning set.
        candidates=[config]
        for mode,threshold,gap in product(("trim","track","track_trim"),(.1,.2,.3,.4,.5),(0,1,2)):
            candidates.append({**config,"mode":mode,"threshold":threshold,"gap":gap})
        selected=None
        for choice in candidates:
            p=[proposals(r,choice) for r in originals]
            m=local_score(originals,p)
            rank=(m["0.5"]["mean"],m["0.75"]["mean"])
            if selected is None or rank>selected[0]:
                selected=(rank,choice)
        configs[count]=selected[1]
        recon[count]=[proposals(r,configs[count]) for r in rows]
        all_static.append({"config":configs[count],"metrics":metrics(rows,recon[count]),
                           "estimated_ms":timings[count],
                           "baseline_config":config,"baseline_metrics":metrics(rows,[proposals(r,config) for r in rows])})
        print("static",count,configs[count],all_static[-1]["metrics"]["ap3d"]["0.5"]["mean"],flush=True)
    adaptive=[]
    for low,high in ((12,24),(12,32),(16,24),(16,32),(20,32),(24,40)):
        if low not in data or high not in data: continue
        info=evidence(data[low],recon[low])
        originals=np.asarray([r["original"] for r in data[low]],dtype=bool)
        for cc,bc,hc in product((.35,.5,.65,.8),(.2,.35,.5),(.4,.65)):
            escalation=(info[:,0]==0)|(info[:,1]<cc)|(info[:,2]<bc)|(info[:,3]<hc)
            rows=[data[high][i] if use else data[low][i] for i,use in enumerate(escalation)]
            p=[recon[high][i] if use else recon[low][i] for i,use in enumerate(escalation)]
            m=metrics(rows,p)
            frac=float(escalation[originals].mean())
            adaptive.append({"low":configs[low],"high":configs[high],
                             "coverage_conf":cc,"box_conf":bc,"hu_conf":hc,
                             "original_escalation_rate":frac,"all_escalation_rate":float(escalation.mean()),
                             "estimated_ms":timings[low]+frac*timings[high],
                             "metrics":m,"utility":utility(m)})
    for row in all_static: row["utility"]=utility(row["metrics"])
    # Tuning-group selection only. Distinguish high quality and speed-budget points.
    budget=1.35*timings[24]
    candidates=[dict(row,type="static") for row in all_static]+[dict(row,type="adaptive") for row in adaptive]
    best=max(candidates,key=lambda r:r["utility"])
    balanced=max((r for r in candidates if r["estimated_ms"]<=budget),key=lambda r:r["utility"])
    fast_options=[r for r in candidates if r["utility"]>=balanced["utility"]-.03]
    fast=min(fast_options,key=lambda r:r["estimated_ms"])
    pareto=[r for r in candidates if not any(s["estimated_ms"]<=r["estimated_ms"] and s["utility"]>=r["utility"]
                and (s["estimated_ms"]<r["estimated_ms"] or s["utility"]>r["utility"]) for s in candidates)]
    result={"scope":"25 tuning CT; time estimate is preprocessed forward/decode, adaptive sums two passes",
            "selection":"utility = .5 AP50 + .25 coverage F1 + .25 HU F1; balanced budget 135% of 24",
            "static":all_static,"adaptive":adaptive,"pareto":pareto,"selected":{"best":best,"balanced":balanced,"fast":fast}}
    (args.output/"results.json").write_text(json.dumps(result,indent=2))
    for name,row in result["selected"].items():
        print(name,row["type"],row.get("config") or (row["low"],row["high"]),row["utility"],row["estimated_ms"],flush=True)


if __name__=="__main__":
    main()
