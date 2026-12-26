"""Compare frozen joint filters on previously unused CTs and profile native inference."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from prjiav.fast_filter import assemble
from prjiav.hu_reference import intensity_features
from prjiav.infer import load_volume
from prjiav.joint_yolo import JointYOLO,sampled_input,decode
from prjiav.train import average_precision, f1, iou3d
from scripts.improve_joint_filter import metrics
from scripts.joint_yolo_study import prepare,predict


def subject_results(rows,config):
    subjects={}
    absent=raw=gated=visible=visible_raw=visible_gated=0
    for case,records,coverage,hu in rows:
        entry=subjects.setdefault(case["subject"],{"coverage_target":[],"coverage_pred":[],"hu_target":[],"hu_pred":[]})
        proposals=[assemble(r,config["count"],config["threshold"],config["gap"]) for r in records]
        found=np.array([p is not None for p in proposals])
        target=np.array(case["cover"])
        if case["quality"]==0:
            entry["coverage_target"].extend(target.tolist())
            entry["coverage_pred"].extend(coverage.tolist())
            outside=target==2
            seen=(target>=0)&~outside
            absent+=int(outside.sum());raw+=int((outside&found).sum())
            gated+=int((outside&found&(coverage!=2)).sum())
            visible+=int(seen.sum());visible_raw+=int((seen&found).sum())
            visible_gated+=int((seen&found&(coverage!=2)).sum())
        if case["original"] or case["quality"]!=0:
            entry["hu_target"].append(case["quality"])
            entry["hu_pred"].append(hu)
        if case["original"]:
            boxes=np.array([p["box"] if p else np.zeros(6) for p in proposals])
            entry["present"]=case["present"]
            entry["iou"]=iou3d(boxes,np.array(case["boxes"])).tolist()
            entry["score"]=[p["score"] if p else None for p in proposals]
    return subjects,{"outside":absent,"outside_boxes_raw":raw,"outside_boxes_after_gate":gated,
                     "visible":visible,"visible_boxes_raw":visible_raw,"visible_boxes_after_gate":visible_gated}


def paired(before,after):
    names=sorted(before)
    if set(names)!=set(after):
        raise ValueError("Different confirmation cohorts")
    def values(records,indices):
        data=[records[names[i]] for i in indices]
        present=np.asarray([r["present"] for r in data])
        iou=np.asarray([r["iou"] for r in data])
        score=np.asarray([r["score"] for r in data],dtype=float)
        ap=[average_precision(p,s,q,.5) for p,s,q in zip(present.T,score.T,iou.T)]
        cover=f1(np.concatenate([r["coverage_target"] for r in data]),
                 np.concatenate([r["coverage_pred"] for r in data]),range(3))["macro"]
        hu=f1(np.concatenate([r["hu_target"] for r in data]),
              np.concatenate([r["hu_pred"] for r in data]),range(5))["macro"]
        return np.array([np.mean([v for v in ap if v is not None]),cover,hu])
    rng=np.random.default_rng(2034)
    draws=rng.integers(len(names),size=(500,len(names)))
    delta=np.array([values(after,d)-values(before,d) for d in draws])
    point=values(after,np.arange(len(names)))-values(before,np.arange(len(names)))
    return {name:{"delta":float(point[i]),"ci95":np.percentile(delta[:,i],[2.5,97.5]).tolist()}
            for i,name in enumerate(("ap50","coverage_f1","hu_f1"))}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("source","base","previous","candidate","output"):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    manifest=args.source/"manifest.json"
    subjects=sorted(json.loads(manifest.read_text())["subjects"])
    frozen={"manifest_sha256":hashlib.sha256(manifest.read_bytes()).hexdigest(),"subjects":len(subjects),
            "bootstrap_seed":2034,"metrics":["AP50","coverage macro F1","HU macro F1"],"checkpoints":{}}
    for name in ("previous","candidate"):
        path=getattr(args,name)
        state=torch.load(path,map_location="cpu",weights_only=True)
        frozen["checkpoints"][name]={"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"config":state["config"]}
    (args.output/"protocol.json").write_text(json.dumps(frozen,indent=2))
    device=torch.device("cuda")
    report={}
    records={}
    for name in ("previous","candidate"):
        path=getattr(args,name)
        state=torch.load(path,map_location="cpu",weights_only=True)
        config=state["config"]
        model=JointYOLO(args.base,state.get("variant",1)).cuda().eval()
        model.load_state_dict(state["model"])
        cases=prepare(args.source,subjects,"holdout",count=config["count"])
        rows=predict(model,cases,state["hu_mean"],state["hu_scale"],device,config)
        results=metrics(rows,config)
        records[name],false_boxes=subject_results(rows,config)
        del cases,rows
        times=[]
        peaks=[]
        for i,subject in enumerate(subjects):
            start=perf_counter()
            volume,_=load_volume(args.source/subject/"ct.nii.gz")
            loaded=perf_counter()
            torch.cuda.reset_peak_memory_stats()
            with torch.inference_mode():
                gray,_=sampled_input(volume,config["size"],config["count"])
                values=volume.ravel(order="K")
                hu=(torch.tensor(intensity_features(values[::max(1,values.size//80000)]))-state["hu_mean"])/state["hu_scale"]
                with torch.autocast("cuda"):
                    p,c,q=model(torch.from_numpy(gray)[None].cuda(),hu[None].cuda())
                if "coverage_bias" in config:
                    c=c+torch.tensor(config["coverage_bias"],device=device)
                if "hu_bias" in config:
                    q=q+torch.tensor(config["hu_bias"],device=device)
                detections=decode(p,config["count"],config["size"])
                [assemble(r,config["count"],config["threshold"],config["gap"]) for r in detections]
                c.softmax(-1).cpu();q.softmax(-1).cpu()
                torch.cuda.synchronize()
            end=perf_counter()
            if i:
                times.append([(loaded-start)*1000,(end-loaded)*1000,(end-start)*1000])
                peaks.append(torch.cuda.max_memory_allocated()/2**20)
            del p,c,q,gray,volume
        report[name]={"subjects":len(subjects),"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
            "config":config,"metrics":results,"parameters":sum(p.numel() for p in model.parameters()),
            "simulated_coverage_boxes":false_boxes,
            "load_processing_total_p50_ms":np.percentile(times,50,axis=0).tolist(),
            "load_processing_total_p95_ms":np.percentile(times,95,axis=0).tolist(),
            "peak_mib":max(peaks)}
        print(name,report[name],flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    report["paired_bootstrap"]=paired(records["previous"],records["candidate"])
    (args.output/"results.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
