"""Fit two auxiliary heads jointly with frozen transferred YOLO features."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import nibabel as nib
import numpy as np
import torch
from torch import nn

from prjiav.corruptions import perturb_intensity
from prjiav.audit import mask_geometry
from prjiav.cohort import ORGANS
from prjiav.fast_filter import SliceLocalizer, HUFilter, SharedHeads, assemble, coverage_features, shared_predictions
from prjiav.hu_reference import intensity_features, CLASSES
from prjiav.train import f1, detection_metrics, iou3d


def transformations(rng, stress):
    sign = rng.choice([-1,1])
    return [dict(offset=float(sign*rng.uniform(60,100) if stress else sign*rng.uniform(45,260))),
            dict(gain=float(rng.choice([.8,1.2]) if stress else rng.uniform(.45,.9))),
            dict(clip=(-350.,550.) if stress else (float(rng.uniform(-450,-100)),float(rng.uniform(200,650)))),
            dict(step=16 if stress else int(rng.choice([12,24,32,48,64,80])))]


def collect(args, detector, hu_model, config, subjects, group):
    arrays={key:[] for key in ("visual","geometry","hu","cover","quality","original","baseline_hu","proposal_exists")}
    source_cases=[]
    latency=[]
    for subject in subjects:
        image=nib.as_closest_canonical(nib.load(args.source/subject/"ct.nii.gz"))
        ct=image.get_fdata(dtype=np.float32)
        depth=ct.shape[2]
        rng=np.random.default_rng([2028,int(subject[1:])])
        masks=[]
        target_boxes=[]
        target_present=[]
        for organ in ORGANS:
            mask=nib.as_closest_canonical(nib.load(args.source/subject/"segmentations"/f"{organ}.nii.gz"))
            if mask.shape!=ct.shape or not np.allclose(mask.affine,image.affine):
                raise ValueError(f"{subject}: unaligned mask")
            values=np.asarray(mask.dataobj)
            masks.append(np.count_nonzero(values,axis=(0,1)))
            if args.prepared is None:
                geometry=mask_geometry(values)
                known=geometry["status"]=="present"
                target_present.append(1 if known else -1)
                target_boxes.append((np.array(geometry["box_voxel_half_open"])/ct.shape).ravel() if known else np.zeros(6))
        # Source, native axial crops, then independent intensity corruptions.
        scenarios=[(0,depth,0,{},True)]
        for fraction in ((.25,.4,.55) if group=="holdout" else (.25,.4)):
            cut=int(depth*fraction)
            if rng.integers(2): scenarios.append((cut,depth,0,{},False))
            else: scenarios.append((0,depth-cut,0,{},False))
        scenarios.extend((0,depth,i,params,False) for i,params in enumerate(transformations(rng,group=="holdout"),1))
        for start,stop,quality,params,original in scenarios:
            scan=ct[:,:,start:stop]
            started=perf_counter()
            transform=(lambda v: perturb_intensity(v,**params)) if params else None
            records,count,visual=detector.collect(scan,config["size"],config["count"],config["orientation"],
                                            config["batch"],transform=transform,features=True)
            proposals=[assemble(r,count,config["threshold"],config["gap"]) for r in records]
            geometry=np.array([coverage_features(p,count,i) for i,p in enumerate(proposals)])
            raw=scan.ravel(order="K")
            sample=raw[::max(1,raw.size//80000)]
            if transform: sample=transform(sample)
            hu=intensity_features(sample)
            base=hu_model.predict_values(sample)
            cover=[]
            for mass in masks:
                total=mass.sum()
                retained=mass[start:stop].sum()
                cover.append(-1 if not total else 2 if not retained else 0 if retained==total else 1)
            if original:
                latency.append((perf_counter()-started)*1000)
                if args.prepared is None:
                    source_cases.append((np.asarray(target_present),np.asarray(target_boxes),proposals))
                else:
                    with np.load(args.prepared/group/f"{subject}.npz") as known:
                        source_cases.append((known["present"],known["boxes"],proposals))
            for key,value in dict(visual=visual,geometry=geometry,hu=hu,cover=cover,quality=quality,
                                   original=original,baseline_hu=CLASSES.index(max(base,key=base.get)),
                                   proposal_exists=[p is not None for p in proposals]).items():
                arrays[key].append(value)
        print(group,subject,flush=True)
    return {k:np.asarray(v) for k,v in arrays.items()},source_cases,latency


def metrics(model,state,data):
    with torch.inference_mode():
        cover,hu=shared_predictions(model,state,data["visual"],data["geometry"],data["hu"])
    coverage=cover.argmax(-1).numpy()
    # A missing detection cannot certify that an organ is visible.
    coverage[(~data["proposal_exists"]) & (coverage!=2)]=3
    c=f1(data["cover"].ravel(),coverage.ravel(),range(3))
    q=hu.argmax(-1).numpy()
    raw=data["cover"]==2
    found=data["proposal_exists"]
    return {"coverage":c,"hu":f1(data["quality"],q,range(5)),
            "hu_baseline":f1(data["quality"],data["baseline_hu"],range(5)),
            "outside_boxes_raw":int((found&raw).sum()),
            "outside_boxes_after_gate":int((found&raw&np.isin(coverage,[0,1])).sum()),
            "visible_boxes_raw":int((found&(data["cover"]>=0)&~raw).sum()),
            "visible_boxes_after_gate":int((found&(data["cover"]>=0)&~raw&np.isin(coverage,[0,1])).sum())}


def fit(train,tune):
    model=SharedHeads(train["visual"].shape[-1],train["hu"].shape[-1],train["geometry"].shape[-1])
    inputs=[torch.tensor(train[k],dtype=torch.float32) for k in ("visual","geometry","hu")]
    means=[a.mean(tuple(range(a.ndim-1))) for a in inputs]
    scales=[a.std(tuple(range(a.ndim-1))).clamp_min(.01) for a in inputs]
    state={"mean":means,"scale":scales}
    x=[(a-b)/s for a,b,s in zip(inputs,means,scales)]
    c=torch.tensor(train["cover"])
    q=torch.tensor(train["quality"])
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.002)
    count=torch.bincount(c[c>=0],minlength=3).float()
    weight=count.sum()/(3*count.clamp_min(1))
    best=-1
    for epoch in range(1,61):
        model.train()
        for ids in torch.randperm(len(c)).split(64):
            opt.zero_grad()
            cp,qp=model(*(a[ids] for a in x))
            loss=nn.functional.cross_entropy(cp.reshape(-1,3),c[ids].flatten(),weight=weight,ignore_index=-1)+nn.functional.cross_entropy(qp,q[ids])
            loss.backward()
            opt.step()
        if epoch%5==0:
            model.eval()
            score=metrics(model,state,tune)
            value=(score["coverage"]["macro"]+score["hu"]["macro"])/2
            if value>best:
                best=value
                state["model"]={k:v.detach().clone() for k,v in model.state_dict().items()}
                state["epoch"]=epoch
    model.load_state_dict(state["model"])
    model.eval()
    return model,state


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("source","prepared","study","weights","hu","output"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--device",default="0")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(2028)
    torch.set_num_threads(2)
    study=json.loads((args.study/"frozen.json").read_text())
    viable=[r for r in study["tune"] if r["config"]["model"]=="n" and r["ap3d"]["0.5"]["mean"]>=.70]
    config=min(viable,key=lambda x:x["detect_p50_p95_ms"][0])["config"] if viable else study["chosen"][0]
    (args.output/"config.json").write_text(json.dumps(config,indent=2))
    split=json.loads((args.prepared/"partitions.json").read_text())["subjects"]
    rng=np.random.default_rng(2028)
    train_subjects=sorted(rng.choice(split["train"],size=96,replace=False).tolist())
    detector=SliceLocalizer(args.weights,args.device)
    hu=HUFilter(args.hu)
    groups={}
    for group,subjects in (("train",train_subjects),("tune",split["tune"])):
        data,_,_=collect(args,detector,hu,config,subjects,group)
        groups[group]=data
        np.savez_compressed(args.output/f"{group}.npz",**data)
    model,state=fit(groups["train"],groups["tune"])
    state["config"]=config
    state["dims"]=[groups["train"]["visual"].shape[-1],groups["train"]["hu"].shape[-1],groups["train"]["geometry"].shape[-1]]
    state["weights_sha256"]=hashlib.sha256(args.weights.read_bytes()).hexdigest()
    torch.save(state,args.output/"heads.pt")
    held,cases,latency=collect(args,detector,hu,config,split["holdout"],"holdout")
    np.savez_compressed(args.output/"holdout.npz",**held)
    present,overlap,score,found=[],[],[],[]
    for p,target,proposals in cases:
        boxes=np.array([x["box"] if x else np.zeros(6) for x in proposals])
        present.append(p); overlap.append(iou3d(boxes,target))
        score.append([x["score"] if x else 0 for x in proposals])
        found.append([x is not None for x in proposals])
    report={"config":config,"subjects":{"train":len(train_subjects),"tune":len(split["tune"]),"holdout":len(split["holdout"])},
            "epoch":state["epoch"],"parameters":sum(p.numel() for p in model.parameters()),
            "localization_ap":detection_metrics(np.array(present),np.array(score),np.array(overlap),np.array(found)),
            "tune":metrics(model,state,groups["tune"]),"holdout":metrics(model,state,held),
            "feature_pipeline_p50_p95_ms":np.percentile(latency,[50,95]).tolist(),
            "seed":2028,"torch":torch.__version__}
    (args.output/"results.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    main()
