"""Explore spatially localized intensity defects with eight lightweight slab heads."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import nibabel as nib
import numpy as np
import torch
from torch import nn

from prjiav.fast_filter import HUFilter
from prjiav.hu_reference import CLASSES, intensity_features, variants
from prjiav.train import f1
from scripts.shared_filter_heads import transformations
from prjiav.corruptions import perturb_intensity


def slabs(root, subject):
    ct=nib.as_closest_canonical(nib.load(root/subject/"ct.nii.gz")).get_fdata(dtype=np.float32)
    if ct.shape[2]<8:
        raise ValueError(f"{subject}: insufficient depth for eight slabs")
    values=[]
    for slab in np.array_split(ct,8,axis=2):
        x=slab.ravel(order="K")
        values.append(x[::max(1,x.size//10000)])
    return values


def fit(root, subjects):
    x,y=[],[]
    for subject in subjects:
        rng=np.random.default_rng([2029,int(subject[1:])])
        for sample in slabs(root,subject):
            for label,values in enumerate(variants(sample,rng,"wide")):
                x.append(intensity_features(values))
                y.append(label)
    x=torch.tensor(np.stack(x))
    y=torch.tensor(y)
    center,scale=x.mean(0),x.std(0).clamp_min(.01)
    x=(x-center)/scale
    model=nn.Sequential(nn.Linear(x.shape[1],48),nn.SiLU(),nn.Linear(48,5))
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    for _ in range(40):
        for ids in torch.randperm(len(x)).split(128):
            opt.zero_grad()
            loss=nn.functional.cross_entropy(model(x[ids]),y[ids])
            loss.backward()
            opt.step()
    return model.eval(),center,scale


@torch.inference_mode()
def collect(root,subjects,model,center,scale,baseline,stress):
    results={}
    for subject in subjects:
        samples=slabs(root,subject)
        rng=np.random.default_rng([2030,int(subject[1:])])
        params=transformations(rng,stress)
        for count in (1,2,8):
            rows=results.setdefault(count,[])
            start=int(rng.integers(9-count))
            for label in range(5):
                values=[perturb_intensity(v,**params[label-1]) if label and start<=i<start+count else v
                        for i,v in enumerate(samples)]
                x=torch.tensor(np.stack([intensity_features(v) for v in values]))
                probability=model((x-center)/scale).softmax(-1).numpy()
                old=baseline.predict_values(np.concatenate(values))
                rows.append(dict(target=label,slabs=probability.tolist(),baseline=CLASSES.index(max(old,key=old.get))))
    return results


def decisions(rows,threshold):
    actual=np.array([r["target"] for r in rows])
    p=np.asarray([r["slabs"] for r in rows])[:,:,1:]
    maximum=p.max((1,2))
    pred=p.max(1).argmax(1)+1
    pred[maximum<threshold]=0
    return {"local":f1(actual,pred,range(5)),"global":f1(actual,np.array([r["baseline"] for r in rows]),range(5))}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("source","partitions","baseline","output"):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(2029)
    torch.set_num_threads(2)
    split=json.loads(args.partitions.read_text())["subjects"]
    subjects=sorted(np.random.default_rng(2029).choice(split["train"],96,replace=False))
    model,center,scale=fit(args.source,subjects)
    baseline=HUFilter(args.baseline)
    tune=collect(args.source,split["tune"],model,center,scale,baseline,False)
    thresholds=np.linspace(.3,.99,30)
    rows=[row for group in tune.values() for row in group]
    score,threshold=max((decisions(rows,t)["local"]["macro"],float(t)) for t in thresholds)
    torch.save({"model":model.state_dict(),"center":center,"scale":scale,"threshold":threshold,
                "labels":CLASSES,"slabs":8},args.output/"model.pt")
    held=collect(args.source,split["holdout"],model,center,scale,baseline,True)
    result={"threshold":threshold,"tune_macro":score,"counts":{"train":96,"tune":25,"holdout":60},
            "held":{str(k):decisions(v,threshold) for k,v in held.items()}}
    (args.output/"results.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    main()
