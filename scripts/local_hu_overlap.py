"""Calibrate overlapping slab windows on shifted simulated defects."""
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from prjiav.corruptions import perturb_intensity
from prjiav.fast_filter import SlabHUFilter
from prjiav.hu_reference import intensity_features
from prjiav.train import f1
from scripts.shared_filter_heads import transformations


@torch.inference_mode()
def collect(source, subjects, local, stress):
    results={k:[] for k in (0,1)}
    for subject in subjects:
        image=nib.as_closest_canonical(nib.load(source/subject/"ct.nii.gz"))
        ct=image.get_fdata(dtype=np.float32)
        depth=ct.shape[2]
        sample,zs=[],[]
        for indices in np.array_split(np.arange(depth),8):
            step=max(1,int(ct.shape[0]*ct.shape[1]*len(indices)/10000))
            planes=[ct[:,:,z].ravel(order="K")[::step] for z in indices]
            sample.append(np.concatenate(planes))
            zs.append(np.repeat(indices,[len(p) for p in planes]))
        data,z=np.concatenate(sample),np.concatenate(zs)
        edges=np.array([p[0] for p in np.array_split(np.arange(depth),16)]+[depth])
        windows={0:[(edges[i],edges[i+2]) for i in range(0,15,2)],
                 1:[(edges[i],edges[i+2]) for i in range(15)]}
        selectors={k:[(z>=a)&(z<b) for a,b in v] for k,v in windows.items()}
        rng=np.random.default_rng([2031,int(subject[1:])])
        params=transformations(rng,stress)
        for fraction in (.0625,.125,.25):
            length=max(1,int(depth*fraction))
            start=int(rng.integers(depth-length+1))
            affected=(z>=start)&(z<start+length)
            for label in range(5):
                values=data.copy()
                if label: values[affected]=perturb_intensity(values[affected],**params[label-1])
                for key,masks in selectors.items():
                    x=torch.tensor(np.stack([intensity_features(values[m]) for m in masks]))
                    p=local.model((x-local.center)/local.scale).softmax(-1).numpy()[:,1:]
                    results[key].append((fraction,label,float(p.max()),int(p.max(0).argmax()+1)))
    return results


def score(rows,threshold):
    data=np.asarray(rows)
    target=data[:,1].astype(int)
    predicted=np.where(data[:,2]>=threshold,data[:,3],0).astype(int)
    return f1(target,predicted,range(5))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("source","partitions","model","output"):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    local=SlabHUFilter(args.model)
    split=json.loads(args.partitions.read_text())["subjects"]
    tune=collect(args.source,split["tune"],local,False)
    selected={k:max((score(rows,t)["macro"],float(t)) for t in np.linspace(.3,.99,30))[1]
              for k,rows in tune.items()}
    held=collect(args.source,split["holdout"],local,True)
    report={}
    for key,rows in held.items():
        mode="overlap" if key else "disjoint"
        report[mode]={"threshold":selected[key],
            "tune_macro":score(tune[key],selected[key])["macro"],
            "held":{f:score([r for r in rows if r[0]==f],selected[key]) for f in (.0625,.125,.25)}}
    checkpoint=torch.load(args.model,map_location="cpu",weights_only=True)
    checkpoint["threshold"]=selected[1]
    checkpoint["overlap"]=True
    torch.save(checkpoint,args.output/"model.pt")
    (args.output/"results.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    main()
