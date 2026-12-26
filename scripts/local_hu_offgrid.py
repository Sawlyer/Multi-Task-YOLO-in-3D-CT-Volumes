"""Stress-test the calibrated slab HU filter on shifted native axial intervals."""
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from prjiav.corruptions import perturb_intensity
from prjiav.fast_filter import HUFilter, SlabHUFilter
from prjiav.hu_reference import CLASSES, intensity_features
from scripts.local_hu_filter import decisions
from scripts.shared_filter_heads import transformations


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("source","partitions","baseline","local","output"):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    torch.set_num_threads(2)
    baseline=HUFilter(args.baseline)
    local=SlabHUFilter(args.local)
    subjects=json.loads(args.partitions.read_text())["subjects"]["holdout"]
    groups={f:[] for f in (.0625,.125,.25)}
    for subject in subjects:
        image=nib.as_closest_canonical(nib.load(args.source/subject/"ct.nii.gz"))
        ct=image.get_fdata(dtype=np.float32)
        depth=ct.shape[2]
        samples=[]
        for indices in np.array_split(np.arange(depth),8):
            step=max(1,int(ct.shape[0]*ct.shape[1]*len(indices)/10000))
            vals=[ct[:,:,z].ravel(order="K")[::step] for z in indices]
            samples.append((np.concatenate(vals),np.repeat(indices,[len(x) for x in vals])))
        rng=np.random.default_rng([2031,int(subject[1:])])
        params=transformations(rng,True)
        for fraction in groups:
            length=max(1,int(depth*fraction))
            start=int(rng.integers(depth-length+1))
            for label in range(5):
                values=[]
                for data,z in samples:
                    sample=data.copy()
                    affected=(z>=start)&(z<start+length)
                    if label:
                        sample[affected]=perturb_intensity(sample[affected],**params[label-1])
                    values.append(sample)
                x=torch.tensor(np.stack([intensity_features(v) for v in values]))
                probability=local.model((x-local.center)/local.scale).softmax(-1).numpy()
                old=baseline.predict_values(np.concatenate(values))
                groups[fraction].append(dict(target=label,slabs=probability.tolist(),
                                              baseline=CLASSES.index(max(old,key=old.get))))
    result={"subjects":len(subjects),"seed":2031,"threshold":local.threshold,
            "held":{str(k):decisions(v,local.threshold) for k,v in groups.items()}}
    args.output.write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    main()
