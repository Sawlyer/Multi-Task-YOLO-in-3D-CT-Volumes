"""Time global and spatial HU filters on already loaded native CTs."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from prjiav.fast_filter import HUFilter, SlabHUFilter
from prjiav.infer import load_volume


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("source","partitions","global_model","slab_model","overlap_model","output"):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    torch.set_num_threads(2)
    subjects=json.loads(args.partitions.read_text())["subjects"]["holdout"]
    models={"global":HUFilter(args.global_model),"slabs":SlabHUFilter(args.slab_model),
            "overlap":SlabHUFilter(args.overlap_model)}
    timings={name:[] for name in models}
    for i,subject in enumerate(subjects):
        ct,_=load_volume(args.source/subject/"ct.nii.gz")
        # Rotate the execution order to limit cache-related ordering bias.
        names=list(models)
        for name in names[i%3:]+names[:i%3]:
            start=perf_counter()
            models[name].predict(ct)
            timings[name].append((perf_counter()-start)*1000)
    result={"subjects":len(subjects),"threads":torch.get_num_threads(),
            "ms_p50_p95":{k:np.percentile(v,[50,95]).tolist() for k,v in timings.items()},
            "parameters":{k:sum(p.numel() for p in v.model.parameters()) for k,v in models.items()}}
    args.output.write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    main()
