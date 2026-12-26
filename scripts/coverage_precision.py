"""Evaluate fused FP16 runtime with the new coverage weights on tuning CT only."""
import argparse
import gc
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from prjiav.coverage_runtime import CoverageFilter
from prjiav.infer import load_volume
from scripts.research_policy import metrics
from scripts.research_sampling import scenarios
from scripts.coverage_confirmation import digest


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('source','partitions','base','checkpoint','head','output'):
        p.add_argument(key,type=Path)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    subjects=sorted(json.loads(args.partitions.read_text())['subjects']['tune'])
    if len(subjects)!=25:
        raise ValueError('Expected fixed tune cohort')
    torch.set_num_threads(2)
    models={engine:CoverageFilter(args.base,args.checkpoint,dict(kind='head',head=str(args.head),engine=engine))
            for engine in ('packed','fused_fast')}
    data={name:([],[]) for name in models}
    for subject in subjects:
        for case,volume,transform in scenarios(args.source,subject):
            for name,model in models.items():
                row,boxes=model.predict(volume,transform)
                data[name][0].append({**case,**row})
                data[name][1].append(boxes)
        print('tune',subject,flush=True)
    del model,models;gc.collect();torch.cuda.empty_cache()
    result={}
    for name,(rows,boxes) in data.items():
        model=CoverageFilter(args.base,args.checkpoint,dict(kind='head',head=str(args.head),engine=name))
        times=[];peaks=[]
        for i,subject in enumerate(subjects):
            volume,_=load_volume(args.source/subject/'ct.nii.gz')
            torch.cuda.reset_peak_memory_stats()
            start=perf_counter();model.predict(volume);torch.cuda.synchronize();end=perf_counter()
            if i:
                times.append(1000*(end-start));peaks.append(torch.cuda.max_memory_allocated()/2**20)
        result[name]=dict(metrics=metrics(rows,boxes),p50_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)),
                          peak_mib=max(peaks),parameters=model.parameters)
        del model;gc.collect();torch.cuda.empty_cache()
        print(name,result[name],flush=True)
    a,b=result['packed']['metrics'],result['fused_fast']['metrics']
    admissible=(b['ap3d']['0.5']['mean']>=a['ap3d']['0.5']['mean']-.015 and
                b['ap3d']['0.75']['mean']>=a['ap3d']['0.75']['mean']-.015 and
                b['hu']['macro']>=a['hu']['macro']-.005 and b['coverage']['macro']>=a['coverage']['macro']-.01 and
                result['fused_fast']['peak_mib']<result['packed']['peak_mib'])
    report=dict(subjects=len(subjects),base_sha256=digest(args.base),checkpoint_sha256=digest(args.checkpoint),
                head_sha256=digest(args.head),partitions_sha256=digest(args.partitions),results=result,
                admissible=admissible,criteria='AP50/AP75 loss <= .015, HU <= .005, coverage <= .01, lower GPU peak')
    (args.output/'results.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
