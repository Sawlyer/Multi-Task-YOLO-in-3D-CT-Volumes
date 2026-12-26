"""Probe a frozen dense coverage fallback on the new tuning subjects only."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from prjiav.coverage_v3_dense import DenseEvidence
from scripts.coverage_v2_cache import scenarios,digest


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('local','partitions','checkpoint','output'):p.add_argument(key,type=Path)
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu');args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(6 if args.device=='cpu' else 2);model=DenseEvidence(args.checkpoint,args.device)
    partition=json.loads(args.partitions.read_text());evidence=[];rows=[];times=[]
    for i,entry in enumerate(sorted(partition['tune'],key=lambda x:x['subject'])):
        for case,volume,spacing,transform in scenarios(args.local/entry['source'],entry['subject']):
            if case['quality']!=0:continue
            start=perf_counter();feature=model.predict(volume,transform)
            if args.device=='cuda':torch.cuda.synchronize()
            times.append((perf_counter()-start)*1000);evidence.append(feature);rows.append({k:case[k] for k in ('subject','group','cover','original')})
        if (i+1)%10==0:print('dense tune',i+1,'/',len(partition['tune']),flush=True)
    np.save(args.output/'evidence.npy',np.stack(evidence));(args.output/'cases.json').write_text(json.dumps(rows))
    report=dict(checkpoint_sha256=digest(args.checkpoint),partitions_sha256=digest(args.partitions),device=args.device,subjects=len(partition['tune']),cases=len(rows),seconds_per_case=float(np.median(times)/1000),parameters=sum(p.numel() for p in model.model.parameters()))
    (args.output/'metadata.json').write_text(json.dumps(report,indent=2));print(report,flush=True)


if __name__=='__main__':main()
