"""Interleave all frozen coverage candidates to compare processing latency fairly."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import nibabel as nib
import numpy as np
import torch

from prjiav.coverage_runtime import CoverageFilter
from prjiav.infer import load_volume
from scripts.coverage_confirmation import frozen_check


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('source','base','checkpoint','protocol','output'):
        p.add_argument(key,type=Path)
    p.add_argument('--repeats',type=int,default=2)
    args=p.parse_args()
    if args.repeats<1:
        p.error('Positive repeat count required')
    protocol=json.loads(args.protocol.read_text())
    frozen_check(args,protocol)
    torch.set_num_threads(2)
    subjects=sorted(json.loads((args.source/'manifest.json').read_text())['subjects'])
    names=[c['name'] for c in protocol['candidates']]
    models={c['name']:CoverageFilter(args.base,args.checkpoint,c) for c in protocol['candidates']}
    rng=np.random.default_rng(2038)
    times={name:[] for name in names}
    for i,subject in enumerate(subjects):
        volume,affine=load_volume(args.source/subject/'ct.nii.gz')
        spacing=nib.affines.voxel_sizes(affine)
        for repeat in range(args.repeats):
            for name in rng.permutation(names):
                torch.cuda.synchronize()
                start=perf_counter();models[name].predict(volume,spacing=spacing);torch.cuda.synchronize()
                if i:
                    times[name].append((perf_counter()-start)*1000)
        if (i+1)%10==0:
            print('latency',i+1,'/',len(subjects),flush=True)
    reference=np.asarray(times[names[0]])
    summary={name:dict(p50_ms=float(np.median(t)),p95_ms=float(np.percentile(t,95)),
                       paired_median_delta_ms=float(np.median(np.asarray(t)-reference)),samples=len(t))
             for name,t in times.items()}
    result=dict(subjects=len(subjects),warmup_subjects=1,repeats=args.repeats,seed=2038,
                scope='Models co-resident, input CT loaded once, randomized order per repeat; processing only; GPU sync before/after. Peak VRAM from isolated confirmation measurement.',
                results=summary)
    with args.output.open('x',encoding='utf-8') as file:
        json.dump(result,file,indent=2)
    print(summary,flush=True)


if __name__=='__main__':
    main()
