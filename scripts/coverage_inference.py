"""Run a frozen coverage-only candidate on a native NIfTI or classic DICOM CT."""
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from prjiav.annotations import physical_box
from prjiav.cohort import ORGANS
from prjiav.coverage_runtime import CoverageFilter
from prjiav.hu_reference import CLASSES
from prjiav.infer import load_volume
from prjiav.research_policy import softmax
from scripts.coverage_confirmation import digest


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('source','base','checkpoint','protocol'):
        p.add_argument(key,type=Path)
    p.add_argument('--candidate', default='distill40')
    p.add_argument('--head', type=Path, help='Override relocated head checkpoint path')
    p.add_argument('--geometry', type=Path, help='Override relocated geometry bundle path')
    args=p.parse_args()
    protocol=json.loads(args.protocol.read_text())
    candidate=next((dict(c) for c in protocol['candidates'] if c['name']==args.candidate),None)
    if candidate is None:
        p.error('Unknown frozen candidate')
    if digest(args.base)!=protocol['base_sha256'] or digest(args.checkpoint)!=protocol['checkpoint_sha256']:
        p.error('Base or joint checkpoint mismatch')
    for key in ('head','geometry'):
        override=getattr(args,key)
        if override is not None:
            if key not in candidate:
                p.error(f'{key} is not used by the selected candidate')
            candidate[key]=str(override)
        if key in candidate and digest(candidate[key])!=candidate[key+'_sha256']:
            p.error(f'{key} digest mismatch')
    if not torch.cuda.is_available():
        p.error('CUDA is required by this validated runtime')
    torch.set_num_threads(2)
    model=CoverageFilter(args.base,args.checkpoint,candidate)
    volume,affine=load_volume(args.source)
    row,boxes=model.predict(volume,spacing=nib.affines.voxel_sizes(affine))
    labels=('covered_proxy','partially_cropped','cropped_outside')
    organs={}
    for i,organ in enumerate(ORGANS):
        box=boxes[i]
        label=labels[row['coverage_prediction'][i]]
        bounds=np.asarray(box['box']).reshape(2,3)*volume.shape if box else None
        physical=physical_box(bounds,affine) if bounds is not None else None
        organs[organ]=dict(box_ras_mm=physical,box_after_coverage_gate=None if label==labels[2] else physical,
                           coverage_proxy=label if box or label==labels[2] else 'indeterminate',
                           coverage_scores=dict(zip(labels,softmax(row['coverage_logits'][i]).tolist())),
                           score=box['score'] if box else None)
    print(json.dumps(dict(candidate=args.candidate,organs=organs,
                          quality_scores=dict(zip(CLASSES,softmax(row['hu_logits']).tolist()))),indent=2))


if __name__=='__main__':
    main()
