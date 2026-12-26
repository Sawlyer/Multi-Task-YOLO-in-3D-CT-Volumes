"""Apply a frozen coverage-v2 candidate to NIfTI or classic DICOM CT."""
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from prjiav.annotations import physical_box
from prjiav.cohort import ORGANS
from prjiav.hu_reference import CLASSES
from prjiav.infer import load_volume
from prjiav.research_policy import softmax
from scripts.confirm_coverage_v2 import make_model
from scripts.coverage_v2_cache import digest


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('source','base','checkpoint','protocol'):p.add_argument(key,type=Path)
    p.add_argument('--candidate',default='projection_global')
    p.add_argument('--artifact-root',type=Path,help='Relocated coverage-v2 root, if checkpoint paths moved')
    args=p.parse_args();protocol=json.loads(args.protocol.read_text())
    if digest(args.base)!=protocol['base_sha256'] or digest(args.checkpoint)!=protocol['checkpoint_sha256']:
        p.error('Base or joint checkpoint mismatch')
    candidate=next((dict(c) for c in protocol['candidates'] if c['name']==args.candidate),None)
    if candidate is None:p.error('Unknown frozen candidate')
    def relocate(path):
        path=Path(str(path).replace('\\','/'))
        if args.artifact_root is None:return path
        parts=path.parts
        if 'coverage-v2' not in parts:raise ValueError('Artifact outside coverage-v2 root')
        return args.artifact_root.joinpath(*parts[parts.index('coverage-v2')+1:])
    candidate['heads']=[str(relocate(path)) for path in candidate.get('heads',[])]
    if len(candidate['heads'])!=len(candidate.get('head_sha256',[])):p.error('Head manifest length mismatch')
    for path,sha in zip(candidate['heads'],candidate.get('head_sha256',[])):
        if digest(path)!=sha:p.error('Axial checkpoint mismatch')
    for name in ('tree','origin','projection'):
        if name in candidate:
            candidate[name]=str(relocate(candidate[name]))
            if digest(candidate[name])!=candidate[name+'_sha256']:p.error(f'{name} checksum mismatch')
    if not torch.cuda.is_available():p.error('CUDA is required by validated runtime')
    torch.set_num_threads(2)
    model=make_model(args.base,args.checkpoint,candidate)
    volume,affine=load_volume(args.source);row,boxes=model.predict(volume,spacing=nib.affines.voxel_sizes(affine))
    labels=('covered_proxy','partially_cropped','cropped_outside')
    organs={}
    for i,organ in enumerate(ORGANS):
        label=labels[row['coverage_prediction'][i]];box=boxes[i]
        bounds=np.asarray(box['box']).reshape(2,3)*volume.shape if box else None
        physical=physical_box(bounds,affine) if bounds is not None else None
        organs[organ]=dict(box_ras_mm=physical,box_after_coverage_gate=None if label==labels[2] else physical,
                           coverage_proxy=label if box or label==labels[2] else 'indeterminate',
                           coverage_scores=dict(zip(labels,softmax(row['coverage_logits'][i]).tolist())),score=box['score'] if box else None)
    print(json.dumps(dict(candidate=args.candidate,organs=organs,quality_scores=dict(zip(CLASSES,softmax(row['hu_logits']).tolist()))),indent=2))


if __name__=='__main__':main()
