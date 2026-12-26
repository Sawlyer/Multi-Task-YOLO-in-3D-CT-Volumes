"""Generate missing-mass labels for both axial faces from development masks only."""
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from prjiav.cohort import ORGANS
from scripts.coverage_v3_feature_cache import clean_cuts
from scripts.coverage_v2_cache import digest


def masses(source,subject):
    folder=source/subject;image=nib.as_closest_canonical(nib.load(folder/'ct.nii.gz'));result=[]
    for organ in ORGANS:
        mask=nib.as_closest_canonical(nib.load(folder/'segmentations'/f'{organ}.nii.gz'))
        if mask.shape!=image.shape or not np.allclose(mask.affine,image.affine):raise ValueError('Unaligned mask')
        result.append(np.count_nonzero(np.asarray(mask.dataobj),axis=(0,1)))
    return result,image.shape[2]


def labels(mass,start,stop):
    coverage=[];sides=[]
    for m in mass:
        total=m.sum();kept=m[start:stop].sum()
        coverage.append(-1 if not total else 2 if not kept else 0 if kept==total else 1)
        sides.append([-1,-1] if not total else [int(m[:start].sum()>0),int(m[stop:].sum()>0)])
    return coverage,sides


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('local','partitions','old_cache','features','output'):p.add_argument(key,type=Path)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    part=json.loads(args.partitions.read_text());old=json.loads((args.old_cache/'metadata.json').read_text());old_groups={s:g for g in ('train','tune') for s in old[g]}
    counts={}
    for group in ('train','tune'):
        directory=args.output/group;directory.mkdir();count=0
        for i,entry in enumerate(part[group]):
            subject=entry['subject'];path=args.features/group/f'{subject}.npz'
            with np.load(path,allow_pickle=False) as data:
                if 'skipped' in data:continue
                expected=data['cover'];expected_group=data['group']
            mass,depth=masses(args.local/entry['source'],subject);old_group=old_groups.get(subject) if group=='train' else None
            cuts=clean_cuts(depth,subject,[(m,None,None) for m in mass],group=='train' and old_group!='tune',2039 if old_group else 2047)
            truth=[labels(mass,a,b) for a,b,_ in cuts]
            if not np.array_equal(expected,np.asarray([x[0] for x in truth])) or not np.array_equal(expected_group,np.asarray([g for _,_,g in cuts])):
                raise ValueError(f'Face labels misaligned: {subject}')
            np.save(directory/f'{subject}.npy',np.asarray([x[1] for x in truth],dtype=np.int8),allow_pickle=False);count+=len(truth)
            if (i+1)%50==0:print(group,i+1,'/',len(part[group]),flush=True)
        counts[group]=count
    (args.output/'metadata.json').write_text(json.dumps(dict(partitions_sha256=digest(args.partitions),features_sha256=digest(args.features/'metadata.json'),cases=counts),indent=2))


if __name__=='__main__':main()
