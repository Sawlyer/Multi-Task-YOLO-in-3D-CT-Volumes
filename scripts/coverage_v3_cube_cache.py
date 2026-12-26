"""Cache exact crop volumes and spatial masks for a compact 3D branch."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from prjiav.coverage_v3_cube import native_ct_planes,depth_resize,CUBE,MASK
from scripts.coverage_v3_seg_cache import native,save_npz
from scripts.coverage_v3_feature_cache import clean_cuts
from scripts.coverage_v3_sides import labels
from scripts.coverage_v2_cache import digest


def mask_planes(masks):
    result=[]
    for mask in masks:
        result.append(np.stack([cv2.resize(np.ascontiguousarray(mask[:,:,z],dtype=np.float32),(MASK,MASK),interpolation=cv2.INTER_AREA) for z in range(mask.shape[2])]))
    return np.stack(result,axis=1)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('local','partitions','old_cache','features','output'):p.add_argument(key,type=Path)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False);cv2.setNumThreads(1)
    part=json.loads(args.partitions.read_text());old=json.loads((args.old_cache/'metadata.json').read_text());old_groups={s:g for g in ('train','tune') for s in old[g]}
    report=dict(partitions_sha256=digest(args.partitions),features_sha256=digest(args.features/'metadata.json'),cube=CUBE,mask=MASK,groups={})
    for group in ('train','tune'):
        directory=args.output/group;directory.mkdir();start=perf_counter();count=0
        for i,entry in enumerate(part[group]):
            subject=entry['subject'];path=args.features/group/f'{subject}.npz'
            with np.load(path,allow_pickle=False) as data:
                if 'skipped' in data:continue
                expected=data['cover'];expected_group=data['group']
            ct,masks,_=native(subject,args.local/entry['source']);mass=[m.sum((0,1)) for m in masks];old_group=old_groups.get(subject) if group=='train' else None
            cuts=clean_cuts(ct.shape[2],subject,[(m,None,None) for m in mass],group=='train' and old_group!='tune',2039 if old_group else 2047)
            if not np.array_equal(expected,np.asarray([labels(mass,a,b)[0] for a,b,_ in cuts])) or not np.array_equal(expected_group,np.asarray([g for _,_,g in cuts])):raise ValueError('Cube labels misaligned')
            image=native_ct_planes(ct);native_masks=mask_planes(masks);cubes=[];targets=[]
            for a,b,_ in cuts:
                cubes.append(np.rint(depth_resize(image,a,b,CUBE)).astype(np.int16))
                values=depth_resize(native_masks,a,b,MASK).transpose(1,0,2,3)
                targets.append(np.rint(np.clip(values,0,1)*255).astype(np.uint8))
            save_npz(directory/f'{subject}.npz',cube=np.stack(cubes),mask=np.stack(targets));count+=len(cubes)
            if (i+1)%25==0:print(group,i+1,'/',len(part[group]),count,flush=True)
        report['groups'][group]=dict(cases=count,seconds=perf_counter()-start)
        (args.output/'metadata.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':main()
