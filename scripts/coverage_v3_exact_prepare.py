"""Prepare exact native-plane patches for the interpolated training profiles."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from prjiav.coverage_v3_features import native_indices,profile_indices
from scripts.coverage_v2_cache import load_native,digest,targets
from scripts.coverage_v3_feature_cache import clean_cuts
from scripts.coverage_v3_seg_cache import save_npz
from scripts.research_speed import fast_sampled_input


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('local','partitions','old_cache','features','output'):p.add_argument(key,type=Path)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False);cv2.setNumThreads(1)
    part=json.loads(args.partitions.read_text());old=json.loads((args.old_cache/'metadata.json').read_text());old_groups={s:g for g in ('train','tune') for s in old[g]}
    count=0;planes=0;start=perf_counter()
    for i,entry in enumerate(part['train']):
        subject=entry['subject'];path=args.features/'train'/f'{subject}.npz'
        with np.load(path,allow_pickle=False) as data:
            if 'approximate_segment' not in data or not bool(data['approximate_segment']):continue
            expected=data['cover'];expected_group=data['group']
        ct,spacing,extents=load_native(args.local/entry['source'],subject);old_group=old_groups[subject]
        cuts=clean_cuts(ct.shape[2],subject,extents,old_group!='tune',2039)
        truth=[targets(extents,a,b,(ct.shape[0],ct.shape[1],b-a)) for a,b,_ in cuts]
        if not np.array_equal(expected,np.asarray([x['cover'] for x in truth])) or not np.array_equal(expected_group,np.asarray([g for _,_,g in cuts])):raise ValueError('Profile refinement mismatch')
        selected=[native_indices(a,b)[profile_indices(42)] for a,b,_ in cuts];union=np.unique(np.concatenate(selected))
        gray,_=fast_sampled_input(ct[:,:,union],320,len(union));lookup=np.stack([np.searchsorted(union,ids) for ids in selected]).astype(np.int16)
        save_npz(args.output/f'{subject}.npz',gray=gray,lookup=lookup);count+=1;planes+=len(gray)
        if (i+1)%50==0:print('exact prepare',i+1,'/',len(part['train']),count,planes,flush=True)
    (args.output/'metadata.json').write_text(json.dumps(dict(features_sha256=digest(args.features/'metadata.json'),subjects=count,planes=planes,seconds=perf_counter()-start),indent=2))


if __name__=='__main__':main()
