"""Cache diverse native truncations and frozen detector features for coverage v2."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import nibabel as nib
import numpy as np
import torch

from prjiav.cohort import ORGANS
from prjiav.corruptions import perturb_intensity
from prjiav.coverage_v2 import FrozenCoverageFeatures
from scripts.coverage_head_cache import axial_extents,crop_targets
from scripts.shared_filter_heads import transformations


COUNT=40


def digest(path):
    with Path(path).open('rb') as file:
        return hashlib.file_digest(file,'sha256').hexdigest()


def diverse_cuts(depth,extents,rng):
    cuts=[(0,depth)]
    for fraction in (.15,.25,.4,.55,.60):
        remove=max(1,int(depth*fraction))
        cuts.append((remove,depth) if rng.integers(2) else (0,depth-remove))
    cuts.append((max(1,int(depth*.15)),depth))
    cuts.append((0,depth-max(1,int(depth*.15))))
    cuts.append((int(depth*rng.uniform(.08,.25)),depth-int(depth*rng.uniform(.08,.25))))
    known=[e[0] for e in extents if np.count_nonzero(e[0])>1]
    for j in rng.permutation(len(known))[:3]:
        mass=known[j];fraction=float(rng.choice([.03,.12,.35,.65,.88,.97]))
        boundary=int(np.searchsorted(mass.cumsum(),mass.sum()*fraction))
        start,stop=(boundary,depth) if rng.integers(2) else (0,boundary+1)
        if stop-start<max(2,depth//4):
            start,stop=(0,boundary+1) if start else (boundary,depth)
        if 0<mass[start:stop].sum()<mass.sum():
            cuts.append((start,stop))
    return list(dict.fromkeys((a,b) for a,b in cuts if 0<=a<b<=depth))


def load_native(source,subject):
    folder=source/subject
    image=nib.as_closest_canonical(nib.load(folder/'ct.nii.gz'))
    ct=image.get_fdata(dtype=np.float32)
    extents=[]
    for organ in ORGANS:
        mask=nib.as_closest_canonical(nib.load(folder/'segmentations'/f'{organ}.nii.gz'))
        if mask.shape!=ct.shape or not np.allclose(mask.affine,image.affine):
            raise ValueError(f'Unaligned mask for {subject}')
        extents.append(axial_extents(np.asarray(mask.dataobj)!=0))
    return ct,image.header.get_zooms()[:3],extents


def targets(extents,start,stop,shape):
    cover,present,boxes=crop_targets(extents,start,stop,shape)
    indices=np.floor((np.arange(COUNT)+.5)*shape[2]/COUNT).astype(int).clip(0,shape[2]-1)
    indices=np.r_[0,indices,shape[2]-1]+start
    fraction=[];occupancy=[];source_axial_interior=[]
    for mass,_,_ in extents:
        total=int(mass.sum());kept=int(mass[start:stop].sum())
        fraction.append(kept/total if total else -1.)
        source_axial_interior.append(bool(total and mass[0]==0 and mass[-1]==0))
        occupancy.append((mass[indices]>0).astype(np.int8) if total else np.full(len(indices),-1,dtype=np.int8))
    return dict(cover=cover,present=present,boxes=boxes,fraction=fraction,occupancy=np.stack(occupancy),source_axial_interior=source_axial_interior)


def scenarios(source,subject,training=False):
    ct,spacing,extents=load_native(source,subject);depth=ct.shape[2]
    if training:
        if not any(e[0].sum() for e in extents):
            return
        rng=np.random.default_rng([2039,int(subject[1:])])
        variants=[(a,b,0,{},'train') for a,b in diverse_cuts(depth,extents,rng)]
    else:
        rng=np.random.default_rng([2032,int(subject[1:])])
        remove=int(depth*rng.choice([.25,.4]));cut=(remove,depth) if rng.integers(2) else (0,depth-remove)
        variants=[(0,depth,0,{},'standard'),(*cut,0,{},'standard'),(0,depth-int(depth*.55),0,{},'standard')]
        variants.extend((0,depth,i+1,p,'standard') for i,p in enumerate(transformations(rng,False)))
        variants.extend([(max(1,int(depth*.15)),depth,0,{},'remove_first_15pct'),
                         (0,depth-max(1,int(depth*.15)),0,{},'remove_last_15pct'),
                         (int(depth*.60),depth,0,{},'remove_first_60pct')])
    for start,stop,quality,corruption,group in variants:
        if stop<=start:continue
        crop=ct[:,:,start:stop]
        truth=targets(extents,start,stop,crop.shape)
        transform=(lambda v:perturb_intensity(v,**corruption)) if corruption else None
        case=dict(subject=subject,original=start==0 and stop==depth and quality==0,quality=quality,group=group,**truth)
        yield case,crop,spacing,transform


def save_case_cache(path,rows):
    if not rows:
        with path.open('wb') as f:np.savez(f,skipped=np.array(True))
        return
    arrays={k:np.stack([r[k] for r in rows]) for k in rows[0]}
    temporary=path.with_suffix('.tmp')
    with temporary.open('wb') as file:np.savez(file,**arrays)
    temporary.replace(path)


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('source','prior_source','prior_partitions','base','checkpoint','output'):
        p.add_argument(key,type=Path)
    p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    new=json.loads((args.source/'manifest.json').read_text())['subjects']
    prior=json.loads(args.prior_partitions.read_text())['subjects']
    train=[(args.source,s) for s,v in new.items() if v['partition']=='train']+[(args.prior_source,s) for s in prior['train']]
    tune=[(args.source,s) for s,v in new.items() if v['partition']=='val']
    if set(s for _,s in train)&set(s for _,s in tune):
        raise ValueError('Development partition intersection')
    metadata=dict(development_sha256=digest(args.source/'manifest.json'),prior_partitions_sha256=digest(args.prior_partitions),
                  base_sha256=digest(args.base),checkpoint_sha256=digest(args.checkpoint),seed=2039,count=40,endpoints=2,
                  train=[s for _,s in train],tune=[s for _,s in tune],torch=torch.__version__,gpu=torch.cuda.get_device_name())
    args.output.mkdir(parents=True,exist_ok=args.resume)
    meta_path=args.output/'metadata.json'
    if meta_path.exists():
        previous=json.loads(meta_path.read_text())
        if {k:v for k,v in previous.items() if k!='runtime'}!=metadata:raise ValueError('Cache settings changed')
    else:
        meta_path.write_text(json.dumps(metadata,indent=2))
    torch.set_num_threads(2);torch.manual_seed(2039)
    model=FrozenCoverageFeatures(args.base,args.checkpoint)
    runtime={}
    for group,entries in [('train',train),('tune',tune)]:
        directory=args.output/group;directory.mkdir(exist_ok=True)
        start=perf_counter();count=0;skips=0
        for i,(source,subject) in enumerate(entries):
            path=directory/f'{subject}.npz'
            if path.exists():
                with np.load(path) as old:
                    if 'skipped' in old:skips+=1
                    else:count+=len(old['cover'])
                continue
            rows=[]
            for case,volume,spacing,transform in scenarios(source,subject,group=='train'):
                # Coverage-only cache does not need corrupted HU cases in development.
                if case['quality']!=0:continue
                features,_,_=model.extract(volume,spacing,transform,True,False)
                data={k:v.detach().cpu().numpy().astype(np.float16 if k in ('visual','evidence','head') else np.float32) for k,v in features.items()}
                data.update(cover=np.asarray(case['cover'],dtype=np.int8),fraction=np.asarray(case['fraction'],dtype=np.float32),
                            occupancy=case['occupancy'],group=np.array(case['group']),original=np.array(case['original']))
                rows.append(data)
            save_case_cache(path,rows);count+=len(rows);skips+=not rows
            if (i+1)%10==0 or i+1==len(entries):print(group,i+1,'/',len(entries),'cases',count,'skips',skips,flush=True)
        runtime[group]=dict(seconds=perf_counter()-start,subjects=len(entries),cases=count,skipped_subjects=skips)
    metadata['runtime']=runtime;meta_path.write_text(json.dumps(metadata,indent=2))


if __name__=='__main__':
    main()
