"""Add mask-derived sequence features to cached training cases and new development CTs."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from prjiav.coverage_v2_projection import orthogonal_context
from prjiav.coverage_v3_features import FrozenSegCoverageFeatures,native_indices,profile_indices,interpolate_profile
from prjiav.coverage_v3_seg import mask_summary
from scripts.coverage_head_cache import axial_extents
from prjiav.cohort import ORGANS
import nibabel as nib
from scripts.coverage_v2_cache import digest,load_native,diverse_cuts,targets
from scripts.coverage_v3_seg_cache import save_npz


FEATURES=('visual','evidence','head','base_logits','positions','physical')


def clean_cuts(depth,subject,extents,training,seed=2039):
    if training:
        rng=np.random.default_rng([seed,int(subject[1:])])
        return [(a,b,'train') for a,b in diverse_cuts(depth,extents,rng)]
    rng=np.random.default_rng([2032,int(subject[1:])]);remove=int(depth*rng.choice([.25,.4]));a,b=(remove,depth) if rng.integers(2) else (0,depth-remove)
    cuts=[(0,depth,'standard'),(a,b,'standard'),(0,depth-int(depth*.55),'standard'),
          (max(1,int(depth*.15)),depth,'remove_first_15pct'),(0,depth-max(1,int(depth*.15)),'remove_last_15pct'),(int(depth*.60),depth,'remove_first_60pct')]
    return [(a,b,g) for a,b,g in cuts if a<b]


def extents_only(source,subject):
    image=nib.as_closest_canonical(nib.load(source/subject/'ct.nii.gz'));extents=[]
    for organ in ORGANS:
        mask=nib.as_closest_canonical(nib.load(source/subject/'segmentations'/f'{organ}.nii.gz'))
        if mask.shape!=image.shape or not np.allclose(mask.affine,image.affine):raise ValueError('Unaligned masks')
        extents.append(axial_extents(np.asarray(mask.dataobj)!=0))
    return image.shape,image.header.get_zooms()[:3],extents


def cached_seg_summaries(path,model):
    with np.load(path,allow_pickle=False) as data:
        indices=data['indices'];values=[]
        for start in range(0,len(indices),32):
            maps=tuple(torch.from_numpy(data[key][start:start+32]).to(model.device) for key in ('p3','p4','p5'))
            with torch.autocast(model.device.type,enabled=model.device.type=='cuda'):
                logits=model.mask(maps)
            values.append(mask_summary(logits).cpu().numpy().astype(np.float16))
    return indices,np.concatenate(values)


def interpolate_native(indices,summary,query):
    if len(indices)==1:return np.repeat(summary[:1],len(query),axis=0)
    right=np.searchsorted(indices,query).clip(1,len(indices)-1);left=right-1
    weight=(query-indices[left])/np.maximum(1,indices[right]-indices[left])
    return (summary[left]*(1-weight[:,None,None])+summary[right]*weight[:,None,None]).astype(summary.dtype)


def anatomy_targets(extents,spacing):
    volume=[];length=[]
    for mass,_,_ in extents:
        occupied=np.flatnonzero(mass)
        volume.append(np.log1p(mass.sum()*np.prod(spacing)/1000.) if len(occupied) else -1.)
        length.append(np.log1p((occupied[-1]-occupied[0]+1)*spacing[2]/100.) if len(occupied) else -1.)
    return np.asarray(volume,dtype=np.float32),np.asarray(length,dtype=np.float32)


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('local','partitions','old_cache','old_projection','base','checkpoint','mask','output'):p.add_argument(key,type=Path)
    p.add_argument('--resume',action='store_true');p.add_argument('--seg-cache',type=Path);p.add_argument('--exact-prefix',type=int,default=0);args=p.parse_args();args.output.mkdir(parents=True,exist_ok=args.resume)
    partition=json.loads(args.partitions.read_text());old=json.loads((args.old_cache/'metadata.json').read_text())
    old_groups={subject:group for group in ('train','tune') for subject in old[group]}
    metadata=dict(profile='14 native sampled planes including both axial endpoints; linear summary interpolation',train_approximation='Earlier cached train cases use interpolated predictions from precomputed native spatial slices when seg-cache is provided; all new tune and confirmation cases use exact requested planes',partitions_sha256=digest(args.partitions),old_cache_sha256=digest(args.old_cache/'metadata.json'),
        base_sha256=digest(args.base),checkpoint_sha256=digest(args.checkpoint),mask_sha256=digest(args.mask),seed=2047,torch=torch.__version__,gpu=torch.cuda.get_device_name())
    meta_path=args.output/'metadata.json'
    if meta_path.exists():
        previous=json.loads(meta_path.read_text())
        if {k:v for k,v in previous.items() if k not in ('runtime','profile','train_approximation')}!={k:v for k,v in metadata.items() if k not in ('profile','train_approximation')}:raise ValueError('Cache parameters changed')
        meta_path.write_text(json.dumps(metadata,indent=2))
    else:meta_path.write_text(json.dumps(metadata,indent=2))
    torch.set_num_threads(2);cv2.setNumThreads(1)
    model=FrozenSegCoverageFeatures(args.base,args.checkpoint,args.mask);runtime={}
    for group in ('train','tune'):
        directory=args.output/group;directory.mkdir(exist_ok=True);start_time=perf_counter();count=0;skips=0;approximate=0
        for i,entry in enumerate(partition[group]):
            subject=entry['subject'];path=directory/f'{subject}.npz'
            if path.exists():
                with np.load(path) as previous:
                    if 'skipped' in previous:skips+=1
                    else:
                        count+=len(previous['cover']);approximate+=len(previous['cover']) if 'approximate_segment' in previous and bool(previous['approximate_segment']) else 0
                continue
            old_group=old_groups.get(subject) if group=='train' else None
            cached=None
            if old_group:
                with np.load(args.old_cache/old_group/f'{subject}.npz',allow_pickle=False) as previous:
                    if 'skipped' in previous:save_npz(path,skipped=np.array(True));skips+=1;continue
                    cached={k:previous[k] for k in previous.files}
            use_approximation=cached is not None and args.seg_cache is not None and i>=args.exact_prefix
            if use_approximation:
                shape,spacing,extents=extents_only(args.local/entry['source'],subject);depth=shape[2];ct=None
            else:
                ct,spacing,extents=load_native(args.local/entry['source'],subject);shape=ct.shape;depth=shape[2]
            if group=='train' and not any(e[0].sum() for e in extents):save_npz(path,skipped=np.array(True));skips+=1;continue
            training_cuts=group=='train' and old_group!='tune'
            cuts=clean_cuts(depth,subject,extents,training_cuts,2039 if old_group else 2047)
            full_volume,full_length=anatomy_targets(extents,spacing);rows=[]
            if cached is not None:
                truth=[targets(extents,a,b,(shape[0],shape[1],b-a)) for a,b,_ in cuts]
                if not np.array_equal(cached['cover'],np.asarray([t['cover'] for t in truth])) or not np.array_equal(cached['group'],np.asarray([g for _,_,g in cuts])):
                    raise ValueError(f'Prior feature cache mismatch: {subject}')
                selected=[native_indices(a,b)[profile_indices(42)] for a,b,_ in cuts]
                data={k:cached[k] for k in (*FEATURES,'cover','fraction','occupancy','group','original')}
                if use_approximation:
                    native,summary=cached_seg_summaries(args.seg_cache/'train'/f'{subject}.npz',model)
                    data['segment']=np.stack([interpolate_profile(interpolate_native(native,summary,idx),42) for idx in selected])
                    data['approximate_segment']=np.array(True);approximate+=len(cuts)
                else:
                    union=np.unique(np.concatenate(selected));summary=model.native_summaries(ct,union)
                    data['segment']=np.stack([interpolate_profile(summary[np.searchsorted(union,idx)],42) for idx in selected])
                    data['approximate_segment']=np.array(False)
                data['projection']=np.load(args.old_projection/old_group/f'{subject}.npy',allow_pickle=False)
                data['full_volume']=np.broadcast_to(full_volume,(len(cuts),4));data['full_length']=np.broadcast_to(full_length,(len(cuts),4))
                save_npz(path,**data);count+=len(cuts)
            else:
                for a,b,g in cuts:
                    crop=ct[:,:,a:b];truth=targets(extents,a,b,crop.shape)
                    features,_,_=model.extract(crop,spacing,None,True,False)
                    values={k:v.detach().cpu().numpy().astype(np.float16 if k in ('visual','evidence','head','segment') else np.float32) for k,v in features.items()}
                    values.update(cover=np.asarray(truth['cover'],dtype=np.int8),fraction=np.asarray(truth['fraction'],dtype=np.float32),occupancy=truth['occupancy'],
                                  group=np.array(g),original=np.array(a==0 and b==depth),projection=orthogonal_context(crop),full_volume=full_volume,full_length=full_length)
                    rows.append(values)
                if rows:save_npz(path,**{k:np.stack([row[k] for row in rows]) for k in rows[0]});count+=len(rows)
                else:save_npz(path,skipped=np.array(True));skips+=1
            if (i+1)%25==0 or i+1==len(partition[group]):
                torch.cuda.empty_cache();print(group,i+1,'/',len(partition[group]),'cases',count,'skips',skips,flush=True)
        runtime[group]=dict(subjects=len(partition[group]),cases=count,skipped=skips,approximate_segment_cases=approximate,seconds=perf_counter()-start_time)
    metadata['runtime']=runtime;meta_path.write_text(json.dumps(metadata,indent=2))


if __name__=='__main__':main()
