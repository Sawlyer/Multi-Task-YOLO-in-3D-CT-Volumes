"""Cache frozen spatial YOLO features and source mask slices on development only."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import nibabel as nib
import numpy as np
import torch

from prjiav.cohort import ORGANS
from prjiav.coverage_v3_seg import SpatialTap
from scripts.coverage_v2_cache import digest
from scripts.research_speed import fast_sampled_input,load_model


def sample_planes(masses,depth,subject):
    rng=np.random.default_rng([2045,int(subject[1:])]);indices=set(np.linspace(0,depth-1,min(depth,20)).round().astype(int).tolist())
    indices.update([0,depth-1,min(1,depth-1),max(0,depth-2)])
    for mass in masses:
        present=np.flatnonzero(mass)
        if not len(present):continue
        lo,hi=int(present[0]),int(present[-1])
        indices.update([lo,hi,(lo+hi)//2,max(0,lo-1),min(depth-1,lo+1),max(0,hi-1),min(depth-1,hi+1)])
        indices.update(rng.choice(present,min(2,len(present)),replace=False).tolist())
    return np.asarray(sorted(indices),dtype=int)


def native(subject,source):
    folder=source/subject;image=nib.as_closest_canonical(nib.load(folder/'ct.nii.gz'));ct=image.get_fdata(dtype=np.float32)
    masks=[]
    for organ in ORGANS:
        mask=nib.as_closest_canonical(nib.load(folder/'segmentations'/f'{organ}.nii.gz'))
        if mask.shape!=ct.shape or not np.allclose(mask.affine,image.affine):raise ValueError('Unaligned CT and mask')
        masks.append(np.asarray(mask.dataobj)!=0)
    return ct,masks,image.header.get_zooms()[:3]


def save_npz(path,**values):
    temporary=path.with_suffix('.tmp')
    with temporary.open('wb') as file:np.savez(file,**values)
    temporary.replace(path)


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('local','partitions','base','checkpoint','output'):p.add_argument(key,type=Path)
    p.add_argument('--resume',action='store_true');args=p.parse_args();args.output.mkdir(parents=True,exist_ok=args.resume)
    partition=json.loads(args.partitions.read_text());meta=dict(partitions_sha256=digest(args.partitions),base_sha256=digest(args.base),
        checkpoint_sha256=digest(args.checkpoint),seed=2045,compression=[32,24,16],mask_size=40,torch=torch.__version__,gpu=torch.cuda.get_device_name())
    meta_path=args.output/'metadata.json'
    if meta_path.exists():
        prior=json.loads(meta_path.read_text())
        if {k:v for k,v in prior.items() if k!='runtime'}!=meta:raise ValueError('Cache settings changed')
    else:meta_path.write_text(json.dumps(meta,indent=2))
    torch.set_num_threads(2);cv2.setNumThreads(1)
    state=torch.load(args.checkpoint,map_location='cpu',weights_only=True);model=load_model(args.base,state,'packed',torch.device('cuda'))
    tap=SpatialTap(model.detector);report={}
    for group in ('train','tune'):
        directory=args.output/group;directory.mkdir(exist_ok=True);start=perf_counter();count=0;skips=0
        for i,entry in enumerate(partition[group]):
            subject=entry['subject'];path=directory/f'{subject}.npz'
            if path.exists():
                with np.load(path) as old:
                    if 'skipped' in old:skips+=1
                    else:count+=len(old['mask'])
                continue
            ct,masks,_=native(subject,args.local/entry['source']);masses=[m.sum((0,1)) for m in masks];known=np.asarray([bool(m.sum()) for m in masses])
            if not known.any():save_npz(path,skipped=np.array(True));skips+=1;continue
            indices=sample_planes(masses,ct.shape[2],subject)
            gray,_=fast_sampled_input(ct[:,:,indices],320,len(indices));x=torch.from_numpy(gray).cuda().reshape(-1,1,320,320).float().expand(-1,3,-1,-1)/255.
            tap.reset()
            with torch.autocast('cuda'):model.detector(x)
            maps=tap.ordered(False)
            mask=np.stack([[cv2.resize(np.ascontiguousarray(m[::-1,::-1,z],dtype=np.float32),(40,40),interpolation=cv2.INTER_AREA) for m in masks] for z in indices]).astype(np.float16)
            save_npz(path,p3=maps[0].cpu().numpy(),p4=maps[1].cpu().numpy(),p5=maps[2].cpu().numpy(),mask=mask,known=np.broadcast_to(known,(len(indices),4)),indices=indices)
            count+=len(indices)
            if (i+1)%25==0 or i+1==len(partition[group]):print(group,i+1,'/',len(partition[group]),'planes',count,'skips',skips,flush=True)
        report[group]=dict(subjects=len(partition[group]),planes=count,skipped=skips,seconds=perf_counter()-start)
    meta['runtime']=report;meta_path.write_text(json.dumps(meta,indent=2))


if __name__=='__main__':main()
