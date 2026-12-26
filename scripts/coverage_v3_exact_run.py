"""Run the frozen mask decoder on exact cached native planes, no label input."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from prjiav.coverage_v3_features import FrozenSegCoverageFeatures,interpolate_profile
from prjiav.coverage_v3_seg import mask_summary
from scripts.coverage_v2_cache import digest


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('input','base','checkpoint','mask','output'):p.add_argument(key,type=Path)
    p.add_argument('--batch',type=int,default=48);args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2);model=FrozenSegCoverageFeatures(args.base,args.checkpoint,args.mask);start=perf_counter();paths=sorted(args.input.glob('*.npz'));count=0
    for i,path in enumerate(paths):
        with np.load(path,allow_pickle=False) as data:gray=data['gray'];lookup=data['lookup']
        summaries=[]
        for offset in range(0,len(gray),args.batch):
            images=gray[offset:offset+args.batch];length=len(images)
            if length<args.batch:images=np.concatenate((images,np.repeat(images[-1:],args.batch-length,axis=0)))
            x=torch.from_numpy(images).cuda().reshape(-1,1,320,320).float().expand(-1,3,-1,-1)/255.
            model.tap.reset()
            with torch.autocast('cuda'):
                model.model.detector(x);logits=model.mask(model.tap.ordered(False))
            summaries.append(mask_summary(logits)[:length].cpu().numpy().astype(np.float16))
        summary=np.concatenate(summaries);profiles=np.stack([interpolate_profile(summary[ids],42) for ids in lookup])
        np.save(args.output/f'{path.stem}.npy',profiles,allow_pickle=False);count+=len(profiles)
        if (i+1)%50==0:print('exact masks',i+1,'/',len(paths),'cases',count,flush=True)
    (args.output/'metadata.json').write_text(json.dumps(dict(input_sha256=digest(args.input/'metadata.json'),mask_sha256=digest(args.mask),subjects=len(paths),cases=count,seconds=perf_counter()-start),indent=2))


if __name__=='__main__':main()
