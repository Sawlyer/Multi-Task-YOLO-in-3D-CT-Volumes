"""Evaluate projection finalists and grouped probability calibration on development only."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from prjiav.coverage_v2 import AxialCoverageV2,combine_fraction
from prjiav.coverage_v2_projection import ProjectionCoverage
from scripts.calibrate_coverage_v2 import calibrate
from scripts.coverage_v2_cache import digest
from scripts.train_coverage_v2 import load_cache,coverage_metrics,rank
from scripts.train_coverage_v2_projection import axial_logits,projection_arrays


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('cache','projection_cache','parent','training','origin','output'):p.add_argument(key,type=Path)
    args=p.parse_args();torch.set_num_threads(2);device=torch.device('cuda')
    data,groups,subjects=load_cache(args.cache/'tune',device);maps=projection_arrays(args.projection_cache,args.cache,'tune',device)
    parent_state=torch.load(args.parent,map_location='cpu',weights_only=True);parent=AxialCoverageV2(**parent_state['architecture']).cuda().eval();parent.load_state_dict(parent_state['model'])
    parent_logits=axial_logits(parent,parent_state,data);parent_params=sum(p.numel() for p in parent.parameters())
    labels=data['cover'].cpu().numpy();base=data['base_logits'].float().softmax(-1).cpu().numpy();evidence=data['evidence'].float().cpu().numpy()
    origin=np.load(args.origin/'tune-probabilities.npy');report=json.loads((args.training/'results.json').read_text());candidates=[]
    for arm in report['arms']:
        for suffix in ('','-standard'):
            name=arm+suffix;path=args.training/f'{name}.pt';state=torch.load(path,map_location='cpu',weights_only=True)
            if state['parent_sha256']!=digest(args.parent):raise ValueError('Projection parent mismatch')
            model=ProjectionCoverage(state['width']).cuda().eval();model.load_state_dict(state['model']);pred=[]
            for inds in torch.arange(len(labels),device=device).split(128):
                with torch.autocast('cuda'):
                    logits,fraction,_=model(maps[inds],data['head'][inds],data['physical'][inds],parent_logits[inds])
                pred.append(combine_fraction(logits,fraction,state['fraction_weight']).float().softmax(-1).cpu().numpy())
            probability=np.concatenate(pred);result=calibrate(probability,base,evidence,origin,labels,groups,subjects)
            settings=result['calibration'];row=dict(name=name,kind='projection',heads=[str(args.parent)],head_sha256=[digest(args.parent)],weights=[1.],
                projection=str(path),projection_sha256=digest(path),parameters=parent_params+sum(p.numel() for p in model.parameters()),endpoints=parent_state['architecture']['endpoints'],
                calibration=settings,calibration_evidence=result,metrics=result['full'],rank=rank(result['full']))
            if settings['origin_alpha']:
                origin_path=args.origin/'origin.joblib';row.update(origin=str(origin_path),origin_sha256=digest(origin_path))
            candidates.append(row)
            print(name,'raw',result['baseline']['standard']['macro'],'oof',result['oof']['standard']['macro'],'final',result['full']['standard']['macro'],result['full']['stress']['macro'],flush=True)
    selected=max(candidates,key=lambda r:(r['metrics']['standard']['macro'],r['rank']))
    with args.output.open('x') as file:json.dump(dict(candidates=candidates,selected=selected,training_sha256=digest(args.training/'results.json')),file,indent=2)


if __name__=='__main__':main()
