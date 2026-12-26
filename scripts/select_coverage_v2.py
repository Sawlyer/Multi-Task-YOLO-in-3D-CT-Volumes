"""Select tradeoff candidates exclusively on the new development validation cache."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from prjiav.coverage_v2 import AxialCoverageV2,combine_fraction
from scripts.coverage_v2_cache import digest
from scripts.train_coverage_v2 import FEATURES,load_cache,coverage_metrics,rank


@torch.inference_mode()
def probabilities(path,data):
    state=torch.load(path,map_location='cpu',weights_only=True)
    model=AxialCoverageV2(**state['architecture']).cuda().eval();model.load_state_dict(state['model'])
    outputs=[]
    for inds in torch.arange(len(data['cover']),device='cuda').split(128):
        features={k:data[k][inds] for k in FEATURES}
        with torch.autocast('cuda'):
            logits,fraction,_=model(features)
        outputs.append(combine_fraction(logits,fraction,state.get('fraction_weight',0.)).float().softmax(-1).cpu().numpy())
    return np.concatenate(outputs),state['architecture'],sum(p.numel() for p in model.parameters())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('cache','training','output'):p.add_argument(k,type=Path)
    args=p.parse_args();torch.set_num_threads(2)
    report=json.loads((args.training/'results.json').read_text())
    data,groups,_=load_cache(args.cache/'tune',torch.device('cuda'))
    labels=data['cover'].cpu().numpy()
    candidates=[];predictions={}
    for arm,entry in report['arms'].items():
        for suffix in ('','-standard'):
            name=arm+suffix;path=args.training/f'{name}.pt'
            prediction,architecture,parameters=probabilities(path,data)
            predictions[name]=prediction
            metrics=coverage_metrics(labels,prediction.argmax(-1),groups)
            candidates.append(dict(name=name,kind='axial',heads=[str(path)],head_sha256=[digest(path)],weights=[1.],
                                   metrics=metrics,rank=rank(metrics),parameters=parameters,endpoints=architecture['endpoints']))
    best_standard=max(candidates,key=lambda r:(r['metrics']['standard']['macro'],r['rank'],-r['parameters']))
    best_balanced=max(candidates,key=lambda r:(r['rank'],-r['parameters']))
    no_edge=max((r for r in candidates if not r['endpoints']),key=lambda r:(r['rank'],-r['parameters']))
    ranked=sorted(candidates,key=lambda r:r['rank'],reverse=True)
    distinct=[]
    for row in ranked:
        arm=row['name'].removesuffix('-standard')
        if arm not in [r['name'].removesuffix('-standard') for r in distinct]:distinct.append(row)
        if len(distinct)==3:break
    ensembles=[]
    for a,b in ((distinct[0],x) for x in distinct[1:]):
        for weight in (.25,.5,.75):
            probability=weight*predictions[a['name']]+(1-weight)*predictions[b['name']]
            metrics=coverage_metrics(labels,probability.argmax(-1),groups)
            ensembles.append(dict(name=f"blend-{a['name']}-{b['name']}-{weight}",kind='axial',
                                  heads=a['heads']+b['heads'],head_sha256=a['head_sha256']+b['head_sha256'],weights=[weight,1-weight],
                                  metrics=metrics,rank=rank(metrics),parameters=a['parameters']+b['parameters'],endpoints=a['endpoints'] or b['endpoints']))
    best_ensemble=max(ensembles,key=lambda r:(r['rank'],r['metrics']['standard']['macro']))
    selected=[]
    for label,row in [('best_standard',best_standard),('best_balanced',best_balanced),('no_endpoint',no_edge),('ensemble',best_ensemble)]:
        if any(c['heads']==row['heads'] and c['weights']==row['weights'] for c in selected):continue
        selected.append({**row,'selection_role':label})
    result=dict(baseline=report['baseline'],single=candidates,ensembles=ensembles,selected=selected,
                training_sha256=digest(args.training/'results.json'),cache_sha256=digest(args.cache/'metadata.json'))
    with args.output.open('x') as file:json.dump(result,file,indent=2)
    for candidate in selected:print(candidate['selection_role'],candidate['name'],candidate['metrics']['standard']['macro'],candidate['metrics']['stress']['macro'],candidate['parameters'],flush=True)


if __name__=='__main__':main()
