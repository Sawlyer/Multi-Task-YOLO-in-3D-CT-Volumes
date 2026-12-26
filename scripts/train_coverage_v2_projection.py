"""Train global-context correction without touching the YOLO detector."""
import argparse
import copy
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from prjiav.coverage_v2 import AxialCoverageV2,combine_fraction
from prjiav.coverage_v2_projection import ProjectionCoverage
from scripts.coverage_v2_cache import digest
from scripts.reweight_coverage_v2 import sampling_weights
from scripts.train_coverage_v2 import FEATURES,load_cache,coverage_metrics,rank


@torch.inference_mode()
def axial_logits(model,state,data):
    outputs=[]
    for inds in torch.arange(len(data['cover']),device='cuda').split(128):
        features={k:data[k][inds] for k in FEATURES}
        with torch.autocast('cuda'):
            logits,fraction,_=model(features)
        outputs.append(combine_fraction(logits,fraction,state.get('fraction_weight',0.)).float())
    return torch.cat(outputs)


def projection_arrays(root,cache,group,device):
    arrays=[]
    for path in sorted((cache/group).glob('*.npz')):
        with np.load(path,allow_pickle=False) as data:
            if 'skipped' in data:continue
            projection=np.load(root/group/f'{path.stem}.npy',allow_pickle=False)
            if len(projection)!=len(data['cover']):raise ValueError('Projection cache mismatch')
            arrays.append(projection)
    return torch.from_numpy(np.concatenate(arrays)).to(device)


@torch.inference_mode()
def evaluate(model,data,projections,axial,groups):
    model.eval();pred=[];fractions=[];origin=[]
    for inds in torch.arange(len(data['cover']),device='cuda').split(128):
        with torch.autocast('cuda'):
            logits,frac,status=model(projections[inds],data['head'][inds],data['physical'][inds],axial[inds])
        pred.append(logits.float());fractions.append(frac.float());origin.append(status.float().sigmoid())
    p=torch.cat(pred);f=torch.cat(fractions);o=torch.cat(origin)
    labels=data['cover'].cpu().numpy();truth=data['fraction'].cpu().numpy();known=labels>=0
    options=[]
    for weight in (0.,.15,.3):
        measure=coverage_metrics(labels,combine_fraction(p,f,weight).argmax(-1).cpu().numpy(),groups)
        options.append(dict(fraction_weight=weight,metrics=measure,rank=rank(measure),
                            fraction_mae=float(np.abs(f.cpu().numpy()[known]-truth[known]).mean()),
                            original_accuracy=float(((o>=.5)==data['original']).float().mean())))
    return max(options,key=lambda r:(r['rank'],r['metrics']['standard']['macro'])),options


def save(path,weights,model,report,epoch,parent):
    torch.save(dict(model={k:v.detach().cpu() for k,v in weights.items()},width=model.width,fraction_weight=report['fraction_weight'],epoch=epoch,
                    parent_sha256=digest(parent)),path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('cache','projection','parent','output'):p.add_argument(key,type=Path)
    p.add_argument('--epochs',type=int,default=36);args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2);device=torch.device('cuda')
    train,_,subjects=load_cache(args.cache/'train',device);tune,groups,_=load_cache(args.cache/'tune',device)
    px=projection_arrays(args.projection,args.cache,'train',device);pv=projection_arrays(args.projection,args.cache,'tune',device)
    state=torch.load(args.parent,map_location='cpu',weights_only=True);parent=AxialCoverageV2(**state['architecture']).cuda().eval();parent.load_state_dict(state['model'])
    tx=axial_logits(parent,state,train);vx=axial_logits(parent,state,tune);del parent
    baseline=coverage_metrics(tune['cover'].cpu().numpy(),vx.argmax(-1).cpu().numpy(),groups)
    report=dict(parent_sha256=digest(args.parent),baseline=baseline,cache_sha256=digest(args.cache/'metadata.json'),projection_sha256=digest(args.projection/'metadata.json'),
                epochs=args.epochs,seed=2043,arms={})
    for name,width,ow,sw in [('projection24',24,3.,2.),('projection32',32,5.,2.)]:
        torch.manual_seed(2043);model=ProjectionCoverage(width).cuda();optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.015)
        order=torch.Generator(device=device);order.manual_seed(2043)
        weights=sampling_weights(train,subjects,ow,sw);labels=train['cover'].long();counts=torch.stack([(weights[:,None]*(labels==i)).sum() for i in range(3)])
        class_weights=(counts.mean()/counts).sqrt();class_weights/=class_weights.mean()
        best=None;best_standard=None;history=[];start=perf_counter()
        for epoch in range(1,args.epochs+1):
            model.train();losses=[]
            for inds in torch.multinomial(weights,len(labels),replacement=True,generator=order).split(128):
                optimizer.zero_grad(set_to_none=True);pred,frac,origin=model(px[inds],train['head'][inds],train['physical'][inds],tx[inds])
                y=labels[inds];known=y>=0
                loss=F.cross_entropy(pred[known],y[known],weight=class_weights,label_smoothing=.01)
                loss+=.3*F.binary_cross_entropy(frac[known].clamp(1e-6,1-1e-6),train['fraction'][inds][known].float())
                loss+=.15*F.binary_cross_entropy_with_logits(origin,train['original'][inds].float())
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step();losses.append(loss.detach())
            if epoch%3==0 or epoch==args.epochs:
                current,options=evaluate(model,tune,pv,vx,groups)
                history.append(dict(epoch=epoch,loss=float(torch.stack(losses).mean()),**current,options=options))
                if best is None or current['rank']>best[0]:
                    best=(current['rank'],epoch,copy.deepcopy(model.state_dict()),current);save(args.output/f'{name}.pt',best[2],model,current,epoch,args.parent)
                for option in options:
                    score=option['metrics']['standard']['macro']
                    if best_standard is None or score>best_standard[0]:
                        best_standard=(score,epoch,copy.deepcopy(model.state_dict()),option);save(args.output/f'{name}-standard.pt',best_standard[2],model,option,epoch,args.parent)
                print(name,epoch,current['metrics']['standard']['macro'],current['metrics']['stress']['macro'],flush=True)
        report['arms'][name]=dict(parameters=sum(p.numel() for p in model.parameters()),best=dict(epoch=best[1],**best[3]),
                                 best_standard=dict(epoch=best_standard[1],**best_standard[3]),history=history,seconds=perf_counter()-start,
                                 sha256=digest(args.output/f'{name}.pt'),standard_sha256=digest(args.output/f'{name}-standard.pt'))
        (args.output/'results.json').write_text(json.dumps(report,indent=2));del model,optimizer


if __name__=='__main__':main()
