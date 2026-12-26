"""Learn visibility and missing anatomy at each face from exact source mass labels."""
import argparse
import copy
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from prjiav.coverage_v3_model import SideCoverageNet,output_probability
from scripts.coverage_v2_cache import digest
from scripts.reweight_coverage_v2 import sampling_weights
from scripts.train_coverage_v2 import coverage_metrics
from scripts.train_coverage_v3 import FEATURES,LABELS,load_cache,loss_function


def rank(metrics):return .6*metrics['standard']['macro']+.2*metrics['standard']['by_class']['1']+.2*metrics['stress']['macro']


def load_sides(features,side_root,group,device):
    arrays=[]
    for path in sorted((features/group).glob('*.npz')):
        with np.load(path,allow_pickle=False) as data:
            if 'skipped' in data:continue
            sides=np.load(side_root/group/f'{path.stem}.npy',allow_pickle=False)
            if len(sides)!=len(data['cover']):raise ValueError('Side label mismatch')
            arrays.append(sides)
    return torch.from_numpy(np.concatenate(arrays)).to(device)


def combined_loss(output,target,teacher,classes,settings):
    base=loss_function(output,target,teacher,classes,settings)
    labels=target['cover'].long();known=labels>=0
    missing=F.binary_cross_entropy_with_logits(output['missing'][known],target['sides'][known].float())
    visible=F.binary_cross_entropy_with_logits(output['visible'][known],(labels[known]!=2).float())
    hierarchy=F.nll_loss(output['hierarchy'][known].clamp_min(1e-7).log(),labels[known],weight=classes)
    return base+.5*missing+.35*visible+.4*hierarchy


@torch.inference_mode()
def evaluate(model,data,groups,teacher,device):
    model.eval();outputs={k:[] for k in ('logits','fraction','hierarchy','missing','visible','origin')}
    for ids in torch.arange(len(data['cover']),device=device).split(128):
        with torch.autocast(device.type,enabled=device.type=='cuda'):
            output=model({k:data[k][ids] for k in FEATURES},teacher[ids])
        for k in outputs:outputs[k].append(output[k].float())
    output={k:torch.cat(v) for k,v in outputs.items()};labels=data['cover'].cpu().numpy();known=data['cover']>=0
    side_accuracy=float(((output['missing'][known]>=0)==(data['sides'][known]>0)).float().mean())
    options=[]
    for side in (0.,.25,.5,.75,1.):
        for fraction in (0.,.15):
            probability=output_probability(output,fraction,side);metrics=coverage_metrics(labels,probability.argmax(-1).cpu().numpy(),groups)
            options.append(dict(side_weight=side,fraction_weight=fraction,metrics=metrics,rank=rank(metrics),side_accuracy=side_accuracy))
    return max(options,key=lambda r:(r['rank'],r['metrics']['standard']['macro'])),options


def save(path,weights,model,report,epoch,meta,teacher_sha):
    torch.save(dict(model={k:v.detach().cpu() for k,v in weights.items()},architecture=model.config(),fraction_weight=report['fraction_weight'],side_weight=report['side_weight'],
        epoch=epoch,mask_sha256=meta['mask_sha256'],checkpoint_sha256=meta['checkpoint_sha256'],teacher_protocol_sha256=teacher_sha),path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('features','sides','neural','output'):p.add_argument(key,type=Path)
    p.add_argument('--epochs',type=int,default=30);p.add_argument('--device',choices=('cuda','cpu'),default='cuda');p.add_argument('--exact-root',type=Path);p.add_argument('--refine-from',type=Path);p.add_argument('--partitions',type=Path);args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    device=torch.device(args.device);torch.set_num_threads(4)
    train,_,subjects,approx=load_cache(args.features/'train',device,args.exact_root);tune,groups,_,_=load_cache(args.features/'tune',device)
    train['sides']=load_sides(args.features,args.sides,'train',device);tune['sides']=load_sides(args.features,args.sides,'tune',device)
    tx=torch.from_numpy(np.load(args.neural/'teacher-train.npy')).to(device);vx=torch.from_numpy(np.load(args.neural/'teacher-tune.npy')).to(device)
    meta=json.loads((args.features/'metadata.json').read_text());previous=json.loads((args.neural/'results.json').read_text())
    weights=sampling_weights(train,subjects,4.,2.)
    if args.partitions:
        partition=json.loads(args.partitions.read_text());sources={r['subject']:r['source'] for r in partition['train']}
        domain=np.asarray([1.8 if sources[s]=='coverage-v3/train-extra' else .85 if sources[s]=='dense-cohort' else 1. for s in subjects],dtype=np.float32)
        weights=weights*torch.from_numpy(domain).to(device)
    labels=train['cover'].long();counts=torch.stack([(weights[:,None]*(labels==i)).sum() for i in range(3)]);classes=(counts.mean()/counts).sqrt();classes/=classes.mean()
    report=dict(features_sha256=digest(args.features/'metadata.json'),side_sha256=digest(args.sides/'metadata.json'),neural_sha256=digest(args.neural/'results.json'),seed=2049,epochs=args.epochs,exact_root_sha256=digest(args.exact_root/'metadata.json') if args.exact_root else None,approximate_cases=int(approx.sum()),arms={})
    parent=torch.load(args.neural/'compact42-standard.pt',map_location='cpu',weights_only=True)
    arms=[('side_compact',False,.5),('side_teacher',True,.4),('side_exact',True,0.)] if args.refine_from is None else [('refine_compact',False,1.),('refine_teacher',True,1.)]
    for name,teacher_base,approx_weight in arms:
        if args.refine_from is not None:
            warm=torch.load(args.refine_from/('side_teacher-standard.pt' if teacher_base else 'side_compact-standard.pt'),map_location='cpu',weights_only=True)
        else:warm=parent
        architecture={**warm['architecture'],'teacher_base':teacher_base};architecture.pop('side',None);torch.manual_seed(2049);model=SideCoverageNet(**architecture).to(device)
        transfer=warm['model'] if args.refine_from is not None else {k:v for k,v in parent['model'].items() if not teacher_base or not k.startswith('readout.')}
        model.load_state_dict(transfer,strict=False)
        settings=dict(config=architecture,distill=.15 if not teacher_base else .2,anatomy=True,partial=.35)
        adjusted=weights*torch.as_tensor(np.where(approx,approx_weight,1.),device=device,dtype=torch.float32)
        count=int((adjusted>0).sum());optimizer=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.012)
        generator=torch.Generator(device=device);generator.manual_seed(2049)
        initial,options=evaluate(model,tune,groups,vx,device);best=(initial['rank'],0,copy.deepcopy(model.state_dict()),initial)
        best_std=max(options,key=lambda r:r['metrics']['standard']['macro']);best_standard=(best_std['metrics']['standard']['macro'],0,copy.deepcopy(model.state_dict()),best_std)
        save(args.output/f'{name}.pt',best[2],model,initial,0,meta,previous['teacher_sha256']);save(args.output/f'{name}-standard.pt',best_standard[2],model,best_std,0,meta,previous['teacher_sha256'])
        history=[];started=perf_counter()
        for epoch in range(1,args.epochs+1):
            model.train();losses=[]
            for ids in torch.multinomial(adjusted,count,replacement=True,generator=generator).split(96):
                optimizer.zero_grad(set_to_none=True);output=model({k:train[k][ids] for k in FEATURES},tx[ids]);target={k:train[k][ids] for k in (*LABELS,'sides')}
                loss=combined_loss(output,target,tx[ids],classes,settings);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step();losses.append(loss.detach())
            if epoch%3==0 or epoch==args.epochs:
                current,options=evaluate(model,tune,groups,vx,device);history.append(dict(epoch=epoch,loss=float(torch.stack(losses).mean()),**current,options=options))
                if current['rank']>best[0]:
                    best=(current['rank'],epoch,copy.deepcopy(model.state_dict()),current);save(args.output/f'{name}.pt',best[2],model,current,epoch,meta,previous['teacher_sha256'])
                for option in options:
                    score=option['metrics']['standard']['macro']
                    if score>best_standard[0]:
                        best_standard=(score,epoch,copy.deepcopy(model.state_dict()),option);save(args.output/f'{name}-standard.pt',best_standard[2],model,option,epoch,meta,previous['teacher_sha256'])
                print(name,epoch,current['metrics']['standard']['macro'],current['metrics']['standard']['by_class']['1'],current['metrics']['stress']['macro'],flush=True)
        report['arms'][name]=dict(approximate_weight=approx_weight,parameters=sum(p.numel() for p in model.parameters()),best=dict(epoch=best[1],**best[3]),
                                 best_standard=dict(epoch=best_standard[1],**best_standard[3]),history=history,seconds=perf_counter()-started,
                                 checkpoint_sha256=digest(args.output/f'{name}.pt'),standard_sha256=digest(args.output/f'{name}-standard.pt'))
        (args.output/'results.json').write_text(json.dumps(report,indent=2));del model,optimizer
        if device.type=='cuda':torch.cuda.empty_cache()


if __name__=='__main__':main()
