"""Train a tiny volumetric coverage head with exact spatial and axial-side targets."""
import argparse
import copy
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from prjiav.coverage_v3_cube import CubeCoverage
from prjiav.coverage_v3_model import output_probability
from scripts.coverage_v2_cache import digest
from scripts.reweight_coverage_v2 import sampling_weights
from scripts.train_coverage_v2 import coverage_metrics
from scripts.train_coverage_v3 import load_cache
from scripts.train_coverage_v3_sides import load_sides


def rank(metrics):return .6*metrics['standard']['macro']+.2*metrics['standard']['by_class']['1']+.2*metrics['stress']['macro']


def load_cubes(root,features,group):
    paths=[];count=0
    for path in sorted((features/group).glob('*.npz')):
        with np.load(path,allow_pickle=False) as data:
            if 'skipped' in data:continue
            paths.append(root/group/path.name);count+=len(data['cover'])
    with np.load(paths[0],allow_pickle=False) as first:
        cube=np.empty((count,*first['cube'].shape[1:]),dtype=first['cube'].dtype);mask=np.empty((count,*first['mask'].shape[1:]),dtype=first['mask'].dtype)
    cursor=0
    for path in paths:
        with np.load(path,allow_pickle=False) as data:
            length=len(data['cube']);cube[cursor:cursor+length]=data['cube'];mask[cursor:cursor+length]=data['mask'];cursor+=length
    return torch.from_numpy(cube),torch.from_numpy(mask)


def segmentation_loss(logits,target,known):
    logits=logits[known].float();target=target[known].float()/255.;p=logits.sigmoid()
    bce=(F.binary_cross_entropy_with_logits(logits,target,reduction='none')*(1+3*target)).mean()
    dice=(2*(p*target).sum((1,2,3))+.5)/(p.sum((1,2,3))+target.sum((1,2,3))+.5)
    return bce+1-dice.mean()


def loss_function(output,target,mask,teacher,class_weights):
    labels=target['cover'].long();known=labels>=0;visible=known&(labels!=2)
    ce=F.cross_entropy(output['logits'][known],labels[known],weight=class_weights,label_smoothing=.005)
    hierarchy=F.nll_loss(output['hierarchy'][known].clamp_min(1e-7).log(),labels[known],weight=class_weights)
    partial=F.binary_cross_entropy_with_logits((output['logits'][:,:,1]-output['logits'][:,:,0])[visible],(labels[visible]==1).float())
    side=F.binary_cross_entropy_with_logits(output['missing'][known],target['sides'][known].float())
    presence=F.binary_cross_entropy_with_logits(output['visible'][known],(labels[known]!=2).float())
    frac=F.binary_cross_entropy(output['fraction'][known].clamp(1e-6,1-1e-6),target['fraction'][known].float())
    origin=F.binary_cross_entropy_with_logits(output['origin'],target['original'].float())
    seg=segmentation_loss(output['masks'],mask,known)
    kl=F.kl_div(F.log_softmax(output['logits'][known]/2,dim=-1),F.softmax(teacher[known]/2,dim=-1),reduction='batchmean')*4
    return ce+.3*hierarchy+.2*partial+.35*side+.2*presence+.2*frac+.1*origin+.5*seg+.15*kl


@torch.inference_mode()
def evaluate(model,data,cubes,masks,teacher,groups,device,batch):
    model.eval();outputs={k:[] for k in ('logits','fraction','hierarchy','origin','missing','visible')}
    baseline=teacher if model.teacher_base else data['base_logits'];dice_values=[]
    for ids in torch.arange(len(data['cover'])).split(batch):
        idx=ids.to(device)
        with torch.autocast(device.type,enabled=device.type=='cuda'):
            output=model(cubes[ids].to(device),data['head'][idx],data['physical'][idx],baseline[idx])
        for k in outputs:outputs[k].append(output[k].float())
        target=masks[ids].to(device)>=128;pred=output['masks'].float().sigmoid()>=.5;known=(data['cover'][idx]>=0)&target.flatten(2).any(-1)
        dice=2*(target&pred).sum((2,3,4))/(target.sum((2,3,4))+pred.sum((2,3,4))).clamp_min(1);dice_values.extend(dice[known].cpu().tolist())
    output={k:torch.cat(v) for k,v in outputs.items()};labels=data['cover'].cpu().numpy();options=[]
    for side in (0.,.25,.5,.75):
        for fraction in (0.,.15):
            prob=output_probability(output,fraction,side);metrics=coverage_metrics(labels,prob.argmax(-1).cpu().numpy(),groups)
            options.append(dict(side_weight=side,fraction_weight=fraction,metrics=metrics,rank=rank(metrics),mask_dice=float(np.mean(dice_values))))
    return max(options,key=lambda r:(r['rank'],r['metrics']['standard']['macro'])),options


def save(path,weights,model,report,epoch,meta,teacher_sha):
    torch.save(dict(model={k:v.detach().cpu() for k,v in weights.items()},architecture=model.config(),fraction_weight=report['fraction_weight'],side_weight=report['side_weight'],
        epoch=epoch,checkpoint_sha256=meta['checkpoint_sha256'],teacher_protocol_sha256=teacher_sha),path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('features','sides','cube_cache','neural','output'):p.add_argument(key,type=Path)
    p.add_argument('--epochs',type=int,default=24);p.add_argument('--batch',type=int,default=24);p.add_argument('--device',choices=('cuda','cpu'),default='cuda');args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False);device=torch.device(args.device);torch.set_num_threads(4)
    train,_,subjects,_=load_cache(args.features/'train',device);tune,groups,_,_=load_cache(args.features/'tune',device)
    train['sides']=load_sides(args.features,args.sides,'train',device);tune['sides']=load_sides(args.features,args.sides,'tune',device)
    tx=torch.from_numpy(np.load(args.neural/'teacher-train.npy')).to(device);vx=torch.from_numpy(np.load(args.neural/'teacher-tune.npy')).to(device)
    cubes,masks=load_cubes(args.cube_cache,args.features,'train');test_cubes,test_masks=load_cubes(args.cube_cache,args.features,'tune')
    if len(cubes)!=len(train['cover']) or len(test_cubes)!=len(tune['cover']):raise ValueError('Cube cache mismatch')
    meta=json.loads((args.features/'metadata.json').read_text());previous=json.loads((args.neural/'results.json').read_text())
    weights=sampling_weights(train,subjects,4.,2.);labels=train['cover'].long();counts=torch.stack([(weights[:,None]*(labels==i)).sum() for i in range(3)]);classes=(counts.mean()/counts).sqrt();classes/=classes.mean()
    report=dict(features_sha256=digest(args.features/'metadata.json'),cube_sha256=digest(args.cube_cache/'metadata.json'),side_sha256=digest(args.sides/'metadata.json'),
                neural_sha256=digest(args.neural/'results.json'),seed=2050,epochs=args.epochs,batch=args.batch,arms={})
    for name,teacher_base in [('cube_compact',False),('cube_teacher',True)]:
        torch.manual_seed(2050);model=CubeCoverage(12,teacher_base).to(device);optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.015)
        scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda');order=torch.Generator(device=device);order.manual_seed(2050)
        baseline=tx if teacher_base else train['base_logits'];history=[];started=perf_counter()
        initial,options=evaluate(model,tune,test_cubes,test_masks,vx,groups,device,args.batch)
        best=(initial['rank'],0,copy.deepcopy(model.state_dict()),initial)
        initial_std=max(options,key=lambda r:r['metrics']['standard']['macro']);best_standard=(initial_std['metrics']['standard']['macro'],0,copy.deepcopy(model.state_dict()),initial_std)
        save(args.output/f'{name}.pt',best[2],model,initial,0,meta,previous['teacher_sha256']);save(args.output/f'{name}-standard.pt',best_standard[2],model,initial_std,0,meta,previous['teacher_sha256'])
        for epoch in range(1,args.epochs+1):
            model.train();losses=[]
            for ids in torch.multinomial(weights,len(labels),replacement=True,generator=order).split(args.batch):
                host=ids.cpu();optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device.type,enabled=device.type=='cuda'):
                    output=model(cubes[host].to(device),train['head'][ids],train['physical'][ids],baseline[ids])
                output={k:v.float() for k,v in output.items()}
                target={k:train[k][ids] for k in ('cover','fraction','sides','original')}
                loss=loss_function(output,target,masks[host].to(device),tx[ids],classes)
                scaler.scale(loss).backward();scaler.unscale_(optimizer);torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
                scaler.step(optimizer);scaler.update();losses.append(loss.detach())
            if epoch%2==0 or epoch==args.epochs:
                current,options=evaluate(model,tune,test_cubes,test_masks,vx,groups,device,args.batch);history.append(dict(epoch=epoch,loss=float(torch.stack(losses).mean()),**current,options=options))
                if best is None or current['rank']>best[0]:
                    best=(current['rank'],epoch,copy.deepcopy(model.state_dict()),current);save(args.output/f'{name}.pt',best[2],model,current,epoch,meta,previous['teacher_sha256'])
                for option in options:
                    standard=option['metrics']['standard']['macro']
                    if best_standard is None or standard>best_standard[0]:
                        best_standard=(standard,epoch,copy.deepcopy(model.state_dict()),option);save(args.output/f'{name}-standard.pt',best_standard[2],model,option,epoch,meta,previous['teacher_sha256'])
                print(name,epoch,current['metrics']['standard']['macro'],current['metrics']['standard']['by_class']['1'],current['metrics']['stress']['macro'],flush=True)
        report['arms'][name]=dict(parameters=sum(p.numel() for p in model.parameters()),best=dict(epoch=best[1],**best[3]),best_standard=dict(epoch=best_standard[1],**best_standard[3]),
                                 history=history,seconds=perf_counter()-started,checkpoint_sha256=digest(args.output/f'{name}.pt'),standard_sha256=digest(args.output/f'{name}-standard.pt'))
        (args.output/'results.json').write_text(json.dumps(report,indent=2));del model,optimizer


if __name__=='__main__':main()
