"""Train anatomical sequence heads with fraction, mass and teacher supervision."""
import argparse
import copy
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from prjiav.coverage_v3_features import profile_indices,interpolate_profile
from prjiav.coverage_v3_model import SegCoverageNet,mixture
from prjiav.coverage_v3_teacher import CoverageTeacher
from scripts.coverage_v2_cache import digest
from scripts.reweight_coverage_v2 import sampling_weights
from scripts.train_coverage_v2 import coverage_metrics,rank


FEATURES=('visual','evidence','head','base_logits','positions','physical','segment')
LABELS=('cover','fraction','occupancy','original','full_volume','full_length')
ARMS={
 'compact40':dict(config=dict(width=24,endpoints=False,visual=False,teacher_base=False),distill=.25,anatomy=True,partial=.25),
 'compact42':dict(config=dict(width=32,endpoints=True,visual=True,teacher_base=False),distill=.25,anatomy=True,partial=.25),
 'seg42_direct':dict(config=dict(width=32,endpoints=True,visual=True,teacher_base=False),distill=0.,anatomy=True,partial=.4),
 'teacher42':dict(config=dict(width=32,endpoints=True,visual=True,teacher_base=True),distill=.25,anatomy=True,partial=.25),
 'teacher42_wide':dict(config=dict(width=48,endpoints=True,visual=True,teacher_base=True),distill=.15,anatomy=True,partial=.4),
}


def load_cache(root,device,exact_root=None):
    groups=[];subjects=[];arrays={k:[] for k in (*FEATURES,*LABELS,'projection')};approx=[]
    for path in sorted(root.glob('*.npz')):
        with np.load(path,allow_pickle=False) as data:
            if 'skipped' in data:continue
            exact_path=exact_root/f'{path.stem}.npy' if exact_root is not None else None
            has_exact=exact_path is not None and exact_path.exists()
            for key in arrays:
                value=np.load(exact_path,allow_pickle=False) if key=='segment' and has_exact else data[key]
                if key=='segment':
                    # Equalize the initial exact cache and sparse interpolated summaries.
                    value=np.stack([interpolate_profile(row[profile_indices(42)],42) for row in value])
                arrays[key].append(value)
            groups.extend(data['group'].tolist());subjects.extend([path.stem]*len(data['cover']))
            approx.extend([bool(data['approximate_segment']) and not has_exact if 'approximate_segment' in data else False]*len(data['cover']))
    result={k:torch.from_numpy(np.concatenate(v)).to(device) for k,v in arrays.items()}
    return result,np.asarray(groups),np.asarray(subjects),np.asarray(approx)


@torch.inference_mode()
def teacher_cache(model,data,device):
    outputs=[]
    for ids in torch.arange(len(data['cover']),device=device).split(128):
        outputs.append(model({k:data[k][ids] for k in FEATURES},data['projection'][ids]))
    return torch.cat(outputs)


def loss_function(output,target,teacher,class_weights,settings):
    labels=target['cover'].long();known=labels>=0;logits=output['logits'];fraction=output['fraction']
    ce=F.cross_entropy(logits[known],labels[known],weight=class_weights,label_smoothing=.005)
    visible=known&(labels!=2)
    partial=F.binary_cross_entropy_with_logits((logits[:,:,1]-logits[:,:,0])[visible],(labels[visible]==1).float())
    loss=ce+settings['partial']*partial
    if settings['anatomy']:
        occupancy=target['occupancy'] if settings['config']['endpoints'] else target['occupancy'][:,:,1:-1]
        valid=occupancy>=0
        loss=loss+.25*F.binary_cross_entropy(fraction[known].clamp(1e-6,1-1e-6),target['fraction'][known].float())
        loss=loss+.15*F.binary_cross_entropy_with_logits(output['occupancy'][valid],occupancy[valid].float())
        loss=loss+.1*F.smooth_l1_loss(output['full_volume'][known],target['full_volume'][known])+.1*F.smooth_l1_loss(output['full_length'][known],target['full_length'][known])
        loss=loss+.1*F.binary_cross_entropy_with_logits(output['origin'],target['original'].float())
    if settings['distill']:
        temperature=2.
        kl=F.kl_div(F.log_softmax(logits[known]/temperature,dim=-1),F.softmax(teacher[known]/temperature,dim=-1),reduction='batchmean')
        loss=loss+settings['distill']*temperature**2*kl
    return loss


@torch.inference_mode()
def evaluate(model,data,groups,teacher,settings,device):
    model.eval();pred=[];fractions=[];origin=[]
    for ids in torch.arange(len(data['cover']),device=device).split(128):
        with torch.autocast(device.type,enabled=device.type=='cuda'):
            output=model({k:data[k][ids] for k in FEATURES},teacher[ids])
        pred.append(output['logits'].float());fractions.append(output['fraction'].float());origin.append(output['origin'].float().sigmoid())
    logits=torch.cat(pred);fraction=torch.cat(fractions);status=torch.cat(origin)
    labels=data['cover'].cpu().numpy();truth=data['fraction'].cpu().numpy();known=labels>=0;options=[]
    for weight in (0.,.15,.30):
        prob=mixture(logits,fraction,weight);metrics=coverage_metrics(labels,prob.argmax(-1).cpu().numpy(),groups)
        options.append(dict(fraction_weight=weight,metrics=metrics,rank=rank(metrics),fraction_mae=float(np.abs(fraction.cpu().numpy()[known]-truth[known]).mean()),
                            origin_accuracy=float(((status>=.5)==data['original']).float().mean())))
    return max(options,key=lambda r:(r['rank'],r['metrics']['standard']['macro'])),options


def save(path,weights,model,report,epoch,metadata,teacher_protocol):
    torch.save(dict(model={k:v.detach().cpu() for k,v in weights.items()},architecture=model.config(),fraction_weight=report['fraction_weight'],epoch=epoch,
                    mask_sha256=metadata['mask_sha256'],checkpoint_sha256=metadata['checkpoint_sha256'],teacher_protocol_sha256=digest(teacher_protocol)),path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('cache','teacher_protocol','output'):p.add_argument(key,type=Path)
    p.add_argument('--epochs',type=int,default=42);p.add_argument('--batch',type=int,default=96)
    p.add_argument('--device',choices=('cuda','cpu'),default='cuda');p.add_argument('--arms',nargs='+',choices=tuple(ARMS),default=list(ARMS));args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False);device=torch.device(args.device);torch.set_num_threads(4)
    meta=json.loads((args.cache/'metadata.json').read_text())
    if 'runtime' not in meta:raise ValueError('Coverage feature cache incomplete')
    train,_,subjects,approx=load_cache(args.cache/'train',device);tune,groups,tune_subjects,_=load_cache(args.cache/'tune',device)
    if set(subjects)&set(tune_subjects):raise ValueError('Subject leak')
    teacher=CoverageTeacher(args.teacher_protocol,device).eval();tx=teacher_cache(teacher,train,device);vx=teacher_cache(teacher,tune,device);del teacher
    np.save(args.output/'teacher-train.npy',tx.cpu().numpy());np.save(args.output/'teacher-tune.npy',vx.cpu().numpy())
    baseline=coverage_metrics(tune['cover'].cpu().numpy(),vx.argmax(-1).cpu().numpy(),groups)
    weights=sampling_weights(train,subjects,4.,2.);labels=train['cover'].long();counts=torch.stack([(weights[:,None]*(labels==i)).sum() for i in range(3)])
    classes=(counts.mean()/counts).sqrt();classes/=classes.mean()
    report=dict(train_subjects=len(set(subjects)),tune_subjects=len(set(tune_subjects)),train_cases=len(labels),tune_cases=len(groups),approximate_cases=int(approx.sum()),
                baseline=baseline,cache_sha256=digest(args.cache/'metadata.json'),teacher_sha256=digest(args.teacher_protocol),epochs=args.epochs,batch=args.batch,device=args.device,seed=2047,arms={})
    print('teacher baseline',baseline,'train',len(labels),flush=True)
    for name in args.arms:
        settings=ARMS[name];torch.manual_seed(2047);model=SegCoverageNet(**settings['config']).to(device)
        optimizer=torch.optim.AdamW(model.parameters(),lr=.0012 if not model.teacher_base else .0007,weight_decay=.015)
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,args.epochs,eta_min=.0001)
        generator=torch.Generator(device=device);generator.manual_seed(2047);history=[];best=None;best_standard=None;started=perf_counter()
        for epoch in range(1,args.epochs+1):
            model.train();losses=[]
            for ids in torch.multinomial(weights,len(labels),replacement=True,generator=generator).split(args.batch):
                features={k:train[k][ids] for k in FEATURES};target={k:train[k][ids] for k in LABELS}
                optimizer.zero_grad(set_to_none=True);output=model(features,tx[ids]);loss=loss_function(output,target,tx[ids],classes,settings)
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step();losses.append(loss.detach())
            scheduler.step()
            if epoch%3==0 or epoch==args.epochs:
                current,options=evaluate(model,tune,groups,vx,settings,device)
                history.append(dict(epoch=epoch,loss=float(torch.stack(losses).mean()),**current,options=options))
                if best is None or current['rank']>best[0]:
                    best=(current['rank'],epoch,copy.deepcopy(model.state_dict()),current);save(args.output/f'{name}.pt',best[2],model,current,epoch,meta,args.teacher_protocol)
                for option in options:
                    score=option['metrics']['standard']['macro']
                    if best_standard is None or score>best_standard[0]:
                        best_standard=(score,epoch,copy.deepcopy(model.state_dict()),option);save(args.output/f'{name}-standard.pt',best_standard[2],model,option,epoch,meta,args.teacher_protocol)
                print(name,epoch,current['metrics']['standard']['macro'],current['metrics']['stress']['macro'],flush=True)
        report['arms'][name]=dict(settings=settings,parameters=sum(p.numel() for p in model.parameters()),best=dict(epoch=best[1],**best[3]),best_standard=dict(epoch=best_standard[1],**best_standard[3]),
                                 history=history,seconds=perf_counter()-started,checkpoint_sha256=digest(args.output/f'{name}.pt'),standard_sha256=digest(args.output/f'{name}-standard.pt'))
        (args.output/'results.json').write_text(json.dumps(report,indent=2));del model,optimizer
        if device.type=='cuda':torch.cuda.empty_cache()


if __name__=='__main__':main()
