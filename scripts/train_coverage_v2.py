"""Train small coverage heads on cached axial features with subject-held tuning."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from prjiav.coverage_v2 import AxialCoverageV2,combine_fraction
from prjiav.train import f1
from scripts.coverage_v2_cache import digest


FEATURES=('visual','evidence','head','base_logits','positions','physical')
ARMS={
    'pool40':dict(architecture=dict(width=24,endpoints=False,physical=True,temporal=False),auxiliary=False),
    'axial40_multi':dict(architecture=dict(width=32,endpoints=False,physical=True,temporal=True),auxiliary=True),
    'axial42_multi':dict(architecture=dict(width=32,endpoints=True,physical=True,temporal=True),auxiliary=True),
    'axial42_ce':dict(architecture=dict(width=32,endpoints=True,physical=True,temporal=True),auxiliary=False),
    'axial42_wide':dict(architecture=dict(width=48,endpoints=True,physical=True,temporal=True),auxiliary=True),
}


def load_cache(root,device):
    arrays={k:[] for k in (*FEATURES,'cover','fraction','occupancy','group','original')};subjects=[]
    for path in sorted(root.glob('*.npz')):
        with np.load(path,allow_pickle=False) as data:
            if 'skipped' in data:continue
            for key in arrays:arrays[key].append(data[key])
            subjects.extend([path.stem]*len(data['cover']))
    combined={key:np.concatenate(values) for key,values in arrays.items()}
    groups=combined.pop('group')
    result={k:torch.from_numpy(v).to(device) for k,v in combined.items()}
    return result,groups,np.asarray(subjects)


def coverage_metrics(labels,predictions,groups):
    standard=groups=='standard';stress=~standard
    def score(mask):return f1(labels[mask].ravel(),predictions[mask].ravel(),range(3))
    return dict(standard=score(standard),stress=score(stress),combined=score(np.ones(len(groups),dtype=bool)))


def rank(metrics):
    return .75*metrics['standard']['macro']+.25*metrics['stress']['macro']


def criterion(logits,fraction,occupancy,targets,weights,auxiliary,endpoints):
    labels=targets['cover'].long();known=labels>=0
    ce=F.cross_entropy(logits[known],labels[known],weight=weights,label_smoothing=.01)
    if not auxiliary:return ce
    fraction_loss=F.binary_cross_entropy(fraction[known].clamp(1e-6,1-1e-6),targets['fraction'][known].float())
    occupancy_truth=targets['occupancy'] if endpoints else targets['occupancy'][:,:,1:-1]
    valid=occupancy_truth>=0
    occupancy_loss=F.binary_cross_entropy_with_logits(occupancy[valid],occupancy_truth[valid].float())
    return ce+.35*fraction_loss+.25*occupancy_loss


@torch.inference_mode()
def evaluate(model,data,groups,auxiliary):
    model.eval();logits=[];fractions=[]
    for inds in torch.arange(len(data['cover']),device=data['cover'].device).split(128):
        features={k:data[k][inds] for k in FEATURES}
        with torch.autocast('cuda'):
            pred,mass,_=model(features)
        logits.append(pred.float());fractions.append(mass.float())
    logits=torch.cat(logits);fractions=torch.cat(fractions)
    labels=data['cover'].cpu().numpy();truth=data['fraction'].cpu().numpy();known=labels>=0
    options=[]
    for weight in (0.,.15,.3) if auxiliary else (0.,):
        predictions=combine_fraction(logits,fractions,weight).argmax(-1).cpu().numpy()
        metrics=coverage_metrics(labels,predictions,groups)
        options.append(dict(fraction_weight=weight,metrics=metrics,rank=rank(metrics),fraction_mae=float(np.abs(fractions.cpu().numpy()[known]-truth[known]).mean())))
    return max(options,key=lambda r:(r['rank'],r['metrics']['standard']['macro'])),options


def save_candidate(path,model,weights,report,epoch,checkpoint_sha256):
    state=dict(architecture=model.config(),model={k:v.detach().cpu() for k,v in weights.items()},
               fraction_weight=report['fraction_weight'],epoch=epoch,checkpoint_sha256=checkpoint_sha256)
    torch.save(state,path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--epochs',type=int,default=45);p.add_argument('--batch',type=int,default=128)
    p.add_argument('--arms',nargs='+',choices=tuple(ARMS),default=list(ARMS))
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    metadata=json.loads((args.cache/'metadata.json').read_text())
    if 'runtime' not in metadata:raise ValueError('Cache incomplete')
    torch.set_num_threads(2);device=torch.device('cuda')
    train,_,train_subjects=load_cache(args.cache/'train',device);tune,groups,tune_subjects=load_cache(args.cache/'tune',device)
    if set(train_subjects)&set(tune_subjects):raise ValueError('Training and tune overlap')
    labels=train['cover'].long();counts=torch.bincount(labels[labels>=0],minlength=3).float()
    weights=(counts.mean()/counts).sqrt();weights/=weights.mean()
    baseline=coverage_metrics(tune['cover'].cpu().numpy(),tune['base_logits'].argmax(-1).cpu().numpy(),groups)
    report=dict(train_subjects=len(set(train_subjects)),tune_subjects=len(set(tune_subjects)),train_cases=len(labels),tune_cases=len(groups),
                train_support=counts.cpu().long().tolist(),baseline=baseline,epochs=args.epochs,batch=args.batch,seed=2039,
                cache_sha256=digest(args.cache/'metadata.json'),reference_sha256=metadata['checkpoint_sha256'],arms={})
    print('baseline',baseline,'train',len(labels),flush=True)
    for arm in args.arms:
        settings=ARMS[arm];torch.manual_seed(2039)
        model=AxialCoverageV2(**settings['architecture']).to(device)
        optimizer=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.015)
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,args.epochs,eta_min=.00015)
        order=torch.Generator(device=device);order.manual_seed(2039)
        best=None;best_standard=None;history=[];started=perf_counter()
        for epoch in range(1,args.epochs+1):
            model.train();losses=[]
            for inds in torch.randperm(len(labels),device=device,generator=order).split(args.batch):
                features={k:train[k][inds] for k in FEATURES};targets={k:train[k][inds] for k in ('cover','fraction','occupancy')}
                optimizer.zero_grad(set_to_none=True)
                logits,fraction,occupancy=model(features)
                loss=criterion(logits,fraction,occupancy,targets,weights,settings['auxiliary'],model.endpoints)
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
                optimizer.step();losses.append(loss.detach())
            scheduler.step()
            if epoch%3==0 or epoch==args.epochs:
                current,options=evaluate(model,tune,groups,settings['auxiliary'])
                history.append(dict(epoch=epoch,loss=float(torch.stack(losses).mean()),**current,options=options))
                if best is None or current['rank']>best[0]:
                    best=(current['rank'],epoch,copy.deepcopy(model.state_dict()),current)
                    save_candidate(args.output/f'{arm}.pt',model,best[2],current,epoch,metadata['checkpoint_sha256'])
                for option in options:
                    score=option['metrics']['standard']['macro']
                    if best_standard is None or score>best_standard[0]:
                        best_standard=(score,epoch,copy.deepcopy(model.state_dict()),option)
                        save_candidate(args.output/f'{arm}-standard.pt',model,best_standard[2],option,epoch,metadata['checkpoint_sha256'])
                print(arm,epoch,'standard',round(current['metrics']['standard']['macro'],4),'stress',round(current['metrics']['stress']['macro'],4),flush=True)
        report['arms'][arm]=dict(settings=settings,parameters=sum(p.numel() for p in model.parameters()),
                                 best=dict(epoch=best[1],**best[3]),best_standard=dict(epoch=best_standard[1],**best_standard[3]),history=history,
                                 seconds=perf_counter()-started,checkpoint_sha256=digest(args.output/f'{arm}.pt'),
                                 standard_sha256=digest(args.output/f'{arm}-standard.pt'))
        (args.output/'results.json').write_text(json.dumps(report,indent=2))
        del model,optimizer;torch.cuda.empty_cache()
    (args.output/'results.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
