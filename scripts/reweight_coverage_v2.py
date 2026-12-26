"""Fine-tune finalists with source-CT and crop distribution reweighting."""
import argparse
import copy
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from prjiav.coverage_v2 import AxialCoverageV2
from scripts.coverage_v2_cache import digest
from scripts.train_coverage_v2 import FEATURES,load_cache,evaluate,save_candidate


def sampling_weights(data,subjects,original_weight,standard_weight):
    original=data['original'].cpu().numpy();depth=data['physical'][:,2].cpu().numpy()
    native={s:float(d) for s,d,flag in zip(subjects,depth,original) if flag}
    remaining=np.exp(depth-np.asarray([native[s] for s in subjects]))
    removed=1-remaining
    close=np.min(np.abs(removed[:,None]-np.asarray([.25,.4,.55])[None]),axis=1)<.035
    weights=np.where(original,original_weight,np.where(close,standard_weight,1.)).astype(np.float32)
    return torch.as_tensor(weights,device=data['cover'].device)


def loss_function(logits,fraction,occ,target,classes,auxiliary,endpoints,focal):
    labels=target['cover'].long();known=labels>=0
    ce=F.cross_entropy(logits[known],labels[known],weight=classes,reduction='none',label_smoothing=.01)
    if focal:
        probability=logits[known].softmax(-1).gather(1,labels[known,None]).squeeze(1)
        ce=ce*(1-probability).pow(focal)
    loss=ce.mean()
    if auxiliary:
        occupancy=target['occupancy'] if endpoints else target['occupancy'][:,:,1:-1]
        valid=occupancy>=0
        loss=loss+.25*F.binary_cross_entropy(fraction[known].clamp(1e-6,1-1e-6),target['fraction'][known].float())+.2*F.binary_cross_entropy_with_logits(occ[valid],occupancy[valid].float())
    return loss


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('cache','initial','output'):p.add_argument(key,type=Path)
    p.add_argument('--epochs',type=int,default=30);args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2);device=torch.device('cuda')
    train,_,subjects=load_cache(args.cache/'train',device);tune,groups,_=load_cache(args.cache/'tune',device)
    meta=json.loads((args.cache/'metadata.json').read_text())
    report=dict(seed=2042,epochs=args.epochs,cache_sha256=digest(args.cache/'metadata.json'),arms={})
    arms=[('weighted_ce','axial42_ce',4.,2.,False,0.),('weighted_focal','axial42_ce',5.,2.,False,.5),
          ('weighted_multi','axial42_wide',4.,2.,True,0.),('weighted_no_edge','axial40_multi',4.,2.,True,0.)]
    for name,parent,ow,sw,auxiliary,focal in arms:
        path=args.initial/f'{parent}.pt';state=torch.load(path,map_location='cpu',weights_only=True)
        model=AxialCoverageV2(**state['architecture']).cuda();model.load_state_dict(state['model'])
        torch.manual_seed(2042);generator=torch.Generator(device=device);generator.manual_seed(2042)
        weights=sampling_weights(train,subjects,ow,sw)
        labels=train['cover'].long();counts=torch.stack([(weights[:,None]*(labels==i)).sum() for i in range(3)])
        class_weights=(counts.mean()/counts).sqrt();class_weights/=class_weights.mean()
        optimizer=torch.optim.AdamW(model.parameters(),lr=.00035,weight_decay=.01)
        initial,_=evaluate(model,tune,groups,auxiliary)
        best=(initial['rank'],0,copy.deepcopy(model.state_dict()),initial)
        best_standard=(initial['metrics']['standard']['macro'],0,copy.deepcopy(model.state_dict()),initial)
        save_candidate(args.output/f'{name}.pt',model,best[2],initial,0,meta['checkpoint_sha256'])
        save_candidate(args.output/f'{name}-standard.pt',model,best[2],initial,0,meta['checkpoint_sha256'])
        history=[];started=perf_counter()
        for epoch in range(1,args.epochs+1):
            model.train();losses=[]
            for inds in torch.multinomial(weights,len(labels),replacement=True,generator=generator).split(128):
                inputs={k:train[k][inds] for k in FEATURES};target={k:train[k][inds] for k in ('cover','fraction','occupancy')}
                optimizer.zero_grad(set_to_none=True);logits,fraction,occ=model(inputs)
                loss=loss_function(logits,fraction,occ,target,class_weights,auxiliary,model.endpoints,focal)
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step();losses.append(loss.detach())
            if epoch%3==0 or epoch==args.epochs:
                current,options=evaluate(model,tune,groups,auxiliary)
                history.append(dict(epoch=epoch,loss=float(torch.stack(losses).mean()),**current,options=options))
                if current['rank']>best[0]:
                    best=(current['rank'],epoch,copy.deepcopy(model.state_dict()),current)
                    save_candidate(args.output/f'{name}.pt',model,best[2],current,epoch,meta['checkpoint_sha256'])
                for option in options:
                    score=option['metrics']['standard']['macro']
                    if score>best_standard[0]:
                        best_standard=(score,epoch,copy.deepcopy(model.state_dict()),option)
                        save_candidate(args.output/f'{name}-standard.pt',model,best_standard[2],option,epoch,meta['checkpoint_sha256'])
                print(name,epoch,current['metrics']['standard']['macro'],current['metrics']['stress']['macro'],flush=True)
        report['arms'][name]=dict(parent=parent,parent_sha256=digest(path),original_weight=ow,standard_weight=sw,auxiliary=auxiliary,focal=focal,
                                 parameters=sum(p.numel() for p in model.parameters()),best=dict(epoch=best[1],**best[3]),best_standard=dict(epoch=best_standard[1],**best_standard[3]),
                                 history=history,seconds=perf_counter()-started,checkpoint_sha256=digest(args.output/f'{name}.pt'),standard_sha256=digest(args.output/f'{name}-standard.pt'))
        (args.output/'results.json').write_text(json.dumps(report,indent=2));del model,optimizer;torch.cuda.empty_cache()


if __name__=='__main__':main()
