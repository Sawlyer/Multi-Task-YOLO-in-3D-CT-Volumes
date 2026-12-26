"""Fit only the existing 1,475-parameter coverage head on frozen 40-slice features."""
import argparse
import copy
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from prjiav.research_policy import proposals
from prjiav.train import f1
from scripts.research_policy import metrics


PREFIX = 'auxiliary.coverage.'
ARMS = ('ce','weighted','focal','dice','ordinal','distill')


def load_rows(path):
    with gzip.open(path,'rt',encoding='utf-8') as file:
        return [json.loads(row) for row in file]


def tensor_data(rows):
    x=torch.tensor([r['head_features'] for r in rows],dtype=torch.float32)
    y=torch.tensor([r['cover'] for r in rows],dtype=torch.long)
    ref=torch.tensor([r['coverage_logits'] for r in rows],dtype=torch.float32)
    return x,y,ref


def load_head(state):
    weights={k.removeprefix(PREFIX):v for k,v in state['model'].items() if k.startswith(PREFIX)}
    width, input_dim=weights['0.weight'].shape
    network=nn.Sequential(nn.Linear(input_dim,width),nn.SiLU(),nn.Linear(width,3))
    network.load_state_dict(weights)
    return network


def criterion(logits,y,reference,weights,arm):
    applied=None if arm=='ce' else weights
    ce=F.cross_entropy(logits,y,weight=applied,reduction='none')
    if arm=='focal':
        pt=logits.softmax(-1).gather(1,y[:,None]).squeeze(1)
        return (ce*(1-pt).pow(1.5)).mean()
    if arm=='dice':
        probability=logits.softmax(-1)
        target=F.one_hot(y,3).float()
        soft_f1=(2*(probability*target).sum(0)+1)/(probability.sum(0)+target.sum(0)+1)
        return ce.mean()+.5*(1-soft_f1.mean())
    if arm=='ordinal':
        # Distinguish visible/outside, then complete/partial on visible organs.
        outside_logits=logits[:,2]-torch.logsumexp(logits[:,:2],dim=1)
        outside=F.binary_cross_entropy_with_logits(outside_logits,(y==2).float())
        visible=y!=2
        partial=F.binary_cross_entropy_with_logits((logits[:,1]-logits[:,0])[visible],(y[visible]==1).float()) if visible.any() else logits.sum()*0
        return ce.mean()+.25*(outside+partial)
    if arm=='distill':
        temperature=2.
        kl=F.kl_div(F.log_softmax(logits/temperature,dim=-1),F.softmax(reference/temperature,dim=-1),reduction='batchmean')
        return ce.mean()+.35*temperature**2*kl
    return ce.mean()


@torch.inference_mode()
def infer_head(network,x,bias,half):
    # Match the FP16 autocast linear layers used in the original CUDA forward.
    if half:
        model=copy.deepcopy(network).eval().half()
        return model(x.half()).float()+bias
    return network.eval()(x)+bias


def coverage_metric(target,logits):
    return f1(target.numpy().ravel(),logits.argmax(-1).numpy().ravel(),range(3))


def rank(result):
    return result['macro'],result['by_class']['1']


def save_checkpoint(state,head,path):
    # Keep every original tensor other than the four coverage-head tensors intact.
    patched={**state,'model':{**state['model'],**{PREFIX+k:v.cpu() for k,v in head.state_dict().items()}}}
    torch.save(patched,path)


def write_predictions(rows,logits,path):
    with gzip.open(path,'wt',encoding='utf-8',compresslevel=3) as file:
        for row,score in zip(rows,logits):
            copied={**row,'coverage_prediction':score.argmax(-1).tolist(),'coverage_logits':score.tolist()}
            file.write(json.dumps(copied,separators=(',',':'))+'\n')


def digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file,'sha256').hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('cache','checkpoint','output'):
        p.add_argument(key,type=Path)
    p.add_argument('--epochs',type=int,default=80)
    p.add_argument('--lr',type=float,default=.001)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(2032)
    provenance=json.loads((args.cache/'metadata.json').read_text())
    if not provenance.get('runtime'):
        raise ValueError('Cache extraction incomplete')
    if digest(args.checkpoint)!=provenance['checkpoint_sha256']:
        raise ValueError('Wrong reference checkpoint')
    state=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    train=load_rows(args.cache/'train.jsonl.gz')
    tune=load_rows(args.cache/'tune.jsonl.gz')
    clean=[r for r in tune if r['quality']==0]
    if {r['subject'] for r in train} & {r['subject'] for r in tune}:
        raise ValueError('Development split overlap')
    tx,ty,tref=tensor_data(train)
    known=ty>=0
    tx,ty,tref=tx[known],ty[known],tref[known]
    vx,vy,vref=tensor_data(clean)
    all_x,_,all_ref=tensor_data(tune)
    bias=torch.tensor(state['config'].get('coverage_bias',[0.]*3))
    network=load_head(state)
    baseline=coverage_metric(vy,vref)
    # Verify CPU FP16 replay of the cached raw outputs before selecting heads.
    replay32=infer_head(network,all_x,bias,False)
    try:
        replay16=infer_head(network,all_x,bias,True)
        half_agreement=(replay16.argmax(-1)==all_ref.argmax(-1)).float().mean().item()
    except RuntimeError:
        replay16=None
        half_agreement=-1
    full_agreement=(replay32.argmax(-1)==all_ref.argmax(-1)).float().mean().item()
    half=half_agreement>=full_agreement
    counts=torch.bincount(ty,minlength=3).float()
    weights=(counts.sum()/(3*counts.clamp_min(1))).sqrt()
    weights=weights/weights.mean()
    config={**state['config'],'size':320,'count':40,'threshold':.1,'gap':0,'mode':'baseline'}
    unchanged_proposals=[proposals(r,config) for r in tune]
    base_metrics=metrics(tune,unchanged_proposals)
    summary=dict(baseline=base_metrics, replay=dict(fp32_agreement=full_agreement,fp16_agreement=half_agreement,
                 selected_precision='fp16' if half else 'fp32',
                 fp16_max_logit_delta=float((replay16-all_ref).abs().max()) if replay16 is not None else None),
                 train_subjects=len(provenance['splits']['train']),tune_subjects=len(provenance['splits']['tune']),
                 train_rows=len(train),tune_rows=len(tune),train_support=counts.long().tolist(),weights=weights.tolist(),
                 head_parameters=sum(p.numel() for p in network.parameters()),epochs=args.epochs,lr=args.lr,seed=2032,
                 config=config,reference_sha256=digest(args.checkpoint),cache_metadata_sha256=digest(args.cache/'metadata.json'),arms={})
    print('baseline',baseline,'replay',summary['replay'],'training support',summary['train_support'],flush=True)
    chosen=None
    for arm in ARMS:
        started=perf_counter()
        net=load_head(state)
        optimizer=torch.optim.AdamW(net.parameters(),lr=args.lr,weight_decay=.001)
        order=torch.Generator().manual_seed(2032)
        best=(rank(baseline),0,copy.deepcopy(net.state_dict()),baseline)
        history=[]
        for epoch in range(1,args.epochs+1):
            net.train()
            losses=[]
            for i in torch.randperm(len(tx),generator=order).split(128):
                optimizer.zero_grad(set_to_none=True)
                logits=net(tx[i])+bias
                loss=criterion(logits,ty[i],tref[i],weights,arm)
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
            if epoch%5==0 or epoch==args.epochs:
                output=infer_head(net,vx,bias,half)
                measure=coverage_metric(vy,output)
                history.append(dict(epoch=epoch,loss=float(np.mean(losses)),coverage=measure))
                if rank(measure)>best[0]:
                    best=(rank(measure),epoch,copy.deepcopy(net.state_dict()),measure)
        net.load_state_dict(best[2])
        logits=infer_head(net,all_x,bias,half) if best[1] else all_ref
        candidate_rows=[{**r,'coverage_prediction':z.argmax(-1).tolist()} for r,z in zip(tune,logits)]
        candidate_metrics=metrics(candidate_rows,unchanged_proposals)
        checkpoint=args.output/f'{arm}.pt'
        save_checkpoint(state,net,checkpoint)
        predictions=args.output/f'{arm}-tune.jsonl.gz'
        write_predictions(tune,logits,predictions)
        summary['arms'][arm]=dict(selected_epoch=best[1],tune=candidate_metrics,checkpoint=str(checkpoint),
                                  checkpoint_sha256=digest(checkpoint),predictions=str(predictions),history=history,
                                  seconds=perf_counter()-started)
        if chosen is None or best[0]>chosen[0]:
            chosen=(best[0],arm)
        print(arm,'selected epoch',best[1],'coverage',candidate_metrics['coverage'],flush=True)
        (args.output/'results.json').write_text(json.dumps(summary,indent=2))
    summary['selected']=chosen[1]
    (args.output/'results.json').write_text(json.dumps(summary,indent=2))
    print('selected',summary['selected'],flush=True)


if __name__=='__main__':
    main()
