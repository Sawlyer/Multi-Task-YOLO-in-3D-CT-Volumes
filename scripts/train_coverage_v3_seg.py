"""Train a tiny pixel-supervised decoder on the frozen YOLO neck cache."""
import argparse
import copy
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from prjiav.coverage_v3_seg import FaceMaskHead,segmentation_loss,segmentation_metrics
from scripts.coverage_v2_cache import digest


def load(directory,device):
    paths=[];total=0
    for path in sorted(directory.glob('*.npz')):
        with np.load(path,allow_pickle=False) as data:
            if 'skipped' in data:continue
            total+=len(data['mask']);paths.append(path)
    if not paths:raise ValueError('No annotated slices')
    with np.load(paths[0],allow_pickle=False) as first:
        arrays={k:torch.empty((total,*first[k].shape[1:]),dtype=torch.from_numpy(first[k]).dtype,device=device) for k in ('p3','p4','p5','mask','known')}
    cursor=0
    for path in paths:
        with np.load(path,allow_pickle=False) as data:
            count=len(data['mask'])
            for k,v in arrays.items():v[cursor:cursor+count].copy_(torch.from_numpy(np.ascontiguousarray(data[k])))
            cursor+=count
    return arrays,len(paths)


@torch.inference_mode()
def evaluate(model,data,batch):
    model.eval();pred=[]
    for inds in torch.arange(len(data['mask']),device='cuda').split(batch):
        with torch.autocast('cuda'):
            logits=model(tuple(data[k][inds] for k in ('p3','p4','p5')))
        pred.append(logits.float())
    logits=torch.cat(pred)
    return segmentation_metrics(logits,data['mask'],data['known'])


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('cache',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--epochs',type=int,default=18);p.add_argument('--batch',type=int,default=128);p.add_argument('--widths',nargs='+',type=int,default=[24,32]);args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2);device=torch.device('cuda')
    meta=json.loads((args.cache/'metadata.json').read_text())
    if 'runtime' not in meta:raise ValueError('Incomplete spatial cache')
    train,train_subjects=load(args.cache/'train',device);tune,tune_subjects=load(args.cache/'tune',device)
    report=dict(train_subjects=train_subjects,tune_subjects=tune_subjects,train_planes=len(train['mask']),tune_planes=len(tune['mask']),
                cache_sha256=digest(args.cache/'metadata.json'),checkpoint_sha256=meta['checkpoint_sha256'],epochs=args.epochs,batch=args.batch,seed=2045,arms={})
    print('loaded',len(train['mask']),len(tune['mask']),'GPU MiB',torch.cuda.memory_allocated()/2**20,flush=True)
    for width in args.widths:
        torch.manual_seed(2045);model=FaceMaskHead(width).cuda();optimizer=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,args.epochs,eta_min=.0002);scaler=torch.amp.GradScaler('cuda')
        order=torch.Generator(device=device);order.manual_seed(2045)
        best=None;history=[];started=perf_counter();torch.cuda.reset_peak_memory_stats()
        for epoch in range(1,args.epochs+1):
            model.train();losses=[]
            for ids in torch.randperm(len(train['mask']),generator=order,device=device).split(args.batch):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda'):
                    logits=model(tuple(train[k][ids] for k in ('p3','p4','p5')))
                    loss=segmentation_loss(logits,train['mask'][ids],train['known'][ids])
                scaler.scale(loss).backward();scaler.unscale_(optimizer);torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
                scaler.step(optimizer);scaler.update();losses.append(loss.detach())
            scheduler.step()
            if epoch%2==0 or epoch==args.epochs:
                metrics=evaluate(model,tune,args.batch);score=.75*metrics['mean_dice']+.25*np.mean(metrics['presence_f1'])
                history.append(dict(epoch=epoch,loss=float(torch.stack(losses).mean()),metrics=metrics,score=float(score)))
                if best is None or score>best[0]:
                    best=(float(score),epoch,copy.deepcopy(model.state_dict()),metrics)
                    torch.save(dict(width=width,model={k:v.detach().cpu() for k,v in best[2].items()},epoch=epoch,checkpoint_sha256=meta['checkpoint_sha256']),args.output/f'mask{width}.pt')
                print('mask',width,epoch,'dice',round(metrics['mean_dice'],4),'presence',round(float(np.mean(metrics['presence_f1'])),4),flush=True)
        report['arms'][str(width)]=dict(best_epoch=best[1],metrics=best[3],score=best[0],parameters=sum(p.numel() for p in model.parameters()),
            history=history,seconds=perf_counter()-started,peak_mib=torch.cuda.max_memory_allocated()/2**20,sha256=digest(args.output/f'mask{width}.pt'))
        (args.output/'results.json').write_text(json.dumps(report,indent=2));del model,optimizer;torch.cuda.empty_cache()
    report['selected']=max(report['arms'],key=lambda name:report['arms'][name]['score']);(args.output/'results.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':main()
