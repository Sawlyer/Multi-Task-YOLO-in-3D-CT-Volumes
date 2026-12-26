"""Tune a higher-context joint YOLO with transferred detection and auxiliary heads."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from prjiav.joint_yolo import JointYOLO
from prjiav.train import f1
from scripts.joint_yolo_study import prepare, batch, predict, ap


def metrics(rows, config):
    clean = [r for r in rows if r[0]["quality"] == 0]
    intensity = [r for r in rows if r[0]["original"] or r[0]["quality"] != 0]
    coverage = f1(np.array([r[0]["cover"] for r in clean]).ravel(),
                  np.array([r[2] for r in clean]).ravel(), range(3))
    hu = f1(np.array([r[0]["quality"] for r in intensity]),
            np.array([r[3] for r in intensity]), range(5))
    return {"ap3d": ap(rows, config["threshold"], config["gap"], config["count"]),
            "coverage": coverage, "hu": hu}


def choose(rows, count):
    _, threshold, gap = max((ap(rows,t,g,count)["0.5"]["mean"],t,g)
                            for t in (.05,.1,.15,.2,.3,.4,.5) for g in (0,1,2))
    return {"size": 320, "count": count, "threshold": threshold, "gap": gap}


def rank(result):
    return .5*result["ap3d"]["0.5"]["mean"]+.25*result["coverage"]["macro"]+.25*result["hu"]["macro"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source","partitions","base","previous","output"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--subjects",type=int,default=128)
    parser.add_argument("--epochs",type=int,default=8)
    parser.add_argument("--count",type=int,default=24)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(2032)
    torch.set_num_threads(2)
    device=torch.device("cuda")
    split=json.loads(args.partitions.read_text())["subjects"]
    rng=np.random.default_rng(2032)
    subjects=sorted(rng.choice(split["train"],args.subjects,replace=False).tolist())
    old=torch.load(args.previous,map_location="cpu",weights_only=True)
    mean,scale=old["hu_mean"],old["hu_scale"]
    # Keep the original holdout scenario generator and seed.
    tune=prepare(args.source,split["tune"],"tune",count=args.count)
    train=prepare(args.source,subjects,"train",count=args.count)
    counts=torch.bincount(torch.tensor([c["cover"] for c in train]).flatten().clamp_min(0),minlength=3).float()
    cover_weight=(counts.sum()/(3*counts.clamp_min(1))).sqrt().cuda()
    qcount=torch.bincount(torch.tensor([c["quality"] for c in train]),minlength=5).float()
    quality_weight=(qcount.sum()/(5*qcount.clamp_min(1))).sqrt().cuda()
    # Start with the fine-tuned detector, not the detector degraded by the 12-slice pilot.
    model=JointYOLO(args.base,2).cuda()
    model.auxiliary.load_state_dict({k.removeprefix("auxiliary."):v for k,v in old["model"].items() if k.startswith("auxiliary.")})
    model.visual_norm.load_state_dict({k.removeprefix("visual_norm."):v for k,v in old["model"].items() if k.startswith("visual_norm.")})
    opt=torch.optim.AdamW([
        {"params":[p for p in model.detector.parameters() if p.requires_grad],"lr":3e-5},
        {"params":model.auxiliary.shared.parameters(),"lr":8e-4},
        {"params":model.visual_norm.parameters(),"lr":8e-4},
        {"params":model.auxiliary.coverage.parameters(),"lr":8e-4},
        {"params":model.auxiliary.hu.parameters(),"lr":1e-4}])
    scaler=torch.amp.GradScaler("cuda")
    best=-1
    history=[]
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(1,args.epochs+1):
        started=perf_counter()
        model.train()
        for layer in model.detector.model[:10]: layer.eval()
        losses=[]
        for i in torch.randperm(len(train)):
            case=train[i]
            gray,hu,target=batch(case,mean,scale,device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda"):
                p,c,q=model(gray,hu)
                det=model.detector.loss(target,p)[0].sum()/gray.shape[1]
                cover=nn.functional.cross_entropy(c[0],torch.tensor(case["cover"],device=device),
                                                   weight=cover_weight,ignore_index=-1)
                qual=nn.functional.cross_entropy(q,torch.tensor([case["quality"]],device=device),weight=quality_weight)
                loss=det+.8*cover+.35*qual
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(float(loss.detach()))
        record={"epoch":epoch,"loss":float(np.mean(losses)),"seconds":perf_counter()-started}
        if epoch%2==0 or epoch==args.epochs:
            rows=predict(model,tune,mean,scale,device)
            config=choose(rows,args.count)
            result=metrics(rows,config)
            record["tune"]=result
            val=rank(result)
            print("validation",epoch,result["ap3d"]["0.5"]["mean"],result["coverage"]["macro"],result["hu"]["macro"],flush=True)
            if val>best:
                best=val
                torch.save({"model":model.state_dict(),"hu_mean":mean,"hu_scale":scale,"variant":2,
                            "config":config,"epoch":epoch},args.output/"joint.pt")
        history.append(record)
        (args.output/"history.json").write_text(json.dumps(history,indent=2))
    peak=torch.cuda.max_memory_allocated()/2**20
    state=torch.load(args.output/"joint.pt",map_location="cpu",weights_only=True)
    model.load_state_dict(state["model"])
    del train,tune
    held=prepare(args.source,split["holdout"],"holdout",count=args.count)
    rows=predict(model,held,mean,scale,device)
    report={"config":state["config"],"epoch":state["epoch"],"subjects":{"train":len(subjects),"tune":25,"holdout":60},
            "training_peak_mib":peak,"held":metrics(rows,state["config"])}
    # A no-training comparison isolates the change in slice count.
    model.load_state_dict(old["model"])
    old24={**old["config"],"count":args.count}
    report["previous_at_new_count"]=metrics(predict(model,held,mean,scale,device),old24)
    (args.output/"results.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    main()
