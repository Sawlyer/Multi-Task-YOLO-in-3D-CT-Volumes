"""Compare detection-only versus joint end-to-end neck/heads on identical native cases."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import nibabel as nib
import numpy as np
import torch
from torch import nn

from prjiav.audit import mask_geometry
from prjiav.cohort import ORGANS
from prjiav.corruptions import perturb_intensity
from prjiav.fast_filter import assemble
from prjiav.hu_reference import intensity_features
from prjiav.joint_yolo import JointYOLO, sampled_input, decode
from prjiav.train import detection_metrics, iou3d, f1
from scripts.shared_filter_heads import transformations


def prepare(source, subjects, group, size=320,count=12):
    cases=[]
    for subject in subjects:
        folder=source/subject
        img=nib.as_closest_canonical(nib.load(folder/"ct.nii.gz"))
        ct=img.get_fdata(dtype=np.float32)
        masks=[]
        for organ in ORGANS:
            mask=nib.as_closest_canonical(nib.load(folder/"segmentations"/f"{organ}.nii.gz"))
            if mask.shape!=ct.shape or not np.allclose(mask.affine,img.affine):
                raise ValueError("Incompatible CT/mask grids")
            masks.append(np.asarray(mask.dataobj)!=0)
        depth=ct.shape[2]
        rng=np.random.default_rng([2032,int(subject[1:])])
        remove=int(depth*rng.choice([.25,.4]))
        cut=(remove,depth) if rng.integers(2) else (0,depth-remove)
        variants=[(0,depth,0,{},True),(cut[0],cut[1],0,{},False)]
        if group!="train":
            cut2=int(depth*.55)
            variants.append((0,depth-cut2,0,{},False))
        params=transformations(rng,group=="holdout")
        chosen=rng.choice(4,2,replace=False) if group=="train" else range(4)
        variants.extend((0,depth,int(i)+1,params[i],False) for i in chosen)
        for start,stop,quality,corruption,original in variants:
            crop=ct[:,:,start:stop]
            transform=(lambda v:perturb_intensity(v,**corruption)) if corruption else None
            gray,indices=sampled_input(crop,size,count,transform)
            ix,cls,coords,cover,boxes,present=[],[],[],[],[],[]
            width,height,_=crop.shape
            for organ,mask in enumerate(masks):
                cropped=mask[:,:,start:stop]
                total=mask.sum(); kept=cropped.sum()
                cover.append(-1 if not total else 2 if not kept else 0 if kept==total else 1)
                g=mask_geometry(cropped)
                present.append(1 if kept else -1)
                boxes.append((np.array(g["box_voxel_half_open"])/crop.shape).ravel() if kept else np.zeros(6))
                for plane,z in enumerate(indices):
                    xx,yy=np.nonzero(cropped[:,:,z])
                    if not len(xx): continue
                    x0,x1=xx.min(),xx.max()+1;y0,y1=yy.min(),yy.max()+1
                    coords.append([1-(y0+y1)/(2*height),1-(x0+x1)/(2*width),(y1-y0)/height,(x1-x0)/width])
                    ix.append(plane);cls.append(organ)
            values=crop.ravel(order="K")
            sample=values[::max(1,values.size//80000)]
            raw=intensity_features(transform(sample) if transform else sample)
            cases.append(dict(gray=gray,hu=raw,batch_idx=ix,cls=cls,bboxes=coords,cover=cover,
                              quality=quality,boxes=boxes,present=present,original=original,subject=subject))
        print("prepare",group,subject,flush=True)
    return cases


def batch(case,mean,scale,device):
    gray=torch.from_numpy(case["gray"])[None].to(device)
    hu=(torch.from_numpy(case["hu"])-mean)/scale
    target={"img":gray.reshape(-1,1,*gray.shape[-2:]).float().expand(-1,3,-1,-1)/255.,
            "batch_idx":torch.tensor(case["batch_idx"],dtype=torch.float32,device=device),
            "cls":torch.tensor(case["cls"],dtype=torch.float32,device=device).reshape(-1,1),
            "bboxes":torch.tensor(case["bboxes"],dtype=torch.float32,device=device).reshape(-1,4)}
    return gray,hu[None].to(device),target


@torch.inference_mode()
def predict(model,cases,mean,scale,device,config=None):
    model.eval()
    config=config or {}
    rows=[]
    for case in cases:
        gray,hu,_=batch(case,mean,scale,device)
        with torch.autocast(device.type,enabled=device.type=="cuda"):
            p,c,q=model(gray,hu)
        if "coverage_bias" in config:
            c=c+torch.tensor(config["coverage_bias"],device=device)
        if "hu_bias" in config:
            q=q+torch.tensor(config["hu_bias"],device=device)
        rows.append((case,decode(p,gray.shape[1],gray.shape[-1]),c.argmax(-1)[0].cpu().numpy(),int(q.argmax(-1))))
    return rows


def ap(rows,threshold,gap,count):
    present,overlap,scores,detected=[],[],[],[]
    for case,records,_,_ in rows:
        if not case["original"]: continue
        proposals=[assemble(r,count,threshold,gap) for r in records]
        boxes=np.array([p["box"] if p else np.zeros(6) for p in proposals])
        present.append(case["present"]);overlap.append(iou3d(boxes,np.asarray(case["boxes"])))
        scores.append([p["score"] if p else 0 for p in proposals]);detected.append([p is not None for p in proposals])
    return detection_metrics(np.array(present),np.array(scores),np.array(overlap),np.array(detected))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("source","partitions","base","output"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--variant",type=int,choices=(1,2),default=1)
    parser.add_argument("--epochs",type=int,default=3)
    parser.add_argument("--hu-init",type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    device=torch.device("cuda")
    parts=json.loads(args.partitions.read_text())["subjects"]
    rng=np.random.default_rng(2032)
    groups={"train":prepare(args.source,sorted(rng.choice(parts["train"],64,replace=False)),"train"),
            "tune":prepare(args.source,parts["tune"],"tune"),
            "holdout":prepare(args.source,parts["holdout"],"holdout")}
    raw=torch.tensor(np.stack([c["hu"] for c in groups["train"]]))
    mean,scale=raw.mean(0),raw.std(0).clamp_min(.01)
    prior=None
    if args.hu_init:
        prior=torch.load(args.hu_init,map_location="cpu",weights_only=True)
        mean,scale=prior["center"],prior["scale"]
    cover=torch.tensor([c["cover"] for c in groups["train"]])
    quality=torch.tensor([c["quality"] for c in groups["train"]])
    counts=torch.bincount(cover[cover>=0],minlength=3).float()
    cover_weight=(counts.sum()/(3*counts.clamp_min(1))).cuda() if args.variant==2 else None
    qcount=torch.bincount(quality,minlength=5).float()
    quality_weight=(qcount.sum()/(5*qcount.clamp_min(1))).cuda() if args.variant==2 else None
    result={}
    for joint in (False,True):
        torch.manual_seed(2032)
        model=JointYOLO(args.base,args.variant)
        if prior is not None:
            with torch.no_grad():
                model.auxiliary.hu[0].weight.zero_()
                model.auxiliary.hu[0].weight[:,32:].copy_(prior["model"]["0.weight"])
                model.auxiliary.hu[0].bias.copy_(prior["model"]["0.bias"])
                model.auxiliary.hu[2].load_state_dict({"weight":prior["model"]["2.weight"],"bias":prior["model"]["2.bias"]})
        model.cuda()
        if args.variant==2:
            opt=torch.optim.AdamW([{"params":[p for p in model.detector.parameters() if p.requires_grad],"lr":1e-4},
                {"params":model.auxiliary.shared.parameters(),"lr":2e-3},
                {"params":model.visual_norm.parameters(),"lr":2e-3},
                {"params":model.auxiliary.coverage.parameters(),"lr":2e-3},
                {"params":model.auxiliary.hu.parameters(),"lr":3e-4}])
        else:
            opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-4)
        scaler=torch.amp.GradScaler("cuda")
        history=[]
        torch.cuda.reset_peak_memory_stats()
        for epoch in range(1,args.epochs+1):
            start=perf_counter()
            model.train()
            # Keep the frozen early backbone's running statistics unchanged.
            for layer in model.detector.model[:10]: layer.eval()
            losses=[]
            for i in torch.randperm(len(groups["train"])):
                case=groups["train"][i]
                gray,hu,target=batch(case,mean,scale,device)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda"):
                    p,c,q=model(gray,hu)
                    det=model.detector.loss(target,p)[0].sum()/gray.shape[1]
                    loss=det
                    if joint:
                        coverage=torch.tensor(case["cover"],device=device)
                        quality=torch.tensor([case["quality"]],device=device)
                        loss=loss+.5*nn.functional.cross_entropy(c[0],coverage,weight=cover_weight,ignore_index=-1)+.5*nn.functional.cross_entropy(q,quality,weight=quality_weight)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                losses.append(float(loss.detach()))
            history.append({"epoch":epoch,"loss":float(np.mean(losses)),"seconds":perf_counter()-start})
            print("joint",joint,"epoch",epoch,history[-1],flush=True)
        peak=torch.cuda.max_memory_allocated()/2**20
        tune=predict(model,groups["tune"],mean,scale,device)
        _,threshold,gap=max((ap(tune,t,g,12)["0.5"]["mean"],t,g) for t in (.05,.1,.2,.3,.4,.5) for g in (0,1))
        name="joint" if joint else "detection-only"
        state={"model":model.state_dict(),"hu_mean":mean,"hu_scale":scale,"variant":args.variant,
               "config":{"size":320,"count":12,"threshold":threshold,"gap":gap}}
        torch.save(state,args.output/f"{name}.pt")
        held=predict(model,groups["holdout"],mean,scale,device)
        metrics={"ap3d":ap(held,threshold,gap,12),"history":history,"config":state["config"],"training_peak_mib":peak}
        if joint:
            clean=[r for r in held if r[0]["quality"]==0]
            intensity=[r for r in held if r[0]["original"] or r[0]["quality"]!=0]
            metrics["coverage"]=f1(np.array([r[0]["cover"] for r in clean]).ravel(),np.array([r[2] for r in clean]).ravel(),range(3))
            metrics["hu"]=f1(np.array([r[0]["quality"] for r in intensity]),np.array([r[3] for r in intensity]),range(5))
        result[name]=metrics
        (args.output/"results.json").write_text(json.dumps(result,indent=2))
        print(name,metrics["ap3d"]["0.5"]["mean"],flush=True)
        del model
        torch.cuda.empty_cache()


if __name__=="__main__":
    main()
