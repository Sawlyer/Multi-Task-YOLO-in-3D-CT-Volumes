"""Fit small auxiliary logit offsets on the tuning partition only."""
import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import torch

from prjiav.joint_yolo import JointYOLO
from prjiav.train import f1
from scripts.joint_yolo_study import prepare,batch


@torch.inference_mode()
def logits(model,cases,state):
    cover,hu,ctarget,qtarget=[],[],[],[]
    for case in cases:
        gray,x,_=batch(case,state["hu_mean"],state["hu_scale"],torch.device("cuda"))
        with torch.autocast("cuda"):
            _,c,q=model(gray,x)
        if case["quality"]==0:
            cover.append(c[0].float().cpu().numpy())
            ctarget.append(case["cover"])
        if case["original"] or case["quality"]!=0:
            hu.append(q[0].float().cpu().numpy())
            qtarget.append(case["quality"])
    return tuple(map(np.asarray,(cover,hu,ctarget,qtarget)))


def choose(values,target,candidates):
    def metric(bias):
        prediction=(values+np.asarray(bias)).argmax(-1)
        return f1(target.ravel(),prediction.ravel(),range(values.shape[-1]))["macro"]
    options=[(metric(b),-sum(abs(x) for x in b),b) for b in candidates]
    best=max(options)
    return list(best[2]),best[0],metric([0.]*values.shape[-1])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("source","partitions","base","checkpoint","output"):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    state=torch.load(args.checkpoint,map_location="cpu",weights_only=True)
    model=JointYOLO(args.base,state.get("variant",1)).cuda().eval()
    model.load_state_dict(state["model"])
    subjects=json.loads(args.partitions.read_text())["subjects"]["tune"]
    cases=prepare(args.source,subjects,"tune",count=state["config"]["count"])
    c,q,ct,qt=logits(model,cases,state)
    cb,cs,cbas=choose(c,ct,[(0.,a,b) for a,b in product((-.5,-.25,0.,.25,.5),repeat=2)])
    qb,qs,qbas=choose(q,qt,[(a,0.,0.,0.,0.) for a in (-.5,-.25,0.,.25,.5)])
    state["config"].update(coverage_bias=cb,hu_bias=qb)
    torch.save(state,args.output/"joint.pt")
    report={"config":state["config"],"tune_coverage_before":cbas,"tune_coverage_after":cs,
            "tune_hu_before":qbas,"tune_hu_after":qs,"subjects":len(subjects)}
    (args.output/"results.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    main()
