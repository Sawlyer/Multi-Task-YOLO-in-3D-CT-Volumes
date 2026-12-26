"""Select a lightweight weight interpolation without opening the confirmation set."""
import argparse
import json
from pathlib import Path

import torch

from prjiav.joint_yolo import JointYOLO
from scripts.improve_joint_filter import choose, metrics, rank
from scripts.joint_yolo_study import prepare,predict


def blend(old,new,alpha):
    if old.is_floating_point():
        return torch.lerp(old.float(),new.float(),alpha).to(old.dtype)
    return new if alpha>=.5 else old


def candidate(previous,trained,hu,detector_alpha,aux_alpha,hu_alpha):
    state={}
    for key,value in previous.items():
        alpha=detector_alpha if key.startswith("detector.") else aux_alpha
        state[key]=blend(value,trained[key],alpha)
    if hu_alpha<1:
        anchor=torch.zeros_like(state["auxiliary.hu.0.weight"])
        anchor[:,32:]=hu["0.weight"]
        replacements={"auxiliary.hu.0.weight":anchor,"auxiliary.hu.0.bias":hu["0.bias"],
                      "auxiliary.hu.2.weight":hu["2.weight"],"auxiliary.hu.2.bias":hu["2.bias"]}
        for key,value in replacements.items():
            state[key]=blend(value,state[key],hu_alpha)
    return state


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("source","partitions","base","previous","trained","hu","output"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    device=torch.device("cuda")
    old=torch.load(args.previous,map_location="cpu",weights_only=True)
    new=torch.load(args.trained,map_location="cpu",weights_only=True)
    hu=torch.load(args.hu,map_location="cpu",weights_only=True)
    assert torch.allclose(old["hu_mean"],hu["center"]) and torch.allclose(old["hu_scale"],hu["scale"])
    split=json.loads(args.partitions.read_text())["subjects"]
    cases=prepare(args.source,split["tune"],"tune",count=24)
    model=JointYOLO(args.base,2).cuda().eval()
    options=[]
    states=[]
    for weights in ((0.,0.,1.),(1.,1.,1.),(0.,1.,.25),(.5,1.,.25),(.5,.5,.5),(1.,1.,.25)):
        state=candidate(old["model"],new["model"],hu["model"],*weights)
        model.load_state_dict(state)
        rows=predict(model,cases,old["hu_mean"],old["hu_scale"],device)
        config=choose(rows,24)
        result=metrics(rows,config)
        options.append({"weights":weights,"config":config,"tune":result})
        states.append(state)
        print(weights,result["ap3d"]["0.5"]["mean"],result["coverage"]["macro"],result["hu"]["macro"],flush=True)
    ref=options[0]["tune"]
    eligible=[i for i,r in enumerate(options)
              if r["tune"]["hu"]["macro"]>=ref["hu"]["macro"]-.005
              and r["tune"]["coverage"]["macro"]>=ref["coverage"]["macro"]-.005]
    best=max(eligible,key=lambda i:rank(options[i]["tune"]))
    chosen=options[best]
    torch.save({"model":states[best],"hu_mean":old["hu_mean"],"hu_scale":old["hu_scale"],"variant":2,
                "config":chosen["config"],"mix":chosen["weights"]},args.output/"joint.pt")
    (args.output/"results.json").write_text(json.dumps({"selected":chosen,"candidates":options},indent=2))


if __name__=="__main__":
    main()
