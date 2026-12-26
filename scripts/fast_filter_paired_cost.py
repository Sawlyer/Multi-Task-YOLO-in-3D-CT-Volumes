"""Pair processing times on the same loaded CT, randomizing model order."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from prjiav.dense_model import DenseModel, component_boxes, windows
from prjiav.fast_filter import SliceLocalizer, HUFilter, coverage_rule, assemble
from prjiav.hu_reference import intensity_features
from prjiav.infer import load_volume
from prjiav.joint_yolo import JointYOLO, sampled_input, decode
from prjiav.resampling import resample_hu


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("source","partitions","workspace","output"):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    p=args.workspace
    r=p/"fast-filter-v1"
    torch.set_num_threads(2)
    subjects=json.loads(args.partitions.read_text())["subjects"]["holdout"]
    hu=HUFilter(p/"hu-wide-2027/model.pt")
    models={}
    for name,weights,config in [
        ("nano_amos_24",p/"external/previous-weights/bestYOLOV11n.pt",r/"shared-heads/config.json"),
        ("nano_amos_48",p/"external/previous-weights/bestYOLOV11n.pt",r/"study-v2/pipeline-config.json"),
        ("nano_adapte_24",r/"transfer-n/weights/best.pt",r/"finetune/transfer-fast-config.json")]:
        detector=SliceLocalizer(weights)
        settings=json.loads(config.read_text())
        def locate(ct,detector=detector,settings=settings):
            proposals=detector.locate(ct,settings)
            [coverage_rule(v) for v in proposals]
            hu.predict(ct)
        models[name]=locate
    for name,path in [("dense96",p/"external/dense-matched-run/model.pt"),
                      ("dense128",p/"reunion/linear-128-dense/model.pt")]:
        checkpoint=torch.load(path,map_location="cpu",weights_only=True)
        model=DenseModel().cuda().to(memory_format=torch.channels_last_3d).eval()
        model.load_state_dict(checkpoint["model"])
        @torch.inference_mode()
        def locate(ct,model=model,checkpoint=checkpoint):
            resized=resample_hu(ct,checkpoint["shape_xyz"],checkpoint.get("resampling","linear"))
            inp=windows(torch.from_numpy(np.rint(resized).astype(np.int16).transpose(2,1,0).copy())[None].cuda()).contiguous(memory_format=torch.channels_last_3d)
            with torch.autocast("cuda"):
                logits=model(inp)
            boxes,scores,detected=component_boxes(logits.float().sigmoid()[0].cpu().numpy(),checkpoint["threshold"])
            [(bool(detected[i]),float(scores[i]),float(min(boxes[i,2],1-boxes[i,5]))) for i in range(len(boxes))]
            hu.predict(ct)
        models[name]=locate
    joint_path=r/"joint-end-to-end-v2/joint.pt"
    if joint_path.exists():
        state=torch.load(joint_path,map_location="cpu",weights_only=True)
        model=JointYOLO(r/"transfer-n/weights/best.pt",state.get("variant",1)).cuda().eval()
        model.load_state_dict(state["model"])
        @torch.inference_mode()
        def locate(ct,model=model,state=state):
            cfg=state["config"]
            gray,_=sampled_input(ct,cfg["size"],cfg["count"])
            x=ct.ravel(order="K")
            raw=(torch.tensor(intensity_features(x[::max(1,x.size//80000)]))-state["hu_mean"])/state["hu_scale"]
            with torch.autocast("cuda"):
                prediction,c,q=model(torch.from_numpy(gray)[None].cuda(),raw[None].cuda())
            rows=decode(prediction,cfg["count"],cfg["size"])
            [assemble(v,cfg["count"],cfg["threshold"],cfg["gap"]) for v in rows]
            c.softmax(-1).cpu();q.softmax(-1).cpu()
        models["joint_12"]=locate
    warm,_=load_volume(args.source/subjects[0]/"ct.nii.gz")
    for f in models.values():
        f(warm)
    del warm
    torch.cuda.synchronize()
    rng=np.random.default_rng(2033)
    records={k:[] for k in models}
    loaded=[]
    for subject in subjects:
        start=perf_counter()
        ct,_=load_volume(args.source/subject/"ct.nii.gz")
        loaded.append((perf_counter()-start)*1000)
        for key in rng.permutation(list(models)):
            torch.cuda.synchronize()
            start=perf_counter()
            models[key](ct)
            torch.cuda.synchronize()
            records[key].append((perf_counter()-start)*1000)
    result={"subjects":len(subjects),"load_ms_p50_p95":np.percentile(loaded,[50,95]).tolist(),
            "processing_ms_p50_p95":{k:np.percentile(v,[50,95]).tolist() for k,v in records.items()},
            "total_ms_p50_p95":{k:np.percentile(np.asarray(v)+loaded,[50,95]).tolist() for k,v in records.items()},
            "seed":2033,"note":"All models resident; standalone memory measured separately"}
    args.output.write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    main()
