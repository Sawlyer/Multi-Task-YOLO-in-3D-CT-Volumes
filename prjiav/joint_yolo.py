"""YOLO with trainable shared detection/coverage/HU feature path."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from prjiav.annotations import physical_box
from prjiav.cohort import ORGANS
from prjiav.fast_filter import SharedHeads, input_slice, native_box, assemble
from prjiav.hu_reference import CLASSES, intensity_features
from prjiav.infer import load_volume


def sampled_input(volume, size, count, transform=None):
    indices=np.floor((np.arange(count)+.5)*volume.shape[2]/count).astype(int).clip(0,volume.shape[2]-1)
    planes=[]
    for z in indices:
        p=volume[:,:,z]
        if transform: p=transform(p)
        gray=input_slice(p,"flip")[:,:,0]
        planes.append(cv2.resize(gray,(size,size),interpolation=cv2.INTER_LINEAR))
    return np.stack(planes),indices


class JointYOLO(nn.Module):
    def __init__(self, base_checkpoint, variant=1):
        super().__init__()
        from ultralytics import YOLO
        from ultralytics.cfg import get_cfg
        self.detector=YOLO(str(base_checkpoint)).model.float()
        self.detector.args=get_cfg(overrides=self.detector.args)
        if tuple(self.detector.names.values())!=ORGANS:
            raise ValueError("Expected the adapted four-organ YOLO checkpoint")
        # Preserve early visual filters and update the shared neck/detector.
        for p in self.detector.parameters():
            p.requires_grad_(True)
        for layer in self.detector.model[:10]:
            for p in layer.parameters(): p.requires_grad_(False)
        self.variant=variant
        self.auxiliary=SharedHeads(512,123,10 if variant==2 else 4)
        self.visual_norm=nn.LayerNorm(512) if variant==2 else nn.Identity()
        self.feature=None
        self.detector.model[-2].register_forward_hook(self._capture)

    def _capture(self,_,__,value):
        self.feature=value.float().mean((2,3))

    def forward(self, gray, hu):
        b,s,h,w=gray.shape
        imgs=gray.reshape(b*s,1,h,w).float().expand(-1,3,-1,-1)/255.
        predictions=self.detector(imgs)
        visual=self.feature.reshape(b,s,-1)
        pooled=self.visual_norm(torch.cat((visual.mean(1),visual.max(1).values),dim=1))
        geometry=torch.eye(4,device=gray.device)[None].expand(b,-1,-1)
        if self.variant==2:
            maps=predictions if self.detector.training else predictions[1]
            confidence=torch.stack([x[:,-4:].float().sigmoid().amax((2,3)) for x in maps]).amax(0)
            confidence=confidence.reshape(b,s,4).transpose(1,2)
            position=torch.linspace(0,1,s,device=gray.device)
            mass=confidence.sum(-1).clamp_min(1e-6)
            center=(confidence*position).sum(-1)/mass
            variance=(confidence*(position-center[...,None]).square()).sum(-1)/mass
            cues=torch.stack((confidence.amax(-1),confidence.mean(-1),
                     torch.maximum(confidence[...,0],confidence[...,-1]),center,variance,
                     torch.sigmoid((confidence-.2)*10).mean(-1)),dim=-1)
            geometry=torch.cat((cues,geometry),dim=-1)
        coverage,quality=self.auxiliary(pooled,geometry,hu)
        return predictions,coverage,quality


@torch.inference_mode()
def decode(prediction,count,size):
    from ultralytics.utils.nms import non_max_suppression
    results=non_max_suppression(prediction,conf_thres=.01,iou_thres=.7,max_det=20,nc=4)
    organs=[[] for _ in ORGANS]
    for z,rows in enumerate(results):
        if z>=count: raise ValueError("Expected one CT in decoding")
        for x0,y0,x1,y1,score,label in rows.cpu().tolist():
            box=native_box([x0/size,y0/size,x1/size,y1/size],"flip")
            organs[int(label)].append((z,score,box))
    return organs


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("source","base","joint"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--device",default="cuda")
    args=parser.parse_args()
    state=torch.load(args.joint,map_location="cpu",weights_only=True)
    model=JointYOLO(args.base,state.get("variant",1)).to(args.device).eval()
    model.load_state_dict(state["model"])
    volume,affine=load_volume(args.source)
    config=state["config"]
    gray,_=sampled_input(volume,config["size"],config["count"])
    values=volume.ravel(order="K")
    raw=torch.tensor(intensity_features(values[::max(1,values.size//80000)]))
    raw=(raw-state["hu_mean"])/state["hu_scale"]
    with torch.inference_mode(),torch.autocast(torch.device(args.device).type,enabled=args.device.startswith("cuda")):
        prediction,cover,quality=model(torch.from_numpy(gray)[None].to(args.device),raw[None].to(args.device))
    if "coverage_bias" in config:
        cover=cover+torch.tensor(config["coverage_bias"],device=cover.device)
    if "hu_bias" in config:
        quality=quality+torch.tensor(config["hu_bias"],device=quality.device)
    records=decode(prediction,config["count"],config["size"])
    organs={}
    for i,organ in enumerate(ORGANS):
        proposal=assemble(records[i],config["count"],config["threshold"],config["gap"])
        labels=("covered_proxy","partially_cropped","cropped_outside")
        p=dict(zip(labels,cover[0,i].softmax(0).tolist()))
        category=max(p,key=p.get) if proposal else "indeterminate"
        bounds=np.array(proposal["box"]).reshape(2,3)*volume.shape if proposal else None
        organs[organ]={"box_ras_mm":physical_box(bounds,affine) if bounds is not None else None,
                       "coverage_proxy":category,"coverage_scores":p,"score":proposal["score"] if proposal else None}
    print(json.dumps({"organs":organs,"quality_scores":dict(zip(CLASSES,quality[0].softmax(0).tolist()))},indent=2))


if __name__=="__main__":
    main()
