"""Light mask decoder on frozen YOLO neck features for axial-face anatomy."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


CHANNELS=(64,128,256)
COMPRESSED=(32,24,16)
PROJECTION_SEED=2045


class SpatialTap:
    """Fixed feature projection inside the detection pre-hook; no detector changes."""
    def __init__(self,detector,device='cuda'):
        rng=torch.Generator().manual_seed(PROJECTION_SEED)
        self.matrices=[(torch.randn(o,i,1,1,generator=rng)/i**.5).to(device) for i,o in zip(CHANNELS,COMPRESSED)]
        self.calls=[]
        self.handle=detector.model[-1].register_forward_pre_hook(self._capture)

    def _capture(self,module,inputs):
        maps=inputs[0]
        if [x.shape[1] for x in maps]!=list(CHANNELS):raise ValueError('Unexpected YOLO neck channels')
        self.calls.append(tuple(F.conv2d(x,m.to(dtype=x.dtype)).detach() for x,m in zip(maps,self.matrices)))

    def reset(self):self.calls.clear()

    def ordered(self,endpoints=True):
        expected=2 if endpoints else 1
        if len(self.calls)!=expected:raise ValueError(f'Expected {expected} detector calls, got {len(self.calls)}')
        if not endpoints:return self.calls[0]
        return tuple(torch.cat((edge[:1],main,edge[1:]),0) for main,edge in zip(*self.calls))


class FaceMaskHead(nn.Module):
    """Predict four soft masks at the native YOLO P3 resolution."""
    def __init__(self,width=32):
        super().__init__();self.width=width
        self.decoder=nn.Sequential(nn.GroupNorm(8,sum(COMPRESSED)),nn.Conv2d(sum(COMPRESSED),width,3,padding=1),
                                   nn.GroupNorm(4,width),nn.SiLU(),nn.Conv2d(width,width,3,padding=1,groups=width),
                                   nn.Conv2d(width,width,1),nn.GroupNorm(4,width),nn.SiLU(),nn.Conv2d(width,4,1))

    def forward(self,maps):
        size=maps[0].shape[-2:]
        return self.decoder(torch.cat((maps[0],*(F.interpolate(x,size=size,mode='bilinear',align_corners=False) for x in maps[1:])),dim=1))


def segmentation_loss(logits,target,known):
    logits=logits[known];target=target[known].float()
    if not len(target):raise ValueError('No annotated organs')
    probability=logits.float().sigmoid();target=target.float()
    bce=F.binary_cross_entropy_with_logits(logits.float(),target,reduction='none')
    bce=(bce*(1+3*target)).mean()
    overlap=(probability*target).sum((1,2));mass=probability.sum((1,2))+target.sum((1,2))
    dice=(2*overlap+.5)/(mass+.5)
    return bce+(1-dice.mean())


def mask_summary(logits):
    """Cross-section area, confidence and shape as a small per-plane vector."""
    p=logits.float().sigmoid();height,width=p.shape[-2:]
    y=torch.linspace(0,1,height,device=p.device)[None,None,:,None]
    x=torch.linspace(0,1,width,device=p.device)[None,None,None,:]
    soft=((p-.1)/.9).clamp(0,1)
    mass=soft.sum((2,3)).clamp_min(1e-6)
    cx=(soft*x).sum((2,3))/mass;cy=(soft*y).sum((2,3))/mass
    vx=(soft*(x-cx[:,:,None,None]).square()).sum((2,3))/mass
    vy=(soft*(y-cy[:,:,None,None]).square()).sum((2,3))/mass
    perimeter=(p.diff(dim=2).abs().mean((2,3))+p.diff(dim=3).abs().mean((2,3)))
    return torch.stack((soft.mean((2,3)),(p>.2).float().mean((2,3)),(p>.5).float().mean((2,3)),(p>.75).float().mean((2,3)),
                        p.amax((2,3)),p.flatten(2).topk(16,dim=2).values.mean(2),cx,cy,vx,vy,perimeter),dim=-1)


def segmentation_metrics(logits,target,known):
    pred=logits.sigmoid()>=.5;truth=target>=.5
    intersection=(pred&truth).sum((2,3));mass=pred.sum((2,3))+truth.sum((2,3))
    eligible=known&(truth.sum((2,3))>0)
    dice=(2*intersection)/mass.clamp_min(1)
    out={}
    for i in range(4):
        selected=dice[:,i][eligible[:,i]]
        out[str(i)]=float(selected.mean()) if len(selected) else None
    present_truth=truth.flatten(2).any(-1)&known
    present_pred=pred.flatten(2).any(-1)&known
    tp=(present_truth&present_pred).sum(0);den=present_truth.sum(0)+present_pred.sum(0)
    out['presence_f1']=(2*tp/den.clamp_min(1)).cpu().tolist()
    out['mean_dice']=float(np.mean([out[str(i)] for i in range(4) if out[str(i)] is not None]))
    return out
