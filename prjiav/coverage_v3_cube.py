"""Low-resolution 3D context with voxel and axial-side supervision."""
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


CUBE=64
MASK=32


def native_ct_planes(volume):
    return np.stack([cv2.resize(np.ascontiguousarray(np.clip(volume[:,:,z],-1200,2000),dtype=np.float32),(CUBE,CUBE),interpolation=cv2.INTER_AREA) for z in range(volume.shape[2])])


def depth_resize(planes,start,stop,size):
    crop=np.ascontiguousarray(planes[start:stop]);shape=crop.shape
    method=cv2.INTER_AREA if shape[0]>=size else cv2.INTER_LINEAR
    return cv2.resize(crop.reshape(shape[0],-1),(int(np.prod(shape[1:])),size),interpolation=method).reshape(size,*shape[1:])


def context_cube(volume,transform=None):
    planes=native_ct_planes(transform(volume) if transform is not None else volume)
    return np.rint(depth_resize(planes,0,len(planes),CUBE)).astype(np.int16)


def tiny_block(a,b,stride=1):
    return nn.Sequential(nn.Conv3d(a,b,3,stride=stride,padding=1,bias=False),nn.GroupNorm(4,b),nn.SiLU(),
                         nn.Conv3d(b,b,3,padding=1,groups=b,bias=False),nn.Conv3d(b,b,1,bias=False),nn.GroupNorm(4,b),nn.SiLU())


class CubeCoverage(nn.Module):
    """Tiny encoder-decoder, coverage residual and two axial missing-face outputs."""
    def __init__(self,width=12,teacher_base=False):
        super().__init__();self.width=width;self.teacher_base=teacher_base
        self.stem=tiny_block(2,width,2);self.down1=tiny_block(width,2*width,2);self.down2=tiny_block(2*width,3*width,2);self.down3=tiny_block(3*width,4*width,2)
        self.up1=tiny_block(3*width+2*width,2*width);self.up0=tiny_block(2*width+width,width);self.segment=nn.Conv3d(width,4,1)
        self.context=nn.Sequential(nn.Linear(4*width*4+4,48),nn.SiLU(),nn.Dropout(.1));self.origin=nn.Linear(48,1)
        # Four organ masks: their axial area profile plus max, mean and both edges.
        self.readout=nn.Sequential(nn.LayerNorm(48+42+3+8+4),nn.Linear(48+42+3+8+4,48),nn.SiLU(),nn.Dropout(.1),nn.Linear(48,7))
        nn.init.zeros_(self.readout[-1].weight[:3]);nn.init.zeros_(self.readout[-1].bias[:3])

    def forward(self,cube,head,physical,baseline):
        ct=cube.float().unsqueeze(1)
        x=torch.cat(((ct.clamp(-200,300)-50)/250,ct.clamp(-1000,1000)/1000),dim=1)
        s0=self.stem(x);s1=self.down1(s0);s2=self.down2(s1);s3=self.down3(s2)
        pooled=torch.cat((s3.mean((2,3,4)),s3.amax((2,3,4)),s3[:,:,:1].mean((2,3,4)),s3[:,:,-1:].mean((2,3,4)),physical.float()),dim=-1)
        context=self.context(pooled);origin=self.origin(context).squeeze(-1)
        u1=self.up1(torch.cat((F.interpolate(s2,size=s1.shape[-3:],mode='trilinear',align_corners=False),s1),dim=1))
        u0=self.up0(torch.cat((F.interpolate(u1,size=s0.shape[-3:],mode='trilinear',align_corners=False),s0),dim=1))
        masks=self.segment(u0);area=masks.float().sigmoid().mean((3,4))
        summary=F.adaptive_avg_pool1d(area,8);edges=torch.stack((area.mean(-1),area.amax(-1),area[:,:,0],area[:,:,-1]),-1)
        values=torch.cat((context[:,None].expand(-1,4,-1),head.float(),baseline.float(),summary,edges),-1)
        output=self.readout(values);visible=output[:,:,4];missing=output[:,:,5:7]
        pv=visible.sigmoid();pm=1-(1-missing.sigmoid()).prod(-1)
        hierarchy=torch.stack((pv*(1-pm),pv*pm,1-pv),-1)
        return dict(logits=output[:,:,:3]+baseline.float(),fraction=output[:,:,3].sigmoid(),origin=origin,masks=masks,visible=visible,missing=missing,hierarchy=hierarchy)

    def config(self):return dict(width=self.width,teacher_base=self.teacher_base)
