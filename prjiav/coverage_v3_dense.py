"""Frozen 3D segmentation evidence as an optional coverage-only fallback."""
import numpy as np
import torch
from scipy import ndimage

from prjiav.dense_model import DenseModel,windows
from prjiav.resampling import resample_hu


class DenseEvidence:
    def __init__(self,checkpoint,device='cuda'):
        self.device=torch.device(device);state=torch.load(checkpoint,map_location='cpu',weights_only=True)
        self.shape=tuple(state['shape_xyz']);self.model=DenseModel().to(device).eval();self.model.load_state_dict(state['model'])
        self.model.to(memory_format=torch.channels_last_3d)

    @torch.inference_mode()
    def predict(self,volume,transform=None):
        if transform is not None:volume=transform(volume)
        resized=np.rint(resample_hu(volume,self.shape,'linear')).astype(np.int16).transpose(2,1,0).copy()
        image=windows(torch.from_numpy(resized)[None].to(self.device)).contiguous(memory_format=torch.channels_last_3d)
        with torch.autocast(self.device.type,enabled=self.device.type=='cuda'):
            prediction=self.model(image).float().sigmoid()[0].cpu().numpy()
        result=[]
        for p in prediction:
            components,count=ndimage.label(p>=.35)
            if not count:result.append([0.,1.,0.,0.,float(p.max())]);continue
            sizes=np.bincount(components.ravel());sizes[0]=0;label=int(sizes.argmax());region=components==label
            axial=region.sum((1,2));occupied=np.flatnonzero(axial);margin=min(occupied[0],len(axial)-1-occupied[-1])/len(axial)
            edge=max(axial[0],axial[-1])/max(1,axial.max())
            result.append([float(p[region].mean()),float(margin),float(edge),float(region.mean()),float(p.max())])
        return np.asarray(result,dtype=np.float32)


def dense_probability(evidence,confidence=.75,margin=.02):
    score=evidence[...,0];distance=evidence[...,1]
    visible=1/(1+np.exp(np.clip((confidence-score)/.07,-30,30)))
    partial=1/(1+np.exp(np.clip((distance-margin)/.012,-30,30)))
    return np.stack((visible*(1-partial),visible*partial,1-visible),axis=-1)


def cascade_probability(primary,dense,confidence=.75,margin=.02,weight=.5,uncertain=.85,partial=False):
    primary=np.asarray(primary,dtype=np.float64)
    selected=(primary.max(-1)<uncertain).any(-1)
    if partial:selected|=(primary.argmax(-1)==1).any(-1)
    p=primary.copy();d=dense_probability(dense,confidence,margin)
    p[selected]=(1-weight)*p[selected]+weight*d[selected]
    return p,selected
