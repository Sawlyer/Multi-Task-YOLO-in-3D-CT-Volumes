"""Low-resolution orthogonal context for coverage, independent of detector weights."""
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


SIZE=64


def orthogonal_context(volume,transform=None):
    """Two orthogonal soft-tissue projections; in-plane area resampling."""
    indices=np.floor((np.arange(SIZE)+.5)*volume.shape[2]/SIZE).astype(int).clip(0,volume.shape[2]-1)
    planes=[]
    for z in indices:
        plane=volume[:,:,z]
        if transform is not None:plane=transform(plane)
        resized=cv2.resize(np.ascontiguousarray(plane,dtype=np.float32),(SIZE,SIZE),interpolation=cv2.INTER_AREA)
        planes.append(resized)
    cube=np.stack(planes)
    soft=np.clip((cube+160.)/400.,0.,1.)
    body=(cube>-500).astype(np.float32)
    maps=[]
    for axis in (1,2):
        maps.extend((soft.mean(axis),soft.std(axis)*2,body.mean(axis)))
    return np.rint(np.clip(np.stack(maps),0,1)*255).astype(np.uint8)


class ProjectionCoverage(nn.Module):
    """Tiny CNN over global anatomy, residual correction of the axial head."""
    def __init__(self,width=24):
        super().__init__();self.width=width
        self.encoder=nn.Sequential(nn.Conv2d(6,12,5,stride=2,padding=2),nn.GroupNorm(3,12),nn.SiLU(),
                                   nn.Conv2d(12,width,3,stride=2,padding=1),nn.GroupNorm(4,width),nn.SiLU(),
                                   nn.Conv2d(width,width,3,stride=2,padding=1),nn.GroupNorm(4,width),nn.SiLU())
        self.context=nn.Sequential(nn.Linear(width*10+4,48),nn.SiLU(),nn.Dropout(.1))
        self.original=nn.Linear(48,1)
        self.readout=nn.Sequential(nn.LayerNorm(48+42+3),nn.Linear(48+42+3,32),nn.SiLU(),nn.Dropout(.1),nn.Linear(32,4))
        nn.init.zeros_(self.readout[-1].weight[:3]);nn.init.zeros_(self.readout[-1].bias[:3])

    def forward(self,projection,head,physical,axial_logits):
        z=self.encoder(projection.float()/255.)
        pooled=torch.cat((F.adaptive_avg_pool2d(z,(4,2)).flatten(1),z[:,:,:2].mean((2,3)),z[:,:,-2:].mean((2,3)),physical.float()),dim=-1)
        context=self.context(pooled);original=self.original(context).squeeze(-1)
        features=torch.cat((context[:,None].expand(-1,4,-1),head.float(),axial_logits.float()),dim=-1)
        output=self.readout(features)
        return output[:,:,:3]+axial_logits.float(),output[:,:,3].sigmoid(),original


class ProjectionCoverageFilter:
    def __init__(self,base,checkpoint,parent,projection,device='cuda',engine='packed'):
        from prjiav.coverage_v2 import AxialCoverageFilter
        self.parent=AxialCoverageFilter(base,checkpoint,parent,device,engine)
        self.frozen=self.parent.frozen
        state=torch.load(projection,map_location='cpu',weights_only=True)
        self.model=ProjectionCoverage(state['width']).to(device).eval()
        self.model.load_state_dict(state['model']);self.fraction_weight=state['fraction_weight']
        self.device=torch.device(device)

    @property
    def parameters(self):return self.parent.parameters+sum(p.numel() for p in self.model.parameters())

    @torch.inference_mode()
    def apply_features(self,features,row,boxes,projection):
        from prjiav.coverage_v2 import combine_fraction,feature_batch
        batch=feature_batch(features)
        with torch.autocast(self.device.type,enabled=self.device.type=='cuda'):
            logits,fraction,_=self.parent.heads[0](batch)
            axial=combine_fraction(logits,fraction,self.parent.fraction_weights[0]).float()
            context=torch.from_numpy(projection).to(self.device)[None]
            logits,fraction,status=self.model(context,batch['head'],batch['physical'],axial)
            output=combine_fraction(logits,fraction,self.fraction_weight)[0].float().cpu().numpy()
        return {**row,'coverage_logits':output.tolist(),'coverage_prediction':output.argmax(-1).tolist(),
                'retained_fraction':fraction[0].float().cpu().tolist(),'original_probability':float(status.sigmoid()[0].cpu())},boxes

    @torch.inference_mode()
    def predict(self,volume,transform=None,spacing=None):
        features,row,boxes=self.frozen.extract(volume,spacing,transform,self.parent.heads[0].endpoints,True)
        projection=orthogonal_context(volume,transform)
        return self.apply_features(features,row,boxes,projection)
