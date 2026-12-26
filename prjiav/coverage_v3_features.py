"""Share YOLO detection features with the lightweight face-mask decoder."""
import numpy as np
import torch

from prjiav.coverage_v2 import FrozenCoverageFeatures
from prjiav.coverage_v3_seg import FaceMaskHead,SpatialTap,mask_summary
from scripts.research_speed import fast_sampled_input


MAIN_PROFILE=np.array([0,1,2,4,8,14,20,26,32,35,38,39],dtype=int)

def profile_indices(total):
    return np.r_[0,MAIN_PROFILE+1,41] if total==42 else MAIN_PROFILE

def interpolate_profile(values,total):
    indices=profile_indices(total)
    right=np.searchsorted(indices,np.arange(total),side='left').clip(1,len(indices)-1)
    left=right-1
    weight=(np.arange(total)-indices[left])/np.maximum(1,indices[right]-indices[left])
    if isinstance(values,torch.Tensor):
        l=torch.as_tensor(left,device=values.device);r=torch.as_tensor(right,device=values.device)
        w=torch.as_tensor(weight,device=values.device,dtype=values.dtype)[:,None,None]
        return values[l]*(1-w)+values[r]*w
    return (values[left]*(1-weight[:,None,None])+values[right]*weight[:,None,None]).astype(values.dtype)


class FrozenSegCoverageFeatures(FrozenCoverageFeatures):
    def __init__(self,base,checkpoint,mask,device='cuda',engine='packed'):
        super().__init__(base,checkpoint,device,engine)
        state=torch.load(mask,map_location='cpu',weights_only=True)
        self.mask=FaceMaskHead(state['width']).to(device).eval();self.mask.load_state_dict(state['model'])
        self.tap=SpatialTap(self.model.detector,device)

    @torch.inference_mode()
    def extract(self,volume,spacing,transform=None,endpoints=True,with_boxes=False):
        self.tap.reset()
        features,row,boxes=super().extract(volume,spacing,transform,endpoints,with_boxes)
        with torch.autocast(self.device.type,enabled=self.device.type=='cuda'):
            total=42 if endpoints else 40
            indices=torch.as_tensor(profile_indices(total),device=self.device)
            logits=self.mask(tuple(x[indices] for x in self.tap.ordered(endpoints)))
        features['segment']=interpolate_profile(mask_summary(logits),total)
        self.tap.reset()
        return features,row,boxes

    @torch.inference_mode()
    def native_summaries(self,volume,indices,batch=32):
        """Independent axial slices: reuse summaries across all crops of one subject."""
        result=[];size=self.config['size']
        for start in range(0,len(indices),batch):
            selected=indices[start:start+batch];length=len(selected)
            if length<batch:selected=np.pad(selected,(0,batch-length),mode='edge')
            gray,_=fast_sampled_input(volume[:,:,selected],size,len(selected))
            x=torch.from_numpy(gray).to(self.device).reshape(-1,1,size,size).float()/255.
            if self.engine=='fused_fast':
                x=x.to(next(self.model.detector.parameters()).dtype).expand(-1,3,-1,-1).contiguous(memory_format=torch.channels_last)
            else:x=x.expand(-1,3,-1,-1)
            self.tap.reset()
            with torch.autocast(self.device.type,enabled=self.device.type=='cuda'):
                self.model.detector(x);logits=self.mask(self.tap.ordered(False))
            result.append(mask_summary(logits)[:length].cpu().numpy().astype(np.float16))
        self.tap.reset()
        return np.concatenate(result)


def native_indices(start,stop,count=40):
    depth=stop-start
    indices=np.floor((np.arange(count)+.5)*depth/count).astype(int).clip(0,depth-1)
    return np.r_[0,indices,depth-1]+start
