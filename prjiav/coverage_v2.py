"""Light axial coverage head sharing the frozen YOLO40 detector."""
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from prjiav.coverage_runtime import CONFIG
from prjiav.research_policy import proposals
from scripts.research_speed import fast_hu_features, fast_sampled_input, load_model, packed_decode, tensor_inputs


def plane_evidence(prediction, size):
    """Best anchor per organ, plus top-three confidence and normalized box geometry."""
    decoded = prediction[0].float()
    scores, indices = decoded[:,4:8].topk(3,dim=-1)
    boxes = decoded[:,:4].transpose(1,2)
    chosen = boxes.gather(1,indices[:,:,0,None].expand(-1,-1,4)) / size
    return torch.cat((scores[:,:,:1],scores.mean(-1,keepdim=True),chosen.clamp(0,1.5)),dim=-1)


class FrozenCoverageFeatures:
    """Keep main detector pass identical; optionally inspect two native boundary planes."""
    def __init__(self, base, checkpoint, device='cuda', engine='packed'):
        self.device=torch.device(device)
        self.state=torch.load(checkpoint,map_location='cpu',weights_only=True)
        self.model=load_model(base,self.state,engine,self.device)
        self.engine=engine
        self.config={**self.state['config'],**CONFIG}
        self.head_input=None
        self.model.auxiliary.coverage.register_forward_pre_hook(self._capture)

    def _capture(self,module,inputs):
        self.head_input=inputs[0]

    @torch.inference_mode()
    def extract(self,volume,spacing,transform=None,endpoints=True,with_boxes=False):
        size,count=self.config['size'],self.config['count']
        gray,indices=fast_sampled_input(volume,size,count,transform)
        values=volume.ravel(order='K')
        sample=values[::max(1,values.size//80000)]
        hu=fast_hu_features(transform(sample) if transform is not None else sample)
        x,y=tensor_inputs(gray,hu,self.state,self.device)
        with torch.autocast(self.device.type,enabled=self.device.type=='cuda'):
            prediction,cover,quality=self.model(x,y)
        visual=self.model.feature.reshape(count,-1)
        evidence=plane_evidence(prediction,size)
        head=self.head_input[0]
        if 'coverage_bias' in self.config:
            cover=cover+torch.tensor(self.config['coverage_bias'],device=self.device)
        if 'hu_bias' in self.config:
            quality=quality+torch.tensor(self.config['hu_bias'],device=self.device)
        cover,quality=cover[0].float(),quality[0].float()
        spacing=np.asarray(spacing,dtype=np.float32)
        positions=indices.astype(np.float32)/max(1,volume.shape[2]-1)
        if endpoints:
            edge,_=fast_sampled_input(volume[:,:,[0,volume.shape[2]-1]],size,2,transform)
            edge=torch.from_numpy(edge).to(self.device).reshape(2,1,size,size).float()/255.
            if self.engine=='fused_fast':
                edge=edge.to(next(self.model.detector.parameters()).dtype).expand(-1,3,-1,-1).contiguous(memory_format=torch.channels_last)
            else:
                edge=edge.expand(-1,3,-1,-1)
            with torch.autocast(self.device.type,enabled=self.device.type=='cuda'):
                edge_prediction=self.model.detector(edge)
            edge_v=self.model.feature.reshape(2,-1)
            edge_e=plane_evidence(edge_prediction,size)
            visual=torch.cat((edge_v[:1],visual,edge_v[1:]),dim=0)
            evidence=torch.cat((edge_e[:1],evidence,edge_e[1:]),dim=0)
            positions=np.concatenate(([0.],positions,[1.])).astype(np.float32)
        physical=np.log(np.maximum(np.r_[spacing*np.asarray(volume.shape)/100.,spacing[2]],.01)).astype(np.float32)
        result=dict(visual=visual,evidence=evidence,head=head,base_logits=cover,
                    positions=torch.from_numpy(positions).to(self.device),physical=torch.from_numpy(physical).to(self.device))
        if not with_boxes:
            return result, None, None
        records=packed_decode(prediction,count,size)
        row=dict(detections=records,coverage_logits=cover.cpu().tolist(),coverage_prediction=cover.argmax(-1).cpu().tolist(),
                 hu_logits=quality.cpu().tolist(),hu_prediction=int(quality.argmax()),shape=list(volume.shape),spacing_mm=spacing.tolist())
        boxes=proposals(row,self.config)
        return result,row,boxes


class AxialCoverageV2(nn.Module):
    """Shared organ sequence with edge pooling, occupancy and retained-mass supervision."""
    def __init__(self, width=32, endpoints=True, physical=True, temporal=True):
        super().__init__()
        self.width=width;self.endpoints=endpoints;self.physical=physical;self.temporal=temporal
        self.embedding=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,24),nn.SiLU())
        channels=24+6+4+1+(4 if physical else 0)
        self.input=nn.Conv1d(channels,width,1)
        if temporal:
            self.local=nn.Conv1d(width,width,3,padding=1)
            self.context=nn.Conv1d(width,width,3,padding=2,dilation=2)
        self.occupancy=nn.Conv1d(width,1,1)
        self.readout=nn.Sequential(nn.LayerNorm(width*8+45),nn.Linear(width*8+45,48),nn.SiLU(),nn.Dropout(.1),nn.Linear(48,4))
        nn.init.zeros_(self.readout[-1].weight[:3]);nn.init.zeros_(self.readout[-1].bias[:3])

    def forward(self,features):
        visual,evidence=features['visual'].float(),features['evidence'].float()
        position=features['positions'].float()
        if not self.endpoints and visual.shape[1]==42:
            visual,evidence,position=visual[:,1:-1],evidence[:,1:-1],position[:,1:-1]
        batch,planes=visual.shape[:2]
        embedded=self.embedding(visual)[:,:,None,:].expand(-1,-1,4,-1)
        identity=torch.eye(4,device=visual.device)[None,None].expand(batch,planes,-1,-1)
        position=position[:,:,None,None].expand(-1,-1,4,1)
        values=[embedded,evidence,identity,position]
        if self.physical:
            values.append(features['physical'].float()[:,None,None].expand(-1,planes,4,-1))
        sequence=torch.cat(values,dim=-1).permute(0,2,3,1).reshape(batch*4,-1,planes)
        z=F.silu(self.input(sequence))
        if self.temporal:
            z=z+F.silu(self.local(z));z=z+F.silu(self.context(z))
        occupancy=self.occupancy(z).reshape(batch,4,planes)
        # Four axial bins, both edge neighborhoods, global mean and maximum.
        summaries=torch.cat((F.adaptive_avg_pool1d(z,4).flatten(1),z[:,:,:4].mean(-1),z[:,:,-4:].mean(-1),z.mean(-1),z.amax(-1)),dim=-1)
        auxiliary=torch.cat((features['head'].float(),features['base_logits'].float()),dim=-1).reshape(batch*4,45)
        output=self.readout(torch.cat((summaries,auxiliary),dim=-1)).reshape(batch,4,4)
        return output[:,:,:3]+features['base_logits'].float(),output[:,:,3].sigmoid(),occupancy

    def config(self):
        return dict(width=self.width,endpoints=self.endpoints,physical=self.physical,temporal=self.temporal)


def combine_fraction(logits,fraction,weight):
    if weight==0:
        return logits
    outside=torch.sigmoid((.10-fraction)/.07)
    covered=torch.sigmoid((fraction-.90)/.07)
    partial=(1-outside-covered).clamp_min(1e-6)
    proxy=torch.stack((covered,partial,outside),dim=-1)
    proxy=proxy/proxy.sum(-1,keepdim=True)
    return ((1-weight)*logits.float().softmax(-1)+weight*proxy).clamp_min(1e-8).log()


def feature_batch(features):
    return {key:value[None] for key,value in features.items()}


class AxialCoverageFilter:
    def __init__(self,base,checkpoint,head,device='cuda',engine='packed',weights=None):
        self.frozen=FrozenCoverageFeatures(base,checkpoint,device,engine)
        paths=[head] if isinstance(head,(str,Path)) else list(head)
        self.heads=nn.ModuleList()
        self.fraction_weights=[]
        for path in paths:
            state=torch.load(path,map_location='cpu',weights_only=True)
            model=AxialCoverageV2(**state['architecture']).to(device).eval()
            model.load_state_dict(state['model'])
            self.heads.append(model)
            self.fraction_weights.append(state.get('fraction_weight',0.))
        self.weights=np.asarray(weights if weights is not None else [1/len(paths)]*len(paths),dtype=float)
        if len(self.weights)!=len(paths) or not np.isclose(self.weights.sum(),1.) or np.any(self.weights<0):
            raise ValueError('Invalid head mixture')
        self.device=torch.device(device)

    @property
    def parameters(self):
        return sum(p.numel() for p in self.frozen.model.parameters())+sum(p.numel() for p in self.heads.parameters())

    @torch.inference_mode()
    def predict(self,volume,transform=None,spacing=None):
        if spacing is None:
            raise ValueError('Native spacing is required')
        features,row,boxes=self.frozen.extract(volume,spacing,transform,any(h.endpoints for h in self.heads),True)
        return self.apply_features(features,row,boxes)

    @torch.inference_mode()
    def apply_features(self,features,row,boxes):
        probabilities=[];fractions=[]
        with torch.autocast(self.device.type,enabled=self.device.type=='cuda'):
            for head,weight in zip(self.heads,self.fraction_weights):
                logits,fraction,_=head(feature_batch(features))
                probabilities.append(combine_fraction(logits,fraction,weight).float().softmax(-1))
                fractions.append(fraction.float())
        logits=sum(float(w)*p for w,p in zip(self.weights,probabilities)).clamp_min(1e-8).log()[0].cpu().numpy()
        fraction=sum(float(w)*f for w,f in zip(self.weights,fractions))[0].cpu().tolist()
        predicted={**row,'coverage_logits':logits.tolist(),'coverage_prediction':logits.argmax(-1).tolist(),'retained_fraction':fraction}
        return predicted,boxes
