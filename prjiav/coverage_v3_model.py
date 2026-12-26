"""Anatomical coverage sequence head using learned mask cross-sections."""
import torch
from torch import nn
from torch.nn import functional as F


SEGMENT_DIM=11


class SegCoverageNet(nn.Module):
    def __init__(self,width=32,endpoints=True,visual=True,teacher_base=False):
        super().__init__();self.width=width;self.endpoints=endpoints;self.visual=visual;self.teacher_base=teacher_base
        if visual:self.embedding=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,20),nn.SiLU())
        channels=6+SEGMENT_DIM+4+4+1+4+(20 if visual else 0)
        self.input=nn.Conv1d(channels,width,1)
        self.local=nn.Sequential(nn.Conv1d(width,width,3,padding=1),nn.GroupNorm(4,width),nn.SiLU())
        self.context=nn.Sequential(nn.Conv1d(width,width,3,padding=2,dilation=2),nn.GroupNorm(4,width),nn.SiLU())
        self.occupancy=nn.Conv1d(width,1,1)
        self.scan_context=nn.Sequential(nn.Linear(width*8+32+4,32),nn.SiLU(),nn.Dropout(.1))
        self.origin=nn.Linear(32,1)
        dim=width*8+42+3+32+1+2
        self.readout=nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,48),nn.SiLU(),nn.Dropout(.1),nn.Linear(48,6))
        nn.init.zeros_(self.readout[-1].weight[:3]);nn.init.zeros_(self.readout[-1].bias[:3])

    def encode(self,features,teacher=None):
        visual=features['visual'].float();evidence=features['evidence'].float();segment=features['segment'].float();position=features['positions'].float()
        if not self.endpoints and visual.shape[1]==42:
            visual=visual[:,1:-1];evidence=evidence[:,1:-1];segment=segment[:,1:-1];position=position[:,1:-1]
        batch,planes=visual.shape[:2];physical=features['physical'].float()
        relative=segment[:,:,:,:4]/segment[:,:,:,:4].amax(1,keepdim=True).clamp_min(.001)
        identity=torch.eye(4,device=visual.device)[None,None].expand(batch,planes,-1,-1)
        values=[evidence,segment,relative,identity,position[:,:,None,None].expand(-1,-1,4,1),physical[:,None,None].expand(-1,planes,4,-1)]
        if self.visual:values.append(self.embedding(visual)[:,:,None].expand(-1,-1,4,-1))
        sequence=torch.cat(values,dim=-1).permute(0,2,3,1).reshape(batch*4,-1,planes)
        z=F.silu(self.input(sequence));z=z+self.local(z);z=z+self.context(z)
        occupancy=self.occupancy(z).reshape(batch,4,planes)
        summary=torch.cat((F.adaptive_avg_pool1d(z,4).flatten(1),z[:,:,:4].mean(-1),z[:,:,-4:].mean(-1),z.mean(-1),z.amax(-1)),dim=-1).reshape(batch,4,-1)
        context=self.scan_context(torch.cat((summary.mean(1),features['head'].float()[:,0,:32],physical),dim=-1))
        origin=self.origin(context).squeeze(-1)
        # Cross-section integral in physical units, plus axial occupied length.
        area=segment[:,:,:,2]
        visible_volume=torch.trapezoid(area,position[:,:,None],dim=1)*torch.exp(physical[:,:3].sum(-1))[:,None]*1000
        visible_length=(area>.0002).float().mean(1)*torch.exp(physical[:,2])[:,None]
        proxies=torch.stack((torch.log1p(visible_volume.clamp_min(0)),torch.log1p(visible_length.clamp_min(0))),dim=-1)
        baseline=teacher.float() if self.teacher_base else features['base_logits'].float()
        values=torch.cat((summary,features['head'].float(),baseline,context[:,None].expand(-1,4,-1),origin[:,None,None].expand(-1,4,1),proxies),dim=-1)
        return values,baseline,occupancy,origin,z.reshape(batch,4,self.width,planes),proxies

    def outputs(self,values,baseline,occupancy,origin):
        output=self.readout(values)
        return dict(logits=output[:,:,:3]+baseline,fraction=output[:,:,3].sigmoid(),full_volume=4*F.softplus(output[:,:,4]),
                    full_length=F.softplus(output[:,:,5]),occupancy=occupancy,origin=origin)

    def forward(self,features,teacher=None):
        values,baseline,occupancy,origin,_,_=self.encode(features,teacher)
        return self.outputs(values,baseline,occupancy,origin)

    def config(self):return dict(width=self.width,endpoints=self.endpoints,visual=self.visual,teacher_base=self.teacher_base)


def mixture(logits,fraction,weight):
    if not weight:return logits.float().softmax(-1)
    outside=torch.sigmoid((.08-fraction)/.06);covered=torch.sigmoid((fraction-.93)/.06)
    partial=(1-outside-covered).clamp_min(1e-6);prob=torch.stack((covered,partial,outside),dim=-1)
    return (1-weight)*logits.float().softmax(-1)+weight*prob/prob.sum(-1,keepdim=True)


class SideCoverageNet(SegCoverageNet):
    """Factor coverage into visibility and missing anatomy at each axial face."""
    def __init__(self,width=32,endpoints=True,visual=True,teacher_base=False):
        super().__init__(width,endpoints,visual,teacher_base)
        dim=width*8+42+3+32+1+2
        self.missing=nn.Sequential(nn.LayerNorm(dim+width*2+9),nn.Linear(dim+width*2+9,40),nn.SiLU(),nn.Dropout(.1),nn.Linear(40,1))
        self.presence=nn.Sequential(nn.LayerNorm(dim+8),nn.Linear(dim+8,24),nn.SiLU(),nn.Linear(24,1))

    def forward(self,features,teacher=None):
        values,baseline,occupancy,origin,z,proxies=self.encode(features,teacher)
        direct=self.outputs(values,baseline,occupancy,origin)
        global_proxy=proxies.reshape(len(values),8)[:,None].expand(-1,4,-1)
        visible=self.presence(torch.cat((values,global_proxy),-1)).squeeze(-1)
        sides=[]
        for edge,indicator in ((z[:,:,:,:4],-1.),(z[:,:,:,-4:],1.)):
            local=torch.cat((edge.mean(-1),edge.amax(-1)),dim=-1)
            flag=torch.full_like(visible[:,:,None],indicator)
            sides.append(self.missing(torch.cat((values,local,global_proxy,flag),dim=-1)).squeeze(-1))
        missing=torch.stack(sides,dim=-1)
        p_visible=visible.sigmoid();p_missing=1-(1-missing.sigmoid()).prod(-1)
        hierarchy=torch.stack((p_visible*(1-p_missing),p_visible*p_missing,1-p_visible),dim=-1)
        return {**direct,'missing':missing,'visible':visible,'hierarchy':hierarchy}

    def config(self):return {**super().config(),'side':True}


def load_head(state,device):
    architecture=dict(state['architecture']);side=architecture.pop('side',False)
    model=(SideCoverageNet if side else SegCoverageNet)(**architecture).to(device).eval()
    model.load_state_dict(state['model'])
    return model


def output_probability(output,fraction_weight=0.,side_weight=0.):
    direct=mixture(output['logits'],output['fraction'],fraction_weight)
    if side_weight:
        return (1-side_weight)*direct+side_weight*output['hierarchy'].float()
    return direct
