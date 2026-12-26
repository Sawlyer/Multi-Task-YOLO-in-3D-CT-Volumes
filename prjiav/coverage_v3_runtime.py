"""Frozen single-detector runtime for anatomical coverage candidates."""
from pathlib import Path

import joblib
import numpy as np
import torch
from torch import nn

from prjiav.coverage_v2 import FrozenCoverageFeatures,feature_batch
from prjiav.coverage_v2_projection import orthogonal_context
from prjiav.coverage_v3_adjust import adjust_segment
from prjiav.coverage_v3_features import FrozenSegCoverageFeatures
from prjiav.coverage_v3_model import load_head,output_probability
from prjiav.coverage_v3_cube import CubeCoverage,context_cube
from prjiav.coverage_v3_dense import DenseEvidence,cascade_probability
from prjiav.coverage_v3_teacher import CoverageTeacher
from prjiav.coverage_v3_tree import tree_probabilities


class CoverageV3Filter:
    def __init__(self,base,checkpoint,mask,teacher_protocol,candidate,device='cuda'):
        self.device=torch.device(device);self.candidate=candidate;self.kind=candidate['kind'];self.engine=candidate.get('engine','packed')
        self.heads=nn.ModuleList();self.fraction_weights=[];self.side_weights=[];self.tree=None;self.teacher=None;self.cube=None;self.dense=None;self.nodes=0
        self.needs_segment=self.kind not in ('reference','cube')
        self.needs_teacher=self.kind in ('reference','teacher_gate') or candidate.get('needs_teacher',False)
        if self.kind=='neural':
            for path in candidate['heads']:
                state=torch.load(path,map_location='cpu',weights_only=True);head=load_head(state,device)
                self.heads.append(head);self.fraction_weights.append(state['fraction_weight']);self.side_weights.append(state.get('side_weight',0.))
                self.needs_teacher|=head.teacher_base
        elif self.kind=='cube':
            state=torch.load(candidate['cube'],map_location='cpu',weights_only=True);self.cube=CubeCoverage(**state['architecture']).to(device).eval();self.cube.load_state_dict(state['model'])
            self.cube_fraction=state['fraction_weight'];self.cube_side=state['side_weight'];self.needs_teacher|=self.cube.teacher_base
        elif self.kind=='tree':
            self.tree=joblib.load(candidate['tree']);self.needs_teacher|=self.tree['teacher']
            self.nodes=sum(len(t.nodes) for stage in self.tree['model']._predictors for t in stage)
        self.weights=np.asarray(candidate.get('weights',[1/max(1,len(self.heads))]*len(self.heads)),dtype=float)
        settings=candidate.get('adjustment',{});self.adjustment=settings
        self.endpoints=self.needs_teacher or self.kind in ('teacher_gate','tree') or any(head.endpoints for head in self.heads) or any(settings.get(k,0) for k in ('edge_down','edge_up','outside_down','outside_up'))
        if self.needs_teacher:
            self.teacher=CoverageTeacher(teacher_protocol,device).eval();self.nodes+=self.teacher.nodes
        if candidate.get('dense'):
            self.dense=DenseEvidence(candidate['dense'],device)
        self.frozen=FrozenSegCoverageFeatures(base,checkpoint,mask,device,self.engine) if self.needs_segment else FrozenCoverageFeatures(base,checkpoint,device,self.engine)

    @property
    def parameters(self):
        return sum(p.numel() for p in self.frozen.model.parameters())+sum(p.numel() for p in self.heads.parameters())+(sum(p.numel() for p in self.frozen.mask.parameters()) if self.needs_segment else 0)+(sum(p.numel() for p in self.teacher.parameters()) if self.teacher is not None else 0)+(sum(p.numel() for p in self.cube.parameters()) if self.cube is not None else 0)+(sum(p.numel() for p in self.dense.model.parameters()) if self.dense is not None else 0)

    @torch.inference_mode()
    def apply_features(self,features,row,boxes,projection=None,teacher_logits=None,teacher_origin=None,cube=None):
        batch=feature_batch(features);origin=np.zeros(1,dtype=float);fraction=None
        if self.needs_teacher:
            if teacher_logits is None:
                if projection is None:raise ValueError('Teacher requires projection context')
                teacher_logits=self.teacher(batch,torch.from_numpy(projection).to(self.device)[None]);teacher_origin=self.teacher.last_origin
            origin=np.asarray(teacher_origin if teacher_origin is not None else np.zeros(1))
        if self.kind in ('reference','teacher_gate'):
            probability=teacher_logits.float().softmax(-1).cpu().numpy()
        elif self.kind=='cube':
            if cube is None:raise ValueError('Cube context missing')
            baseline=teacher_logits if self.cube.teacher_base else batch['base_logits']
            with torch.autocast(self.device.type,enabled=self.device.type=='cuda'):
                output=self.cube(torch.from_numpy(cube).to(self.device)[None],batch['head'],batch['physical'],baseline)
            probability=output_probability(output,self.cube_fraction,self.cube_side).cpu().numpy();fraction=output['fraction'][0].float().cpu().tolist();origin=output['origin'].float().sigmoid().cpu().numpy()
            if self.candidate.get('origin_only'):probability=teacher_logits.float().softmax(-1).cpu().numpy()
        elif self.kind=='tree':
            arrays={k:v.detach().cpu().numpy()[None] for k,v in features.items()}
            probability=tree_probabilities(self.tree,arrays,teacher_logits.cpu().numpy() if teacher_logits is not None else None)
        elif self.kind=='neural':
            probabilities=[];fractions=[];origins=[]
            with torch.autocast(self.device.type,enabled=self.device.type=='cuda'):
                for head,weight,side in zip(self.heads,self.fraction_weights,self.side_weights):
                    result=head(batch,teacher_logits)
                    probabilities.append(output_probability(result,weight,side).float())
                    fractions.append(result['fraction'].float());origins.append(result['origin'].float().sigmoid())
            probability=sum(float(w)*p for w,p in zip(self.weights,probabilities)).cpu().numpy()
            fraction=sum(float(w)*f for w,f in zip(self.weights,fractions))[0].cpu().tolist()
            origin=sum(float(w)*o for w,o in zip(self.weights,origins)).cpu().numpy()
            mix=self.candidate.get('teacher_mix',0.)
            if mix:probability=(1-mix)*probability+mix*teacher_logits.float().softmax(-1).cpu().numpy()
        else:raise ValueError(f'Unsupported candidate {self.kind}')
        if self.adjustment and any(self.adjustment.values()):
            segment=features['segment'].float().cpu().numpy()[None] if self.needs_segment else None
            probability=adjust_segment(probability,segment,features['evidence'].float().cpu().numpy()[None],origin,self.adjustment)
        log=np.log(np.maximum(probability[0],1e-8))
        result={**row,'coverage_logits':log.tolist(),'coverage_prediction':log.argmax(-1).tolist()}
        if fraction is not None:result['retained_fraction']=fraction
        return result,boxes

    @torch.inference_mode()
    def predict(self,volume,transform=None,spacing=None):
        features,row,boxes=self.frozen.extract(volume,spacing,transform,self.endpoints,True)
        projection=orthogonal_context(volume,transform) if self.needs_teacher else None
        cube=context_cube(volume,transform) if self.cube is not None else None
        predicted,boxes=self.apply_features(features,row,boxes,projection,cube=cube)
        if self.dense is not None:predicted=self.apply_dense(predicted,volume,transform)
        return predicted,boxes

    def apply_dense(self,row,volume,transform=None,evidence=None):
        from prjiav.research_policy import softmax
        primary=softmax(row['coverage_logits'])[None];setting=self.candidate['cascade']
        selected=bool((primary.max(-1)<setting['uncertain']).any() or (setting['partial'] and (primary.argmax(-1)==1).any()))
        if not selected:return {**row,'dense_escalated':False}
        if evidence is None:evidence=self.dense.predict(volume,transform)
        probability,_=cascade_probability(primary,evidence[None],**setting)
        log=np.log(np.maximum(probability[0],1e-8))
        return {**row,'coverage_logits':log.tolist(),'coverage_prediction':log.argmax(-1).tolist(),'dense_escalated':True}
