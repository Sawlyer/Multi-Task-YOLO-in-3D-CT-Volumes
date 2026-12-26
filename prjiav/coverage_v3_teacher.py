"""Reuse the previous projection coverage model as a frozen teacher."""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from torch import nn

from prjiav.coverage_v2 import AxialCoverageV2,combine_fraction
from prjiav.coverage_v2_adjust import adjust_probabilities
from prjiav.coverage_v2_origin import origin_probability
from prjiav.coverage_v2_projection import ProjectionCoverage


class CoverageTeacher(nn.Module):
    def __init__(self,protocol,device='cuda'):
        super().__init__();self.device=torch.device(device)
        protocol=Path(protocol);candidates=json.loads(protocol.read_text())['candidates'];candidate=next(c for c in candidates if c['name']=='projection_global')
        def artifact(value,checksum):
            path=Path(str(value).replace('\\','/'))
            if not path.exists() and 'coverage-v2' in path.parts:path=protocol.parent.joinpath(*path.parts[path.parts.index('coverage-v2')+1:])
            with path.open('rb') as file:
                if hashlib.file_digest(file,'sha256').hexdigest()!=checksum:raise ValueError('Teacher artifact hash mismatch')
            return path
        parent=torch.load(artifact(candidate['heads'][0],candidate['head_sha256'][0]),map_location='cpu',weights_only=True)
        self.axial=AxialCoverageV2(**parent['architecture']).to(device).eval();self.axial.load_state_dict(parent['model'])
        self.axial_fraction=parent['fraction_weight']
        projection=torch.load(artifact(candidate['projection'],candidate['projection_sha256']),map_location='cpu',weights_only=True)
        self.projection=ProjectionCoverage(projection['width']).to(device).eval();self.projection.load_state_dict(projection['model'])
        self.projection_fraction=projection['fraction_weight'];self.settings=candidate['calibration']
        self.origin=joblib.load(artifact(candidate['origin'],candidate['origin_sha256'])) if self.settings.get('origin_alpha') else None
        self.nodes=sum(len(t.nodes) for stage in self.origin['model']._predictors for t in stage) if self.origin is not None else 0
        for param in self.parameters():param.requires_grad_(False)

    @torch.inference_mode()
    def forward(self,features,projection):
        with torch.autocast(self.device.type,enabled=self.device.type=='cuda'):
            logits,fraction,_=self.axial(features)
            axial=combine_fraction(logits,fraction,self.axial_fraction).float()
            logits,fraction,_=self.projection(projection,features['head'],features['physical'],axial)
            probs=combine_fraction(logits,fraction,self.projection_fraction).float().softmax(-1).cpu().numpy()
        base=features['base_logits'].float().softmax(-1).cpu().numpy();evidence=features['evidence'].float().cpu().numpy()
        origin=None
        if self.origin is not None:
            origin=origin_probability(self.origin,{k:v.detach().cpu().numpy() for k,v in features.items() if k!='segment'})
        self.last_origin=np.asarray(origin if origin is not None else np.zeros(len(probs)),dtype=np.float32)
        p=adjust_probabilities(probs,base,evidence,origin,**self.settings)
        return torch.as_tensor(np.log(np.maximum(p,1e-8)),device=self.device,dtype=torch.float32)
