"""Coverage probability corrections using development-only calibration."""
import numpy as np


def adjust_probabilities(probability,base,evidence,origin=None,base_weight=0.,edge_alpha=0.,origin_alpha=0.,partial_bias=0.,outside_bias=0.):
    p=(1-base_weight)*np.asarray(probability,dtype=np.float64)+base_weight*np.asarray(base,dtype=np.float64)
    if edge_alpha:
        edge=np.maximum(evidence[:,0,:,0],evidence[:,-1,:,0])
        edge=np.clip(edge/.12,0,1)
        transfer=p[:,:,1]*edge_alpha*(1-edge)
        p[:,:,1]-=transfer;p[:,:,0]+=transfer
    if origin_alpha:
        if origin is None:raise ValueError('Origin context missing')
        transfer=p[:,:,1]*origin_alpha*np.asarray(origin)[:,None]
        p[:,:,1]-=transfer;p[:,:,0]+=transfer
    bias=np.asarray([0.,partial_bias,outside_bias])
    p*=np.exp(bias)
    return p/p.sum(-1,keepdims=True)


class AdjustedCoverageFilter:
    """Apply a frozen probability correction while sharing the detector output."""
    def __init__(self,runtime,candidate):
        self.runtime=runtime;self.frozen=runtime.frozen;self.settings=candidate['calibration']
        self.origin=None;self.nodes=getattr(runtime,'nodes',0)
        if self.settings.get('origin_alpha',0):
            import joblib
            import sklearn
            self.origin=joblib.load(candidate['origin'])
            if self.origin['sklearn']!=sklearn.__version__:raise ValueError('Origin classifier version mismatch')
            self.nodes+=sum(len(t.nodes) for stage in self.origin['model']._predictors for t in stage)
        self.endpoints=bool(candidate.get('endpoints',True) or self.settings.get('edge_alpha') or self.origin is not None)

    @property
    def parameters(self):return self.runtime.parameters

    def apply_features(self,features,row,boxes,projection=None):
        from prjiav.research_policy import softmax
        predicted,boxes=self.runtime.apply_features(features,row,boxes,projection) if projection is not None else self.runtime.apply_features(features,row,boxes)
        base=softmax(features['base_logits'].float().cpu().numpy())[None]
        probability=softmax(predicted['coverage_logits'])[None]
        evidence=features['evidence'].float().cpu().numpy()[None]
        origin=None
        if self.origin is not None:
            from prjiav.coverage_v2_origin import origin_probability
            arrays={key:value.detach().cpu().numpy()[None] for key,value in features.items()}
            origin=origin_probability(self.origin,arrays)
        p=adjust_probabilities(probability,base,evidence,origin,**self.settings)[0]
        return {**predicted,'coverage_logits':np.log(np.maximum(p,1e-12)).tolist(),'coverage_prediction':p.argmax(-1).tolist()},boxes

    def predict(self,volume,transform=None,spacing=None):
        features,row,boxes=self.frozen.extract(volume,spacing,transform,self.endpoints,True)
        from prjiav.coverage_v2_projection import ProjectionCoverageFilter,orthogonal_context
        if isinstance(self.runtime,ProjectionCoverageFilter):
            return self.apply_features(features,row,boxes,orthogonal_context(volume,transform))
        return self.apply_features(features,row,boxes)
