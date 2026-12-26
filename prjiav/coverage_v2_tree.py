"""Compact tabular baseline using axial evidence and physical context."""
import numpy as np


def tabular_features(features,projection=None):
    """Return [case, organ, feature], with no annotation or target input."""
    evidence=np.asarray(features['evidence'],dtype=np.float32).transpose(0,2,1,3)
    batch,organs,planes,_=evidence.shape
    area=evidence[...,4]*evidence[...,5]
    evidence=np.concatenate((evidence,area[...,None]),axis=-1)
    summaries=[evidence.mean(2),evidence.max(2),evidence.std(2),evidence[:,:,0],evidence[:,:,-1],
               evidence[:,:,:4].mean(2),evidence[:,:,-4:].mean(2),evidence[:,:,:4].max(2),evidence[:,:,-4:].max(2)]
    for block in np.array_split(evidence,6,axis=2):
        summaries.extend((block.mean(2),block.max(2)))
    identity=np.broadcast_to(np.eye(4,dtype=np.float32)[None],(batch,4,4))
    physical=np.broadcast_to(np.asarray(features['physical'],dtype=np.float32)[:,None],(batch,4,4))
    values=[np.asarray(features['head'],dtype=np.float32),np.asarray(features['base_logits'],dtype=np.float32),identity,physical,*summaries]
    if projection is not None:
        visual=np.asarray(features['visual'],dtype=np.float32)@projection
        context=np.concatenate((visual.mean(1),visual.max(1),visual[:,:4].mean(1),visual[:,-4:].mean(1)),axis=-1)
        values.append(np.broadcast_to(context[:,None],(batch,4,context.shape[-1])))
    return np.concatenate(values,axis=-1).astype(np.float32)


def tree_probabilities(bundle,features):
    matrix=tabular_features(features,bundle['projection'])
    return bundle['model'].predict_proba(matrix.reshape(-1,matrix.shape[-1])).reshape(len(matrix),4,3)


class TreeCoverageV2Filter:
    def __init__(self,base,checkpoint,tree,device='cuda',engine='packed'):
        import joblib
        import sklearn
        from prjiav.coverage_v2 import FrozenCoverageFeatures
        self.frozen=FrozenCoverageFeatures(base,checkpoint,device,engine)
        self.bundle=joblib.load(tree)
        if self.bundle['sklearn']!=sklearn.__version__:
            raise ValueError('Tree runtime version mismatch')
        self.nodes=sum(len(t.nodes) for stage in self.bundle['model']._predictors for t in stage)

    @property
    def parameters(self):
        return sum(p.numel() for p in self.frozen.model.parameters())

    def apply_features(self,features,row,boxes):
        arrays={key:value.detach().cpu().numpy()[None] for key,value in features.items()}
        p=tree_probabilities(self.bundle,arrays)[0]
        return {**row,'coverage_logits':np.log(np.maximum(p,1e-12)).tolist(),'coverage_prediction':p.argmax(-1).tolist()},boxes

    def predict(self,volume,transform=None,spacing=None):
        features,row,boxes=self.frozen.extract(volume,spacing,transform,True,True)
        return self.apply_features(features,row,boxes)
