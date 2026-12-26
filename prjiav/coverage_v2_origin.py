"""Global field-of-view context for distinguishing native ends from simulated crops."""
import numpy as np


def origin_features(features,projection):
    visual=np.asarray(features['visual'],dtype=np.float32)@projection
    evidence=np.asarray(features['evidence'],dtype=np.float32)
    values=[np.asarray(features['physical'],dtype=np.float32),np.asarray(features['head'],dtype=np.float32)[:,0,:32],
            np.asarray(features['base_logits'],dtype=np.float32).reshape(len(visual),-1),
            visual.mean(1),visual.max(1),visual[:,:4].mean(1),visual[:,-4:].mean(1)]
    for value in (evidence.mean(1),evidence.max(1),evidence[:,:4].mean(1),evidence[:,-4:].mean(1)):
        values.append(value.reshape(len(visual),-1))
    return np.concatenate(values,axis=-1).astype(np.float32)


def origin_probability(bundle,features):
    return bundle['model'].predict_proba(origin_features(features,bundle['projection']))[:,1]
