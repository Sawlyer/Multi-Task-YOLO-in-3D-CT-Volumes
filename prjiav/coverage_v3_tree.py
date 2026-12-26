"""Anatomical tabular coverage features from predicted mask cross-sections."""
import numpy as np


def segmentation_tabular(features,teacher=None,endpoints=True):
    segment=np.asarray(features['segment'],dtype=np.float32);evidence=np.asarray(features['evidence'],dtype=np.float32)
    position=np.asarray(features['positions'],dtype=np.float32);physical=np.asarray(features['physical'],dtype=np.float32)
    if not endpoints and segment.shape[1]==42:segment,evidence,position=segment[:,1:-1],evidence[:,1:-1],position[:,1:-1]
    relative=segment[:,:,:,:4]/np.maximum(segment[:,:,:,:4].max(1,keepdims=True),.001)
    sequence=np.concatenate((segment,evidence,relative),axis=-1).transpose(0,2,1,3)
    summaries=[sequence.mean(2),sequence.max(2),sequence.std(2),sequence[:,:,0],sequence[:,:,-1],sequence[:,:,:4].mean(2),sequence[:,:,-4:].mean(2)]
    for block in np.array_split(sequence,4,axis=2):summaries.extend((block.mean(2),block.max(2)))
    area=segment[:,:,:,2]
    visible_volume=np.trapezoid(area,x=position[:,:,None],axis=1)*np.exp(physical[:,:3].sum(-1))[:,None]*1000
    length=(area>.0002).mean(1)*np.exp(physical[:,2])[:,None]
    proxy=np.stack((np.log1p(np.maximum(visible_volume,0)),np.log1p(np.maximum(length,0))),axis=-1)
    identity=np.broadcast_to(np.eye(4,dtype=np.float32)[None],(len(segment),4,4))
    x=[features['head'].astype(np.float32),features['base_logits'].astype(np.float32),identity,np.broadcast_to(physical[:,None],(len(segment),4,4)),proxy,*summaries]
    if teacher is not None:x.append(np.asarray(teacher,dtype=np.float32))
    return np.concatenate(x,axis=-1).astype(np.float32)


def tree_probabilities(bundle,features,teacher=None):
    x=segmentation_tabular(features,teacher if bundle['teacher'] else None,bundle['endpoints'])
    return bundle['model'].predict_proba(x.reshape(-1,x.shape[-1])).reshape(len(x),4,3)
