"""Conservative anatomy-aware coverage adjustments on predicted masks only."""
import numpy as np


def adjust_segment(probability,segment,evidence,origin,settings):
    p=np.asarray(probability,dtype=np.float64).copy();origin=np.asarray(origin,dtype=float)[:,None]
    if segment is not None:
        segment=np.asarray(segment);evidence=np.asarray(evidence)
        area=segment[:,:,:,2];peak=area.max(1);edge=np.maximum(area[:,0],area[:,-1])
        presence=np.clip(peak/.002,0,1);edge_conf=np.clip(edge/.0015,0,1)
        detector=np.clip(evidence[:,:,:,0].max(1)/.15,0,1)
        relative=np.clip(edge/np.maximum(peak,.0001),0,1)
        transfer=p[:,:,1]*settings.get('edge_down',0)*(1-edge_conf)*presence
        p[:,:,1]-=transfer;p[:,:,0]+=transfer
        transfer=p[:,:,0]*settings.get('edge_up',0)*edge_conf*np.clip((relative-.15)/.4,0,1)*(1-origin)
        p[:,:,0]-=transfer;p[:,:,1]+=transfer
        transfer=p[:,:,2]*settings.get('outside_down',0)*presence
        split=p[:,:,1]/np.maximum(p[:,:,0]+p[:,:,1],1e-8)
        p[:,:,2]-=transfer;p[:,:,1]+=transfer*split;p[:,:,0]+=transfer*(1-split)
        absent=(1-presence)*(1-detector)*settings.get('outside_up',0)
        transfer=(p[:,:,0]+p[:,:,1])*absent;p[:,:,0]*=1-absent;p[:,:,1]*=1-absent;p[:,:,2]+=transfer
    elif any(settings.get(k,0) for k in ('edge_down','edge_up','outside_down','outside_up')):
        raise ValueError('Mask evidence required by calibration')
    transfer=p[:,:,1]*settings.get('origin_alpha',0)*origin
    p[:,:,1]-=transfer;p[:,:,0]+=transfer
    p*=np.exp([0.,settings.get('partial_bias',0),settings.get('outside_bias',0)])
    return p/p.sum(-1,keepdims=True)
