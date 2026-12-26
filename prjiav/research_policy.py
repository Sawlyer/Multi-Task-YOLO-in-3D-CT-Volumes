"""Reconstruction and confidence-driven axial sampling policies for JointYOLO."""
import numpy as np

from prjiav.fast_filter import assemble


def iou2d(a,b):
    a,b=np.asarray(a),np.asarray(b)
    intersection=np.prod(np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])))
    union=np.prod(np.maximum(0,a[2:]-a[:2]))+np.prod(np.maximum(0,b[2:]-b[:2]))-intersection
    return float(intersection/max(union,1e-12))


def reconstruct(detections,count,threshold,gap=0,mode="baseline"):
    """Track strongest spatially coherent run and optionally trim xy outliers."""
    if mode=="baseline":
        return assemble(detections,count,threshold,gap)
    candidates={}
    for z,score,box in detections:
        if score>=threshold:
            candidates.setdefault(z,[]).append((float(score),np.asarray(box)))
    if not candidates:
        return None
    if mode=="trim":
        base=assemble(detections,count,threshold,gap)
        first,last=round(base["box"][2]*count),round(base["box"][5]*count)
        run=[max(candidates[z],key=lambda item:item[0]) for z in range(first,last) if z in candidates]
        boxes=np.stack([x[1] for x in run])
        if len(boxes)<5:
            return base
        low=np.quantile(boxes[:,:2],.1,axis=0)
        high=np.quantile(boxes[:,2:],.9,axis=0)
        return {**base,"box":[*low.tolist(),base["box"][2],*high.tolist(),base["box"][5]]}
    if mode not in ("track","track_trim"):
        raise ValueError(f"Unknown reconstruction {mode}")
    # Dynamic programming over at most three candidates per plane.
    nodes=[]
    by_z={}
    for z in sorted(candidates):
        indices=[]
        for score,box in sorted(candidates[z],key=lambda item:item[0],reverse=True)[:3]:
            value,previous=score,None
            for other_z in range(z-gap-1,z):
                for j in by_z.get(other_z,[]):
                    prev_z,_,prev_box,prev_value,_=nodes[j]
                    overlap=iou2d(box,prev_box)
                    if overlap<.05:
                        continue
                    proposed=prev_value+score-.08*(z-prev_z-1)+.05*overlap
                    if proposed>value:
                        value,previous=proposed,j
            indices.append(len(nodes))
            nodes.append((z,score,box,value,previous))
        by_z[z]=indices
    i=max(range(len(nodes)),key=lambda j:nodes[j][3])
    run=[]
    while i is not None:
        node=nodes[i]
        run.append(node)
        i=node[4]
    run.reverse()
    boxes=np.stack([n[2] for n in run])
    if mode=="track_trim" and len(boxes)>=5:
        low,high=np.quantile(boxes[:,:2],.1,axis=0),np.quantile(boxes[:,2:],.9,axis=0)
    else:
        low,high=boxes[:,:2].min(0),boxes[:,2:].max(0)
    return {"box":[*low.tolist(),run[0][0]/count,*high.tolist(),(run[-1][0]+1)/count],
            "score":float(np.mean([n[1] for n in run])),"planes":len(run),
            "peak":float(max(n[1] for n in run))}


def softmax(values):
    values=np.asarray(values,dtype=float)
    exp=np.exp(values-values.max(axis=-1,keepdims=True))
    return exp/exp.sum(axis=-1,keepdims=True)


def proposals(row,config):
    return [reconstruct(organs,config["count"],config["threshold"],config.get("gap",0),config.get("mode","baseline"))
            for organs in row["detections"]]


def uncertain(row,config,coverage_conf,box_conf,hu_conf):
    coverage=softmax(row["coverage_logits"])
    hu=softmax(row["hu_logits"])
    for organ,box in enumerate(proposals(row,config)):
        category=int(coverage[organ].argmax())
        if coverage[organ].max()<coverage_conf:
            return True
        if category==2:
            if box is not None:
                return True
        elif box is None or box["score"]<box_conf:
            return True
    return bool(hu.max()<hu_conf)
