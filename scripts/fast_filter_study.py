"""Transfer AMOS YOLO checkpoints, tune latency/accuracy, and calibrate coverage."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import nibabel as nib
import numpy as np
import torch

from prjiav.cohort import ORGANS
from prjiav.fast_filter import SliceLocalizer, HUFilter, assemble, coverage_features, coverage_decision
from prjiav.hu_reference import CLASSES, variants
from prjiav.train import detection_metrics, iou3d, f1


THRESHOLDS = (.05, .1, .2, .3, .4, .5)


def load(source, prepared, split, subjects):
    for subject in subjects:
        start = perf_counter()
        image = nib.as_closest_canonical(nib.load(source / subject / "ct.nii.gz"))
        ct = image.get_fdata(dtype=np.float32)
        load_ms = (perf_counter()-start)*1000
        with np.load(prepared / split / f"{subject}.npz") as labels:
            target, present = labels["boxes"], labels["present"]
        yield subject, ct, target, present, load_ms


def score(rows, threshold, gap):
    all_present, overlaps, confidence, found = [], [], [], []
    for row in rows:
        proposals = [assemble(org, row["count"], threshold, gap) for org in row["records"]]
        boxes = np.array([p["box"] if p else np.zeros(6) for p in proposals])
        all_present.append(row["present"])
        overlaps.append(iou3d(boxes, np.asarray(row["target"])))
        confidence.append([p["score"] if p else 0 for p in proposals])
        found.append([p is not None for p in proposals])
    return detection_metrics(np.array(all_present), np.array(confidence), np.array(overlaps), np.array(found))


def bench(detector, args, split, subjects, config):
    rows = []
    cuda = args.device != "cpu"
    for subject, ct, target, present, load_ms in load(args.source, args.prepared, split, subjects):
        if not rows:
            detector.collect(ct, config["size"], config["count"], config["orientation"], config["batch"],
                             context=config.get("context",0))
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        outputs, actual = detector.collect(ct, config["size"], config["count"], config["orientation"], config["batch"],
                                          context=config.get("context",0))
        if cuda:
            torch.cuda.synchronize()
        elapsed = (perf_counter()-start)*1000
        rows.append({"subject": subject, "records": outputs, "count": actual,
            "target": target.tolist(), "present": present.tolist(), "load_ms": load_ms,
            "detect_ms": elapsed, "peak_mib": torch.cuda.max_memory_allocated()/2**20 if cuda else None})
    result = {"config": config, "subjects": len(rows),
              "detect_p50_p95_ms": np.percentile([r["detect_ms"] for r in rows], [50,95]).tolist(),
              "load_p50_p95_ms": np.percentile([r["load_ms"] for r in rows], [50,95]).tolist(),
              "peak_mib": max(r["peak_mib"] for r in rows) if cuda else None}
    if "threshold" in config:
        result["ap3d"] = score(rows, config["threshold"], config["gap"])
    else:
        grid = [(score(rows,t,g)["0.5"]["mean"], t, g) for t in THRESHOLDS for g in (0,1)]
        best, threshold, gap = max(grid)
        result["config"] = {**config, "threshold": threshold, "gap": gap}
        result["ap3d"] = score(rows, threshold, gap)
    return result, rows


def coverage_rows(detector, source, subjects, config, fractions):
    rows = []
    for subject in subjects:
        folder = source / subject
        image = nib.as_closest_canonical(nib.load(folder/"ct.nii.gz"))
        ct = image.get_fdata(dtype=np.float32)
        counts = []
        for organ in ORGANS:
            mask = nib.as_closest_canonical(nib.load(folder/"segmentations"/f"{organ}.nii.gz"))
            if mask.shape != ct.shape or not np.allclose(mask.affine, image.affine):
                raise ValueError(f"{subject}: CT/label alignment")
            counts.append(np.count_nonzero(np.asarray(mask.dataobj), axis=(0,1)))
        depth = ct.shape[2]
        cuts = [(0, depth, 0.)]
        for f in fractions:
            z = int(depth*f)
            cuts.extend([(z,depth,f),(0,depth-z,f)])
        for start, stop, frac in cuts:
            crop = ct[:,:,start:stop]
            proposals = detector.locate(crop, config)
            count = min(config["count"], crop.shape[2])
            for organ, (mass, proposal) in enumerate(zip(counts, proposals)):
                if mass.sum() == 0:
                    continue
                retained = mass[start:stop].sum()/mass.sum()
                target = 0 if retained == 1 else 2 if retained == 0 else 1
                rows.append(dict(subject=subject, organ=organ, fraction=frac, target=target,
                    features=coverage_features(proposal,count,organ), proposal=proposal, count=count))
    return rows


def calibrate(rows):
    x = torch.tensor([r["features"] for r in rows],dtype=torch.float64)
    y = torch.tensor([r["target"] for r in rows])
    center, scale = x.mean(0), x.std(0).clamp_min(.01)
    x = (x-center)/scale
    classifier = torch.nn.Linear(x.shape[1],3,dtype=torch.float64)
    with torch.no_grad():
        classifier.weight.zero_()
        classifier.bias.zero_()
    optimizer = torch.optim.LBFGS(classifier.parameters(),max_iter=100,line_search_fn="strong_wolfe")
    weights = y.numel()/(3*torch.bincount(y,minlength=3).clamp_min(1))

    def closure():
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(classifier(x),y,weight=weights.double())+.02*classifier.weight.square().sum()
        loss.backward()
        return loss
    optimizer.step(closure)
    return {k:v.detach().tolist() for k,v in dict(center=center,scale=scale,weight=classifier.weight,bias=classifier.bias).items()}


def coverage_metrics(rows, model):
    actual = np.array([r["target"] for r in rows])
    labels = ("covered_proxy","partially_cropped","cropped_outside","indeterminate")
    predicted = np.array([labels.index(coverage_decision(r["proposal"],r["count"],r["organ"],model)[0]) for r in rows])
    base = np.array([2 if r["proposal"] is None else 1 if min(r["proposal"]["box"][2],1-r["proposal"]["box"][5])==0 else 0 for r in rows])
    matrix = np.zeros((3,4),int)
    np.add.at(matrix,(actual,predicted),1)
    raw = np.zeros((3,4),int)
    np.add.at(raw,(actual,base),1)
    return {"learned": f1(actual,predicted,range(3)), "baseline": f1(actual,base,range(3)),
            "matrix":matrix.tolist(),"baseline_matrix":raw.tolist(),
            "outside_boxes_raw":sum(r["proposal"] is not None and r["target"]==2 for r in rows),
            "outside_boxes_after_gate":sum(r["proposal"] is not None and r["target"]==2 and pred in (0,1)
                                           for r,pred in zip(rows,predicted))}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("source","prepared","weights","hu","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--device",default="0")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    split=json.loads((args.prepared/"partitions.json").read_text())["subjects"]
    names={"n":"bestYOLOV11n.pt","m":"bestYOLO11m.pt","x":"bestYOLOv11x.pt"}
    study={"tune":[],"holdout":[]}
    orientation_trials=[]
    n=SliceLocalizer(args.weights/names["n"],args.device)
    for orient in ("yx","xy","flip"):
        config=dict(model="n",size=320,count=24,batch=12,orientation=orient)
        result,_=bench(n,args,"tune",split["tune"],config)
        orientation_trials.append(result)
        (args.output/"orientation-progress.json").write_text(json.dumps(orientation_trials,indent=2))
        print("orientation",orient,result["ap3d"]["0.5"]["mean"],flush=True)
    orientation=max(orientation_trials,key=lambda x:x["ap3d"]["0.5"]["mean"])["config"]["orientation"]
    study["orientation"]=orientation_trials
    del n
    for name in names:
        detector=SliceLocalizer(args.weights/names[name],args.device)
        grid=[(160,12),(224,12),(320,12),(320,24),(320,48),(640,24)] if name=="n" else [(320,24),(640,24)]
        for size,count in grid:
            result,_=bench(detector,args,"tune",split["tune"],dict(model=name,size=size,count=count,batch=12,orientation=orientation))
            study["tune"].append(result)
            (args.output/"tune-progress.json").write_text(json.dumps(study,indent=2))
            print("tune",name,size,count,result["ap3d"]["0.5"]["mean"],result["detect_p50_p95_ms"][0],flush=True)
        del detector
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    chosen=[]
    for name in names:
        options=[r for r in study["tune"] if r["config"]["model"]==name]
        top=max(r["ap3d"]["0.5"]["mean"] for r in options)
        chosen.append(min((r for r in options if r["ap3d"]["0.5"]["mean"]>=top-.03),key=lambda r:r["detect_p50_p95_ms"][0])["config"])
    # Nano is the primary resource-oriented filter, Medium and XLarge are comparators.
    config=chosen[0]
    study["chosen"]=chosen
    (args.output/"frozen.json").write_text(json.dumps(study,indent=2))
    for choice in chosen:
        detector=SliceLocalizer(args.weights/names[choice["model"]],args.device)
        result,rows=bench(detector,args,"holdout",split["holdout"],choice)
        study["holdout"].append(result)
        (args.output/f"held-{choice['model']}.json").write_text(json.dumps(rows,indent=2))
        print("held",choice["model"],result["ap3d"]["0.5"]["mean"],flush=True)
        del detector
    detector=SliceLocalizer(args.weights/names["n"],args.device)
    train=coverage_rows(detector,args.source,split["tune"],config,(.25,.4))
    config["coverage"]=calibrate(train)
    (args.output/"pipeline-config.json").write_text(json.dumps(config,indent=2))
    held=coverage_rows(detector,args.source,split["holdout"],config,(.25,.4,.55))
    study["coverage"]={f:coverage_metrics([r for r in held if r["fraction"] in (0,f)],config["coverage"])
                       for f in (.25,.4,.55)}
    hu=HUFilter(args.hu)
    actual,pred=[],[]
    latency=[]
    for subject,ct,_,_,_ in load(args.source,args.prepared,"holdout",split["holdout"]):
        start=perf_counter()
        hu.predict(ct)
        latency.append((perf_counter()-start)*1000)
        v=ct.ravel(order="K")[::max(1,ct.size//80000)]
        for label,values in enumerate(variants(v,np.random.default_rng([2027,int(subject[1:])]),"stress")):
            actual.append(label)
            prediction=hu.predict_values(values)
            pred.append(CLASSES.index(max(prediction,key=prediction.get)))
    study["hu_stress"]=f1(np.array(actual),np.array(pred),range(len(CLASSES)))
    study["hu_p50_p95_ms"]=np.percentile(latency,[50,95]).tolist()
    study["weights_sha256"]={name:hashlib.sha256((args.weights/f).read_bytes()).hexdigest() for name,f in names.items()}
    study["torch"]=torch.__version__
    study["device"]=torch.cuda.get_device_name() if args.device!="cpu" else "cpu"
    (args.output/"results.json").write_text(json.dumps(study,indent=2,default=str))


if __name__=="__main__":
    main()
