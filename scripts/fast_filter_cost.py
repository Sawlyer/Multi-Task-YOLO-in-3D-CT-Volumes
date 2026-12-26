"""Compare warm, full-volume filter latency with native CT loading."""
import argparse
import gc
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from prjiav.dense_model import DenseModel, component_boxes, windows
from prjiav.fast_filter import SliceLocalizer, HUFilter, coverage_decision, coverage_rule, SharedHeads, assemble, coverage_features, shared_predictions
from prjiav.hu_reference import intensity_features
from prjiav.infer import load_volume
from prjiav.resampling import resample_hu


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("source","partitions","weights","config","hu","dense96","dense128","output"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--shared-heads",type=Path)
    parser.add_argument("--quality-config",type=Path)
    parser.add_argument("--cpu-count",type=int,default=12)
    args=parser.parse_args()
    torch.set_num_threads(2)
    config=json.loads(args.config.read_text())
    subjects=json.loads(args.partitions.read_text())["subjects"]["holdout"]
    hu=HUFilter(args.hu)
    rows={}
    names=["yolo",*(["yolo_shared"] if args.shared_heads else []),*(["yolo_quality"] if args.quality_config else []),"dense96","dense128"]
    for name in names:
        shared_mode=name=="yolo_shared"
        if name.startswith("yolo"):
            detector=SliceLocalizer(args.weights)
            settings=json.loads(args.quality_config.read_text()) if name=="yolo_quality" else config
            if shared_mode:
                state=torch.load(args.shared_heads,map_location="cpu",weights_only=True)
                heads=SharedHeads(*state["dims"]).eval()
                heads.load_state_dict(state["model"])

            def localize(ct):
                if shared_mode:
                    records,count,visual=detector.collect(ct,settings["size"],settings["count"],settings["orientation"],
                                                         settings["batch"],features=True)
                    boxes=[assemble(r,count,settings["threshold"],settings["gap"]) for r in records]
                    geometry=np.array([coverage_features(p,count,i) for i,p in enumerate(boxes)])
                    raw=ct.ravel(order="K")
                    features=intensity_features(raw[::max(1,raw.size//80000)])
                    with torch.inference_mode():
                        return shared_predictions(heads,state,visual[None],geometry[None],features[None])
                proposals=detector.locate(ct,settings)
                if "coverage" not in settings:
                    return [coverage_rule(p) for p in proposals]
                return [coverage_decision(p,min(settings["count"],ct.shape[2]),i,settings["coverage"])
                        for i,p in enumerate(proposals)]
        else:
            checkpoint=torch.load(getattr(args,name),map_location="cpu",weights_only=True)
            model=DenseModel().cuda().to(memory_format=torch.channels_last_3d).eval()
            model.load_state_dict(checkpoint["model"])

            @torch.inference_mode()
            def localize(ct):
                values=np.rint(resample_hu(ct,checkpoint["shape_xyz"],checkpoint.get("resampling","linear"))).astype(np.int16)
                image=windows(torch.from_numpy(values.transpose(2,1,0).copy())[None].cuda()).contiguous(memory_format=torch.channels_last_3d)
                with torch.autocast("cuda"):
                    logits=model(image)
                boxes,scores,detected=component_boxes(logits.float().sigmoid()[0].cpu().numpy(),checkpoint["threshold"])
                return [(bool(detected[i]),float(scores[i]),float(min(boxes[i,2],1-boxes[i,5]))) for i in range(len(boxes))]
        warm,_=load_volume(args.source/subjects[0]/"ct.nii.gz")
        for _ in range(3):
            localize(warm)
            if not shared_mode: hu.predict(warm)
        del warm
        torch.cuda.synchronize()
        timings=[]
        for subject in subjects:
            torch.cuda.reset_peak_memory_stats()
            start=perf_counter()
            volume,_=load_volume(args.source/subject/"ct.nii.gz")
            loaded=perf_counter()
            localize(volume)
            torch.cuda.synchronize()
            localized=perf_counter()
            if not shared_mode: hu.predict(volume)
            finished=perf_counter()
            timings.append([1000*(loaded-start),1000*(localized-loaded),1000*(finished-localized),
                            1000*(finished-start),torch.cuda.max_memory_allocated()/2**20])
        a=np.array(timings)
        rows[name]={"subjects":len(subjects),"load_ms_p50_p95":np.percentile(a[:,0],[50,95]).tolist(),
            "localization_and_coverage_ms_p50_p95":np.percentile(a[:,1],[50,95]).tolist(),
            "hu_ms_p50_p95":np.percentile(a[:,2],[50,95]).tolist(),
            "total_ms_p50_p95":np.percentile(a[:,3],[50,95]).tolist(),"peak_mib":float(a[:,4].max())}
        print(name,rows[name],flush=True)
        del localize
        if name.startswith("yolo"):
            del detector
        else:
            del model
        gc.collect()
        torch.cuda.empty_cache()
    if args.cpu_count:
        detector=SliceLocalizer(args.weights,"cpu")
        subset=subjects[:args.cpu_count]
        warm,_=load_volume(args.source/subset[0]/"ct.nii.gz")
        detector.locate(warm,config)
        del warm
        times=[]
        for subject in subset:
            start=perf_counter()
            volume,_=load_volume(args.source/subject/"ct.nii.gz")
            loaded=perf_counter()
            proposals=detector.locate(volume,config)
            [coverage_rule(p) for p in proposals]
            located=perf_counter()
            hu.predict(volume)
            finished=perf_counter()
            times.append([1000*(loaded-start),1000*(located-loaded),1000*(finished-located),1000*(finished-start)])
        a=np.array(times)
        rows["yolo_cpu"]={"subjects":len(subset),"cpu_threads":torch.get_num_threads(),
            "load_ms_p50_p95":np.percentile(a[:,0],[50,95]).tolist(),
            "localization_and_coverage_ms_p50_p95":np.percentile(a[:,1],[50,95]).tolist(),
            "hu_ms_p50_p95":np.percentile(a[:,2],[50,95]).tolist(),
            "total_ms_p50_p95":np.percentile(a[:,3],[50,95]).tolist(),"peak_mib":None}
        print("yolo_cpu",rows["yolo_cpu"],flush=True)
    args.output.write_text(json.dumps(rows,indent=2))


if __name__=="__main__":
    main()
