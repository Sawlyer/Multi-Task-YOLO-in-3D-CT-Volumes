"""Compare fine-tuned and scratch Nano on the same native grayscale inputs."""
import argparse
import hashlib
import json
from pathlib import Path

from prjiav.fast_filter import SliceLocalizer
from scripts.fast_filter_study import bench, coverage_rows, calibrate, coverage_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source","prepared","study","transfer","scratch","output"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--device",default="0")
    parser.add_argument("--triplets",type=Path)
    parser.add_argument("--only",choices=("transfer","scratch","triplets"))
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    baseline=json.loads((args.study/"pipeline-config.json").read_text())
    split=json.loads((args.prepared/"partitions.json").read_text())["subjects"]
    chosen={k:baseline[k] for k in ("size","count","batch","orientation")}
    results={}
    variants=("transfer","scratch",*(("triplets",) if args.triplets else ()))
    for name in ([args.only] if args.only else variants):
        path=getattr(args,name)
        detector=SliceLocalizer(path,args.device)
        tune,_=bench(detector,args,"tune",split["tune"],dict(chosen,model=name,context=1 if name=="triplets" else 0))
        config=tune["config"]
        rows=coverage_rows(detector,args.source,split["tune"],config,(.25,.4))
        config["coverage"]=calibrate(rows)
        (args.output/f"{name}-config.json").write_text(json.dumps(config,indent=2))
        held,_=bench(detector,args,"holdout",split["holdout"],config)
        fast=dict(chosen,model=name,context=1 if name=="triplets" else 0,count=24)
        fast_tune,_=bench(detector,args,"tune",split["tune"],fast)
        fast_config=fast_tune["config"]
        (args.output/f"{name}-fast-config.json").write_text(json.dumps(fast_config,indent=2))
        fast_held,_=bench(detector,args,"holdout",split["holdout"],fast_config)
        simulated=coverage_rows(detector,args.source,split["holdout"],config,(.25,.4,.55))
        results[name]={"tune":tune,"holdout":held,"checkpoint_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
            "fast_tune":fast_tune,"fast_holdout":fast_held,
            "coverage":{f:coverage_metrics([r for r in simulated if r["fraction"] in (0,f)],config["coverage"])
                         for f in (.25,.4,.55)}}
        print(name,held["ap3d"]["0.5"]["mean"],flush=True)
        (args.output/"results.json").write_text(json.dumps(results,indent=2))


if __name__=="__main__":
    main()
