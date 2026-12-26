"""Evaluate the frozen transferred YOLO and auxiliary heads on official CTs."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import torch

from prjiav.dense_eval import intervals
from prjiav.fast_filter import SliceLocalizer, HUFilter, SharedHeads, shared_predictions
from prjiav.official_test import sha256, verify_duplicate_review
from prjiav.split_audit import inventory
from prjiav.stage_zip import FILES, ROOT
from prjiav.train import detection_metrics, iou3d
from scripts.shared_filter_heads import collect, metrics


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("archive","audit","prior_protocol","protocol","workspace","output"):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    protocol=json.loads(args.protocol.read_text())
    prior=json.loads(args.prior_protocol.read_text())
    audit=json.loads(args.audit.read_text())
    with args.archive.open("rb") as file:
        if hashlib.file_digest(file,"md5").hexdigest()!=prior["archive_md5"]:
            raise ValueError("Archive differs from audited dataset")
    if audit["scanned"]!=1939 or audit["archive_md5"]!=prior["archive_md5"]:
        raise ValueError("Invalid split audit")
    exposure=set()
    for path,digest in prior["development_manifests"].items():
        file=args.workspace/path
        if sha256(file)!=digest:
            raise ValueError("Development manifest changed")
        exposure.update(json.loads(file.read_text())["subjects"])
    verify_duplicate_review(audit,prior,exposure)
    paths={}
    for name in ("weights","heads","hu"):
        path=args.workspace/protocol[name]["path"]
        if sha256(path)!=protocol[name]["sha256"]:
            raise ValueError(f"{name} checkpoint changed")
        paths[name]=path
    state=torch.load(paths["heads"],weights_only=True,map_location="cpu")
    if state["config"]!=protocol["config"] or state["weights_sha256"]!=protocol["weights"]["sha256"]:
        raise ValueError("Frozen model settings differ")
    torch.set_num_threads(2)
    detector=SliceLocalizer(paths["weights"])
    hu=HUFilter(paths["hu"])
    model=SharedHeads(*state["dims"]).eval()
    model.load_state_dict(state["model"])
    with ZipFile(args.archive) as source:
        official=inventory(source)["subjects"]
        subjects=sorted(s for s,row in official.items() if row["partition"]=="test")
        if subjects!=audit["test_subjects"] or exposure.intersection(subjects) or len(subjects)!=109:
            raise ValueError("Unexpected official subject set")
        args.output.mkdir(parents=True,exist_ok=False)
        with tempfile.TemporaryDirectory(dir=args.output,prefix="native-") as workdir:
            native=Path(workdir)
            for subject in subjects:
                for file in FILES:
                    path=native/subject/file
                    path.parent.mkdir(parents=True,exist_ok=True)
                    with source.open(f"{ROOT}/{subject}/{file}") as src,path.open("wb") as dst:
                        shutil.copyfileobj(src,dst)
            data,cases,_=collect(SimpleNamespace(source=native,prepared=None),detector,hu,
                                 protocol["config"],subjects,"holdout")
    np.savez_compressed(args.output/"features.npz",**data)
    original=data["original"]
    with torch.inference_mode():
        cover,quality=shared_predictions(model,state,data["visual"][original],data["geometry"][original],data["hu"][original])
    category=cover.argmax(-1).numpy()
    present,overlap,scores,detected=[],[],[],[]
    for p,target,proposals in cases:
        boxes=np.array([r["box"] if r else np.zeros(6) for r in proposals])
        present.append(p)
        overlap.append(iou3d(boxes,target))
        scores.append([r["score"] if r else 0 for r in proposals])
        detected.append([r is not None for r in proposals])
    present,overlap,scores,detected=map(np.asarray,(present,overlap,scores,detected))
    gated=detected&(category!=2)
    clean=data["quality"]==0
    hu_subset=original|(data["quality"]!=0)
    report={"subjects":len(subjects),"config":protocol["config"],
        "raw_ap":detection_metrics(present,scores,overlap,detected),
        "gated_ap":detection_metrics(present,scores,overlap,gated),
        "raw_ap50_ci95":intervals(present,scores,detected,overlap,2028),
        "coverage_clean":metrics(model,state,{k:v[clean] for k,v in data.items()}),
        "intensity_stress":metrics(model,state,{k:v[hu_subset] for k,v in data.items()}),
        "positive_organs":(present==1).sum(0).tolist(),"protocol_sha256":sha256(args.protocol),
        "torch":torch.__version__,"gpu":torch.cuda.get_device_name()}
    (args.output/"results.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    main()
