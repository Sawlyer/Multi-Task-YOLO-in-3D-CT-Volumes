"""Profile lossless preprocessing and inference optimizations on the tuning cohort."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from prjiav.cohort import ORGANS
from prjiav.corruptions import perturb_intensity
from prjiav.fast_filter import assemble, native_box
from prjiav.hu_reference import BINS, intensity_features
from prjiav.infer import load_volume
from prjiav.joint_yolo import JointYOLO, decode, sampled_input
from scripts.improve_joint_filter import metrics
from scripts.joint_yolo_study import prepare
from scripts.shared_filter_heads import transformations


def fast_sampled_input(volume, size, count, transform=None):
    """Same grayscale normalization/resize, without allocating three native channels."""
    indices = np.floor((np.arange(count) + .5) * volume.shape[2] / count).astype(int).clip(0, volume.shape[2] - 1)
    planes = []
    for z in indices:
        p = volume[:, :, z]
        if transform is not None:
            p = transform(p)
        values = np.clip(p, -160, 240)
        vmin = values.min()
        span = float(values.max() - vmin)
        gray = ((values - vmin) * (255. / span)).astype(np.uint8) if span else np.zeros_like(values, dtype=np.uint8)
        planes.append(cv2.resize(np.ascontiguousarray(gray[::-1, ::-1]),
                                 (size, size), interpolation=cv2.INTER_LINEAR))
    return np.stack(planes), indices


def packed_decode(prediction, count, size):
    """One device-to-host transfer for all output boxes, rather than one per slice."""
    from ultralytics.utils.nms import non_max_suppression
    results = non_max_suppression(prediction, conf_thres=.01, iou_thres=.7, max_det=20, nc=4)
    if len(results) != count:
        raise ValueError(f"Expected {count} slices, got {len(results)}")
    lengths = [len(row) for row in results]
    packed = torch.cat(results, dim=0).cpu().tolist() if sum(lengths) else []
    organs = [[] for _ in ORGANS]
    start = 0
    for z, n in enumerate(lengths):
        for x0, y0, x1, y1, score, label in packed[start:start+n]:
            box = native_box([x0/size, y0/size, x1/size, y1/size], "flip")
            organs[int(label)].append((z, score, box))
        start += n
    return organs


def fast_hu_features(values):
    """Same feature vector, using NumPy's equal-width histogram path."""
    percentiles = np.quantile(values,[0,.001,.01,.05,.1,.25,.5,.75,.9,.95,.99,.999,1])
    hist = np.histogram(values,bins=100,range=(-1600,2400))[0]/len(values)
    modes = BINS[:-1]
    air = (modes>=-1400)&(modes<=-400)
    air_mode = modes[air][hist[air].argmax()] if hist[air].sum() else 0
    plates = [np.mean(np.abs(values-edge)<=.125) for edge in (percentiles[0],percentiles[-1])]
    lattice = [np.mean(np.abs(values/step-np.rint(values/step))<.125/step)
               for step in (8,16,24,32,48,64,80)]
    return np.concatenate((percentiles/1000,hist,[air_mode/1000],plates,lattice)).astype(np.float32)


class OptimizedJointYOLO(JointYOLO):
    """Equivalent visual/axial reductions before sigmoid and conversion."""
    def _capture(self,_,__,value):
        self.feature=value.mean((2,3),dtype=torch.float32)

    def forward(self, gray, hu):
        b,s,h,w=gray.shape
        # Normalize grayscale before replication, and materialize only final dtype.
        dtype=next(self.detector.parameters()).dtype
        imgs=(gray.reshape(b*s,1,h,w).float()/255.).to(dtype)
        imgs=imgs.expand(-1,3,-1,-1).contiguous(memory_format=torch.channels_last)
        predictions=self.detector(imgs)
        visual=self.feature.reshape(b,s,-1)
        pooled=self.visual_norm(torch.cat((visual.mean(1),visual.max(1).values),dim=1))
        geometry=torch.eye(4,device=gray.device)[None].expand(b,-1,-1)
        if self.variant==2:
            maps=predictions if self.detector.training else predictions[1]
            logits=torch.stack([x[:,-4:].amax((2,3)) for x in maps]).amax(0)
            confidence=logits.float().sigmoid().reshape(b,s,4).transpose(1,2)
            position=torch.linspace(0,1,s,device=gray.device)
            mass=confidence.sum(-1).clamp_min(1e-6)
            center=(confidence*position).sum(-1)/mass
            variance=(confidence*(position-center[...,None]).square()).sum(-1)/mass
            cues=torch.stack((confidence.amax(-1),confidence.mean(-1),
                     torch.maximum(confidence[...,0],confidence[...,-1]),center,variance,
                     torch.sigmoid((confidence-.2)*10).mean(-1)),dim=-1)
            geometry=torch.cat((cues,geometry),dim=-1)
        coverage,quality=self.auxiliary(pooled,geometry,hu)
        return predictions,coverage,quality


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def pct(values):
    return np.percentile(values, [50, 95], axis=0).tolist()


def load_model(base, state, mode, device):
    network = OptimizedJointYOLO if mode == "fused_fast" else JointYOLO
    model = network(base, state.get("variant", 1)).eval()
    model.load_state_dict(state["model"])
    # Fuse in FP32 before moving/casting to the final inference precision.
    if mode.startswith("fused"):
        model.detector.fuse(verbose=False)
    model = model.to(device).eval()
    if mode in ("fused_half","fused_fast") and device.type=="cuda":
        model.detector.half()
    if mode=="fused_half":
        if device.type != "cuda":
            raise ValueError("Explicit FP16 is CUDA only.")
    if mode=="fused_fast":
        model.detector.to(memory_format=torch.channels_last)
    return model


def tensor_inputs(gray, hu, state, device):
    x = torch.from_numpy(gray)[None].to(device)
    raw = (torch.from_numpy(hu) - state["hu_mean"]) / state["hu_scale"]
    return x, raw[None].to(device)


@torch.inference_mode()
def run_case(model, gray, hu, state, config, device, mode, profile=False, assemble_boxes=True):
    # Original joint autocast is preserved. Half only changes persistent detector storage.
    optimized = mode != "baseline"
    start = perf_counter()
    x, y = tensor_inputs(gray, hu, state, device)
    if profile:
        sync(device)
    input_end = perf_counter()
    with torch.autocast(device.type, enabled=device.type == "cuda"):
        p, c, q = model(x,y)
    if "coverage_bias" in config:
        c = c + torch.tensor(config["coverage_bias"], device=device)
    if "hu_bias" in config:
        q = q + torch.tensor(config["hu_bias"], device=device)
    if profile:
        sync(device)
    forward_end = perf_counter()
    records = (packed_decode if optimized else decode)(p, config["count"], config["size"])
    # Include 3D assembly and scores in processing time.
    if assemble_boxes:
        for organ in records:
            assemble(organ, config["count"], config["threshold"], config["gap"])
    cover = c.argmax(-1)[0].cpu().numpy()
    quality = int(q.argmax(-1))
    cscores = c.softmax(-1)[0].float().cpu().numpy()
    qscores = q.softmax(-1)[0].float().cpu().numpy()
    sync(device)
    end = perf_counter()
    return records, cover, quality, cscores, qscores, [
        1000*(input_end-start),1000*(forward_end-input_end),1000*(end-forward_end),1000*(end-start)]


def validate_preprocessing(source, subjects, config):
    baseline, optimized, hu_baseline, hu_optimized = [], [], [], []
    for subject in subjects:
        ct, _ = load_volume(source/subject/"ct.nii.gz")
        for _ in range(2):
            start = perf_counter()
            old, indices = sampled_input(ct,config["size"],config["count"])
            baseline.append(1000*(perf_counter()-start))
            start = perf_counter()
            fast, indices_fast = fast_sampled_input(ct,config["size"],config["count"])
            optimized.append(1000*(perf_counter()-start))
            if not np.array_equal(old,fast) or not np.array_equal(indices,indices_fast):
                raise AssertionError(f"Preprocessing mismatch on {subject}")
            raw=ct.ravel(order="K")
            sample=raw[::max(1,raw.size//80000)]
            start=perf_counter()
            old_hu=intensity_features(sample)
            hu_baseline.append(1000*(perf_counter()-start))
            start=perf_counter()
            new_hu=fast_hu_features(sample)
            hu_optimized.append(1000*(perf_counter()-start))
            if not np.array_equal(old_hu,new_hu):
                raise AssertionError(f"HU feature mismatch on {subject}")
        rng=np.random.default_rng([2032,int(subject[1:])])
        for variant in transformations(rng,False):
            values=perturb_intensity(sample,**variant)
            if not np.array_equal(intensity_features(values),fast_hu_features(values)):
                raise AssertionError(f"Corrupted HU feature mismatch on {subject}")
            transform=lambda plane:perturb_intensity(plane,**variant)
            original,z=sampled_input(ct,config["size"],config["count"],transform)
            candidate,z2=fast_sampled_input(ct,config["size"],config["count"],transform)
            if not np.array_equal(original,candidate) or not np.array_equal(z,z2):
                raise AssertionError(f"Corrupted image mismatch on {subject}")
    return {"subjects":len(subjects),"max_pixel_delta":0,
            "baseline_ms_p50_p95":pct(baseline),"optimized_ms_p50_p95":pct(optimized),
            "hu_max_feature_delta":0,"hu_baseline_ms_p50_p95":pct(hu_baseline),
            "hu_optimized_ms_p50_p95":pct(hu_optimized)}


def compare_logits(reference, scores):
    co, qu = reference
    cn, qn = scores
    return {"coverage_probability_max_abs":float(np.abs(co-cn).max()),
            "hu_probability_max_abs":float(np.abs(qu-qn).max()),
            "coverage_argmax_agreement":float((co.argmax(-1)==cn.argmax(-1)).mean()),
            "hu_argmax_agreement":float((qu.argmax(-1)==qn.argmax(-1)).mean())}


def compare_boxes(reference,current,config):
    seen=agreement=both=0
    max_coordinate_error=max_score_error=0.
    for before,after in zip(reference,current):
        for a,b in zip(before[1],after[1]):
            pa=assemble(a,config["count"],config["threshold"],config["gap"])
            pb=assemble(b,config["count"],config["threshold"],config["gap"])
            seen+=1
            agreement+=(pa is None)==(pb is None)
            if pa is not None and pb is not None:
                both+=1
                max_coordinate_error=max(max_coordinate_error,float(np.abs(np.asarray(pa["box"])-pb["box"]).max()))
                max_score_error=max(max_score_error,abs(pa["score"]-pb["score"]))
    return {"organ_case_pairs":seen,"presence_agreement":agreement/seen,"both_detected":both,
            "box_max_absolute_normalized_delta":max_coordinate_error,"score_max_absolute_delta":max_score_error}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source","partitions","base","joint","output"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--device",default="cpu",choices=("cpu","cuda"))
    parser.add_argument("--cpu-smoke",action="store_true",help="Only three tune subjects for CPU smoke.")
    parser.add_argument("--repeats",type=int,default=3)
    args=parser.parse_args()
    if args.repeats<1:
        parser.error("--repeats must be positive")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    device=torch.device(args.device)
    state=torch.load(args.joint,map_location="cpu",weights_only=True)
    config=state["config"]
    subjects=sorted(json.loads(args.partitions.read_text())["subjects"]["tune"])
    if args.cpu_smoke:
        if device.type!="cpu":
            parser.error("--cpu-smoke requires CPU")
        subjects=subjects[:3]
    args.output.mkdir(parents=True,exist_ok=False)
    report={"config":config,"split":"tune","subjects":len(subjects),
            "checkpoint_sha256":hashlib.sha256(args.joint.read_bytes()).hexdigest(),
            "device":str(device),"torch_version":torch.__version__,"cpu_smoke":args.cpu_smoke,
            "repeats":args.repeats,"preprocessing":validate_preprocessing(args.source,subjects,config),"variants":{}}
    print("preprocessing",report["preprocessing"],flush=True)
    cases=prepare(args.source,subjects,"tune",size=config["size"],count=config["count"])
    if args.cpu_smoke:
        # CPU smoke tests actual raw cases only; no macro quality metric claim.
        cases=[case for case in cases if case["original"]]
    ref_scores=None
    ref_rows=None
    modes=["baseline","packed","fused"]
    if device.type=="cuda":
        modes.append("fused_half")
    modes.append("fused_fast")
    for mode in modes:
        model=load_model(args.base,state,mode,device)
        # Warm up the exact model and input shape before resetting memory stats.
        for _ in range(3):
            run_case(model,cases[0]["gray"],cases[0]["hu"],state,config,device,mode)
        if device.type=="cuda":
            torch.cuda.reset_peak_memory_stats(device)
        rows=[]
        prob_c,prob_q=[],[]
        for case in cases:
            rec,c,q,pc,pq,_=run_case(model,case["gray"],case["hu"],state,config,device,mode)
            rows.append((case,rec,c,q))
            prob_c.append(pc)
            prob_q.append(pq)
        scores=(np.stack(prob_c),np.stack(prob_q))
        if ref_scores is None:
            ref_scores=scores
            ref_rows=rows
        comparison=compare_logits(ref_scores,scores)
        comparison.update(compare_boxes(ref_rows,rows,config))
        stages,processed,total=[],[],[]
        peaks=[]
        for subject in subjects:
            # Time the raw NIfTI path, loaded once per subject; loading is separately recorded.
            start=perf_counter()
            ct,_=load_volume(args.source/subject/"ct.nii.gz")
            loaded=perf_counter()
            preprocess=sampled_input if mode=="baseline" else fast_sampled_input
            hu_features=intensity_features if mode=="baseline" else fast_hu_features
            values=ct.ravel(order="K")
            sample=values[::max(1,values.size//80000)]
            # Stage timings use synchronization boundaries; do not reuse them
            # for the complete asynchronous pipeline benchmark.
            sync(device)
            started=perf_counter()
            gray,_=preprocess(ct,config["size"],config["count"])
            hu=hu_features(sample)
            prepared=perf_counter()
            *_,timing=run_case(model,gray,hu,state,config,device,mode,profile=True)
            stages.append([1000*(prepared-started),*timing[:3]])
            for _ in range(args.repeats):
                if device.type=="cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                started=perf_counter()
                gray,_=preprocess(ct,config["size"],config["count"])
                values=ct.ravel(order="K")
                hu=hu_features(values[::max(1,values.size//80000)])
                run_case(model,gray,hu,state,config,device,mode,profile=False)
                finished=perf_counter()
                processed.append(1000*(finished-started))
                total.append(1000*(finished-started+loaded-start))
                if device.type=="cuda":
                    peaks.append(torch.cuda.max_memory_allocated(device)/2**20)
            del ct
        result={"stages":["native_sample_and_HU","input_transfer","forward","NMS_assembly_and_aux"],
                "stages_ms_p50_p95":pct(stages),"processing_ms_p50_p95":pct(processed),
                "load_plus_processing_ms_p50_p95":pct(total),
                "probability_equivalence":comparison,"peak_allocated_mib":max(peaks) if peaks else None}
        if not args.cpu_smoke:
            result["metrics"]=metrics(rows,config)
        report["variants"][mode]=result
        (args.output/"results.json").write_text(json.dumps(report,indent=2))
        print(mode,result,flush=True)
        del model
        gc.collect()
        if device.type=="cuda":
            torch.cuda.empty_cache()


if __name__=="__main__":
    main()
