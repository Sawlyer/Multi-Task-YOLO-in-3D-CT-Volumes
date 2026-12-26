"""Low-cost CT filter using transferred slice YOLO and native HU features."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from prjiav.annotations import physical_box
from prjiav.cohort import ORGANS
from prjiav.hu_reference import intensity_features
from prjiav.infer import load_volume


AMOS_NAMES = {"liver": "liver", "kidney_left": "left kidney",
              "kidney_right": "right kidney", "spleen": "spleen"}


def input_slice(plane, orientation):
    values = np.clip(plane, -160, 240)
    span = float(values.max() - values.min())
    gray = ((values - values.min()) * (255. / span)).astype(np.uint8) if span else np.zeros_like(plane, dtype=np.uint8)
    if orientation == "xy":
        gray = gray.T
    elif orientation == "flip":
        gray = gray[::-1, ::-1]
    return np.repeat(gray[:, :, None], 3, axis=2).copy()


def input_triplet(volume, index, orientation, transform=None):
    channels=[]
    for z in np.clip([index-1,index,index+1],0,volume.shape[2]-1):
        plane=volume[:,:,z]
        channels.append(input_slice(transform(plane) if transform else plane,orientation)[:,:,0])
    return np.stack(channels,axis=-1)


def native_box(box, orientation):
    x0, y0, x1, y1 = box
    if orientation == "xy":
        return [x0, y0, x1, y1]
    if orientation == "flip":
        return [1-y1, 1-x1, 1-y0, 1-x0]
    return [y0, x0, y1, x1]


def assemble(detections, count, threshold, max_gap=0):
    """Keep the strongest run; allow a fixed number of missed sampled planes."""
    best = {}
    for z, score, box in detections:
        if score >= threshold and (z not in best or score > best[z][0]):
            best[z] = (score, box)
    runs = []
    for z in sorted(best):
        if not runs or z - runs[-1][-1] > max_gap + 1:
            runs.append([])
        runs[-1].append(z)
    if not runs:
        return None
    run = max(runs, key=lambda group: sum(best[z][0] for z in group))
    boxes = np.asarray([best[z][1] for z in run])
    low, high = boxes[:, :2].min(0), boxes[:, 2:].max(0)
    score = float(np.mean([best[z][0] for z in run]))
    return {"box": [*low.tolist(), run[0] / count, *high.tolist(), (run[-1] + 1) / count],
            "score": score, "planes": len(run), "peak": max(best[z][0] for z in run)}


class SliceLocalizer:
    def __init__(self, weights, device="0", half=True):
        from ultralytics import YOLO
        self.model = YOLO(str(weights))
        self.device = str(device)
        self.half = half and self.device != "cpu"
        names = {str(name).strip().lower(): int(index) for index, name in self.model.names.items()}
        self.mapping = {}
        for i, organ in enumerate(ORGANS):
            name = organ if organ in names else AMOS_NAMES[organ]
            if name not in names:
                raise ValueError(f"Missing checkpoint class {name}")
            self.mapping[names[name]] = i

    def collect(self, volume, size, count, orientation="yx", batch=12, transform=None, features=False, context=0):
        actual = min(volume.shape[2], count)
        indices = np.floor((np.arange(actual) + .5) * volume.shape[2] / actual).astype(int)
        outputs = [[] for _ in ORGANS]
        pooled = []
        hook = None
        if features:
            if self.model.predictor is None:
                self.collect(volume, size, 1, orientation, batch)
            # Last convolutional feature map before the detection head.
            layer = self.model.predictor.model.model.model[-2]
            hook = layer.register_forward_hook(lambda _, __, out: pooled.append(out.float().mean((2,3)).cpu().numpy()))
        try:
            for start in range(0, actual, batch):
                chosen = indices[start:start+batch]
                if context:
                    # Ultralytics ndarray input is BGR; the training PNG stores RGB.
                    inputs = [input_triplet(volume,index,orientation,transform)[:,:,::-1].copy() for index in chosen]
                else:
                    planes = [volume[:, :, index] for index in chosen]
                    inputs = [input_slice(transform(p) if transform else p, orientation) for p in planes]
                predictions = self.model.predict(inputs, imgsz=size, batch=batch, verbose=False,
                    device=self.device, half=self.half, classes=list(self.mapping), conf=.01, max_det=20)
                for offset, result in enumerate(predictions):
                    for label, score, box in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist(),
                                                  result.boxes.xyxyn.tolist()):
                        outputs[self.mapping[int(label)]].append((start+offset, score, native_box(box, orientation)))
        finally:
            if hook is not None:
                hook.remove()
        if features:
            representations = np.concatenate(pooled)
            if len(representations) != actual:
                raise RuntimeError("Feature map batch differs from sampled planes")
            return outputs, actual, np.concatenate((representations.mean(0), representations.max(0)))
        return outputs, actual

    def locate(self, volume, config):
        records, count = self.collect(volume, config["size"], config["count"], config["orientation"], config["batch"],
                                      context=config.get("context",0))
        return [assemble(record, count, config["threshold"], config["gap"]) for record in records]


class HUFilter:
    def __init__(self, checkpoint):
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.center, self.scale, self.labels = state["center"], state["scale"], state["labels"]
        self.model = nn.Sequential(nn.Linear(self.center.numel(), 48), nn.SiLU(),
                                   nn.Linear(48, len(self.labels))).eval()
        self.model.load_state_dict(state["model"])

    @torch.inference_mode()
    def predict(self, volume):
        values = volume.ravel(order="K")
        sample = values[::max(1, values.size // 80_000)]
        return self.predict_values(sample)

    @torch.inference_mode()
    def predict_values(self, sample):
        features = torch.from_numpy(intensity_features(sample))
        scores = self.model((features - self.center) / self.scale).softmax(0).numpy()
        return dict(zip(self.labels, map(float, scores)))


class SlabHUFilter(HUFilter):
    """Local intensity check, one small classifier over eight axial slabs."""
    def __init__(self, checkpoint):
        super().__init__(checkpoint)
        state=torch.load(checkpoint,map_location="cpu",weights_only=True)
        self.slabs=int(state["slabs"])
        self.threshold=float(state["threshold"])
        self.overlap=bool(state.get("overlap",False))

    @torch.inference_mode()
    def predict(self, volume):
        if volume.shape[2]<self.slabs:
            raise ValueError("Insufficient depth for the calibrated HU slabs")
        features=[]
        if self.overlap:
            depth=volume.shape[2]
            if depth<2*self.slabs:
                raise ValueError("Insufficient depth for overlapping HU slabs")
            data,positions=[],[]
            for indices in np.array_split(np.arange(depth),self.slabs):
                step=max(1,int(volume.shape[0]*volume.shape[1]*len(indices)/10000))
                planes=[volume[:,:,z].ravel(order="K")[::step] for z in indices]
                data.append(np.concatenate(planes))
                positions.append(np.repeat(indices,[len(p) for p in planes]))
            data,z=np.concatenate(data),np.concatenate(positions)
            edges=[p[0] for p in np.array_split(np.arange(depth),2*self.slabs)]+[depth]
            for i in range(len(edges)-2):
                features.append(intensity_features(data[(z>=edges[i])&(z<edges[i+2])]))
        else:
            for slab in np.array_split(volume,self.slabs,axis=2):
                values=slab.ravel(order="K")
                features.append(intensity_features(values[::max(1,values.size//10000)]))
        x=torch.tensor(np.stack(features))
        p=self.model((x-self.center)/self.scale).softmax(-1).numpy()
        slab,anomaly=np.unravel_index(p[:,1:].argmax(),p[:,1:].shape)
        confidence=float(p[slab,anomaly+1])
        category=self.labels[anomaly+1] if confidence>=self.threshold else self.labels[0]
        return {"class":category,"max_defect_score":confidence,"slab":int(slab),"slabs":len(features),
                "scores_by_slab":[dict(zip(self.labels,map(float,row))) for row in p]}


def coverage_features(proposal, count, organ):
    if proposal is None:
        return [0., 0., 0., 0., 0., 0., *np.eye(len(ORGANS))[organ].tolist()]
    box = np.array(proposal["box"])
    size = box[3:] - box[:3]
    return [proposal["score"], proposal["peak"], proposal["planes"]/count, float(np.prod(size)),
            float(min(box[2], 1-box[5])), float(size[2]), *np.eye(len(ORGANS))[organ].tolist()]


def coverage_decision(proposal, count, organ, calibration):
    feat = np.array(coverage_features(proposal, count, organ))
    x = (feat - calibration["center"]) / calibration["scale"]
    logits = x @ np.array(calibration["weight"]).T + calibration["bias"]
    probabilities = np.exp(logits - logits.max())
    probabilities /= probabilities.sum()
    labels = ("covered_proxy", "partially_cropped", "cropped_outside")
    classification = labels[int(probabilities.argmax())]
    if proposal is None and classification != "cropped_outside":
        classification = "indeterminate"
    return classification, dict(zip(labels, map(float, probabilities)))


def coverage_rule(proposal):
    """Return a boundary proxy; absence of a detection is indeterminate."""
    if proposal is None:
        return "indeterminate"
    box=proposal["box"]
    return "partially_cropped" if min(box[2],1-box[5])<=0 else "covered_proxy"


class SharedHeads(nn.Module):
    """Train coverage and HU heads jointly on the frozen YOLO visual features."""
    def __init__(self, feature_dim, hu_dim, geom_dim):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(feature_dim, 32), nn.SiLU())
        self.coverage = nn.Sequential(nn.Linear(32 + geom_dim, 32), nn.SiLU(), nn.Linear(32, 3))
        self.hu = nn.Sequential(nn.Linear(32 + hu_dim, 48), nn.SiLU(), nn.Linear(48, 5))

    def forward(self, visual, geometry, hu):
        shared = self.shared(visual)
        coverage = self.coverage(torch.cat((shared[:,None,:].expand(-1,len(ORGANS),-1), geometry),dim=-1))
        return coverage, self.hu(torch.cat((shared,hu),dim=-1))


def shared_predictions(model, state, features, geometry, hu):
    x = [torch.as_tensor(a, dtype=torch.float32) for a in (features, geometry, hu)]
    x = [(a - state["mean"][i]) / state["scale"][i] for i,a in enumerate(x)]
    return model(*x)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "weights", "hu", "config"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--device", default="0")
    parser.add_argument("--shared-heads", type=Path, help="Joint auxiliary head checkpoint on the transferred YOLO backbone")
    parser.add_argument("--local-hu", action="store_true", help="Use a calibrated eight-slab HU checkpoint")
    args = parser.parse_args()
    torch.set_num_threads(2)
    settings = json.loads(args.config.read_text())
    config = settings.get("config", settings)
    detector = SliceLocalizer(args.weights, args.device)
    if args.shared_heads and args.local_hu:
        parser.error("--local-hu is only available with the specialized HU filter")
    if args.shared_heads:
        state = torch.load(args.shared_heads, map_location="cpu", weights_only=True)
        if hashlib.sha256(args.weights.read_bytes()).hexdigest() != state["weights_sha256"]:
            raise ValueError("Shared auxiliary heads require their frozen YOLO checkpoint")
        if any(config.get(k) != v for k,v in state["config"].items()):
            raise ValueError("Config differs from the shared head training configuration")
        heads = SharedHeads(*state["dims"]).eval()
        heads.load_state_dict(state["model"])
    else:
        hu = SlabHUFilter(args.hu) if args.local_hu else HUFilter(args.hu)
    start = perf_counter()
    ct, affine = load_volume(args.source)
    loaded = perf_counter()
    if args.shared_heads:
        records, count, visual = detector.collect(ct, config["size"], config["count"],
            config["orientation"], config["batch"], features=True)
        boxes = [assemble(r,count,config["threshold"],config["gap"]) for r in records]
        geometry = np.array([coverage_features(p,count,i) for i,p in enumerate(boxes)])
        values = ct.ravel(order="K")
        raw_hu = intensity_features(values[::max(1,values.size//80000)])
        with torch.inference_mode():
            cover_logits, quality_logits = shared_predictions(heads,state,visual[None],geometry[None],raw_hu[None])
        coverage_scores = cover_logits.softmax(-1)[0].tolist()
        from prjiav.hu_reference import CLASSES
        quality = dict(zip(CLASSES,quality_logits.softmax(-1)[0].tolist()))
    else:
        boxes = detector.locate(ct, config)
        quality = hu.predict(ct)
    organs = {}
    for i, (organ, proposal) in enumerate(zip(ORGANS, boxes)):
        if args.shared_heads:
            labels = ("covered_proxy","partially_cropped","cropped_outside")
            probability = dict(zip(labels,coverage_scores[i]))
            category = max(probability,key=probability.get)
            if proposal is None and category != "cropped_outside":
                category = "indeterminate"
        elif "coverage" in config:
            category, probability = coverage_decision(proposal, min(ct.shape[2], config["count"]), i, config["coverage"])
        else:
            category, probability = coverage_rule(proposal), None
        accepted = proposal is not None and category not in ("cropped_outside", "indeterminate")
        bounds = np.asarray(proposal["box"]).reshape(2, 3) * ct.shape if accepted else None
        organs[organ] = {"coverage_proxy": category, "coverage_scores": probability,
                         "detected": accepted, "score": proposal["score"] if proposal else None,
                         "box_ras_mm": physical_box(bounds, affine) if accepted else None}
    print(json.dumps({"organs": organs, "quality_scores": quality,
        "timing_ms": {"load": (loaded-start)*1000, "processing": (perf_counter()-loaded)*1000}}, indent=2))


if __name__ == "__main__":
    main()
