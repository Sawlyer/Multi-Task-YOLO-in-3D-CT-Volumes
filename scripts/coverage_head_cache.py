"""Cache frozen joint-YOLO coverage features on development CTs only."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter

import nibabel as nib
import numpy as np
import torch

from prjiav.cohort import ORGANS
from scripts.research_sampling import scenarios
from scripts.research_speed import fast_hu_features, fast_sampled_input, load_model, packed_decode, tensor_inputs


def digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def axial_extents(mask):
    """Store exact mask occupancy and in-plane bounding extents per native slice."""
    mass = np.count_nonzero(mask, axis=(0, 1))
    lower, upper = [], []
    for axis in (0, 1):
        plane_projection = mask.any(axis=1-axis)
        lower.append(np.argmax(plane_projection, axis=0))
        upper.append(mask.shape[axis] - np.argmax(plane_projection[::-1], axis=0))
    return mass, np.stack(lower), np.stack(upper)


def crop_targets(extents, start, stop, shape):
    cover, present, boxes = [], [], []
    for mass, lower, upper in extents:
        total, kept = int(mass.sum()), int(mass[start:stop].sum())
        cover.append(-1 if not total else 2 if not kept else 0 if kept == total else 1)
        present.append(1 if kept else -1)
        if kept:
            occupied = np.flatnonzero(mass[start:stop]) + start
            lo = [*lower[:, occupied].min(axis=1), occupied[0]-start]
            hi = [*upper[:, occupied].max(axis=1), occupied[-1]+1-start]
            boxes.append((np.asarray([lo, hi])/shape).ravel().tolist())
        else:
            boxes.append([0.] * 6)
    return cover, present, boxes


def train_cuts(depth, extents, rng):
    """Include natural/percentage cuts and organ-boundary crops for partial-class support."""
    minimum = max(1, depth//4)
    cuts = [(0, depth)]
    remove = int(depth * rng.choice([.25, .4]))
    cuts.append((remove, depth) if rng.integers(2) else (0, depth-remove))
    cuts.append((0, depth-int(depth*.55)) if rng.integers(2) else (int(depth*.55), depth))
    cuts.append((int(depth*rng.uniform(.10,.24)), depth-int(depth*rng.uniform(.10,.24))))
    known = [extent[0] for extent in extents if np.count_nonzero(extent[0]) > 1]
    for i in rng.permutation(len(known))[:2]:
        mass = known[i]
        side = bool(rng.integers(2))
        fraction = rng.uniform(.2, .8)
        boundary = int(np.searchsorted(mass.cumsum(), mass.sum()*fraction))
        candidate = (boundary, depth) if side else (0, boundary)
        if candidate[1]-candidate[0] < minimum:
            candidate = (0, boundary) if side else (boundary, depth)
        if candidate[1]-candidate[0] >= minimum and 0 < mass[candidate[0]:candidate[1]].sum() < mass.sum():
            cuts.append(candidate)
    return list(dict.fromkeys((a,b) for a,b in cuts if a < b))


def train_scenarios(source, subject):
    folder = source / subject
    image = nib.as_closest_canonical(nib.load(folder/'ct.nii.gz'))
    ct = image.get_fdata(dtype=np.float32)
    extents = []
    for organ in ORGANS:
        mask = nib.as_closest_canonical(nib.load(folder/'segmentations'/f'{organ}.nii.gz'))
        if mask.shape != ct.shape or not np.allclose(mask.affine, image.affine):
            raise ValueError(f'Incompatible CT/mask grids for {subject}')
        extents.append(axial_extents(np.asarray(mask.dataobj) != 0))
    depth = ct.shape[2]
    rng = np.random.default_rng([2032, int(subject[1:]), 40])
    for start, stop in train_cuts(depth, extents, rng):
        crop = ct[:, :, start:stop]
        cover, present, boxes = crop_targets(extents, start, stop, crop.shape)
        values = crop.ravel(order='K')
        hu = fast_hu_features(values[::max(1,values.size//80000)])
        case = dict(subject=subject, original=(start==0 and stop==depth), quality=0,
                    cover=cover, present=present, boxes=boxes, hu=hu)
        yield case, crop, None


@torch.inference_mode()
def collect(args, splits):
    device = torch.device('cuda')
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    model = load_model(args.base, state, 'packed', device)
    config = {**state['config'], 'size': 320, 'count': 40, 'threshold': .1, 'gap': 0, 'mode': 'baseline'}
    hook_values = []
    def cache_features(module, inputs):
        hook_values.append(inputs[0].detach())
    handle = model.auxiliary.coverage.register_forward_pre_hook(cache_features)
    times = {}
    for group, subjects in splits.items():
        generator = train_scenarios if group == 'train' else scenarios
        start = perf_counter()
        rows = 0
        with gzip.open(args.output/f'{group}.jsonl.gz','wt',encoding='utf-8',compresslevel=3) as file:
            for i, subject in enumerate(subjects):
                for case, volume, transform in generator(args.source, subject):
                    gray, _ = fast_sampled_input(volume, config['size'], config['count'], transform)
                    x, y = tensor_inputs(gray, case['hu'], state, device)
                    hook_values.clear()
                    with torch.autocast('cuda'):
                        prediction, cover, quality = model(x,y)
                    head_features = hook_values[0][0].float().cpu().tolist()
                    cover = cover + torch.tensor(config.get('coverage_bias',[0.]*3),device=device)
                    quality = quality + torch.tensor(config.get('hu_bias',[0.]*5),device=device)
                    cover, quality = cover[0].float().cpu(), quality[0].float().cpu()
                    records = packed_decode(prediction, config['count'], config['size'])
                    row = {k:v for k,v in case.items() if k!='hu'}
                    row.update(head_features=head_features, coverage_logits=cover.tolist(), hu_logits=quality.tolist(),
                               coverage_prediction=cover.argmax(-1).tolist(), hu_prediction=int(quality.argmax()), detections=records)
                    file.write(json.dumps(row,separators=(',',':'))+'\n')
                    rows += 1
                file.flush()
                if (i+1) % 4 == 0 or i+1 == len(subjects):
                    print(group,i+1,'/',len(subjects),'CT',rows,'rows',flush=True)
        times[group] = {'seconds':perf_counter()-start,'rows':rows}
    handle.remove()
    return times


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('source','partitions','base','checkpoint','output'):
        parser.add_argument(key,type=Path)
    parser.add_argument('--subjects',type=int,default=128)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(2032)
    partitions=json.loads(args.partitions.read_text())['subjects']
    rng=np.random.default_rng(2032)
    splits={'train':sorted(rng.choice(partitions['train'],args.subjects,replace=False).tolist()),'tune':sorted(partitions['tune'])}
    if set(splits['train']) & set(splits['tune']):
        raise ValueError('Development split overlap')
    metadata=dict(partitions_sha256=digest(args.partitions),base_sha256=digest(args.base),checkpoint_sha256=digest(args.checkpoint),
                  splits=splits,count=40,size=320,seed=2032,torch=torch.__version__,gpu=torch.cuda.get_device_name(),
                  train_scenario='native, 25/40%, 55%, two-sided, up to 2 organ-mass-guided crops; no HU corruption',
                  tune_scenario='scripts.research_sampling.scenarios unchanged')
    (args.output/'metadata.json').write_text(json.dumps(metadata,indent=2))
    metadata['runtime']=collect(args,splits)
    (args.output/'metadata.json').write_text(json.dumps(metadata,indent=2))


if __name__=='__main__':
    main()
