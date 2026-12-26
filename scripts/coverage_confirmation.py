"""Confirm coverage-only candidates on a sealed, unused cohort."""
import argparse
from contextlib import ExitStack
import gc
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter

import nibabel as nib
import numpy as np
import torch

from prjiav.cohort import ORGANS
from prjiav.coverage_runtime import CoverageFilter
from prjiav.infer import load_volume
from prjiav.train import f1
from scripts.confirm_joint_filter import paired
from scripts.coverage_head_cache import axial_extents, crop_targets
from scripts.research_confirmation import aggregate, public_case
from scripts.research_policy import metrics
from scripts.research_sampling import scenarios


def digest(path):
    with Path(path).open('rb') as file:
        return hashlib.file_digest(file,'sha256').hexdigest()


def additional_crops(source, subject):
    folder = source/subject
    image = nib.as_closest_canonical(nib.load(folder/'ct.nii.gz'))
    ct = image.get_fdata(dtype=np.float32)
    extents=[]
    for organ in ORGANS:
        mask = nib.as_closest_canonical(nib.load(folder/'segmentations'/f'{organ}.nii.gz'))
        if mask.shape != ct.shape or not np.allclose(mask.affine,image.affine):
            raise ValueError(f'Unaligned mask for {subject}')
        extents.append(axial_extents(np.asarray(mask.dataobj)!=0))
    depth = ct.shape[2]
    for label, start, stop in [('remove_first_15pct',max(1,int(depth*.15)),depth),
                               ('remove_last_15pct',0,depth-max(1,int(depth*.15))),
                               ('remove_first_60pct',int(depth*.60),depth)]:
        if start>=stop:
            continue
        crop = ct[:,:,start:stop]
        cover,present,boxes = crop_targets(extents,start,stop,crop.shape)
        yield dict(subject=subject,original=False,quality=0,cover=cover,present=present,boxes=boxes,
                   stress=label),crop,None


def confirmation_scenarios(source,subject):
    for case,volume,transform in scenarios(source,subject):
        yield {**public_case(case),'stress':None},volume,transform
    yield from additional_crops(source,subject)


def coverage_summary(rows):
    target = np.asarray([r['cover'] for r in rows]).ravel()
    prediction = np.asarray([r['coverage_prediction'] for r in rows]).ravel()
    confusion = np.zeros((3,3),dtype=int)
    for y,p in zip(target,prediction):
        if y>=0:
            confusion[y,p]+=1
    by_organ = {organ:f1(np.asarray([r['cover'][i] for r in rows]),
                         np.asarray([r['coverage_prediction'][i] for r in rows]),range(3))
                for i,organ in enumerate(ORGANS)}
    return dict(**f1(target,prediction,range(3)),confusion=confusion.tolist(),by_organ=by_organ)


def paired_stress(reference,other):
    grouped = {r['subject'] for r in reference}
    names = sorted(grouped)
    a = {name:[r for r in reference if r['subject']==name] for name in names}
    b = {name:[r for r in other if r['subject']==name] for name in names}
    def evaluate(group,indices):
        rows=[r for i in indices for r in group[names[i]]]
        return coverage_summary(rows)['macro']
    rng=np.random.default_rng(2037)
    draws=rng.integers(len(names),size=(500,len(names)))
    deltas=[evaluate(b,d)-evaluate(a,d) for d in draws]
    return {'delta':evaluate(b,range(len(names)))-evaluate(a,range(len(names))),
            'ci95':np.percentile(deltas,[2.5,97.5]).tolist()}


def frozen_check(args,protocol):
    if digest(args.source/'manifest.json') != protocol['manifest_sha256']:
        raise ValueError('Confirmation cohort mismatch')
    if digest(args.base)!=protocol['base_sha256'] or digest(args.checkpoint)!=protocol['checkpoint_sha256']:
        raise ValueError('Base or joint checkpoint mismatch')
    for c in protocol['candidates']:
        for name in ('head','geometry'):
            if name in c and digest(c[name])!=c[name+'_sha256']:
                raise ValueError(f'Frozen {name} mismatch for {c["name"]}')


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('source','base','checkpoint','protocol','output'):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    protocol=json.loads(args.protocol.read_text())
    frozen_check(args,protocol)
    subjects=sorted(json.loads((args.source/'manifest.json').read_text())['subjects'])
    if len(subjects)!=protocol['subjects'] or len(subjects)!=60:
        raise ValueError('Expected 60 reserved subjects')
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'protocol.json').write_bytes(args.protocol.read_bytes())
    torch.set_num_threads(2)
    torch.manual_seed(2032)
    candidates=protocol['candidates']
    evaluations={c['name']:{'rows':[],'boxes':[]} for c in candidates}
    models={c['name']:CoverageFilter(args.base,args.checkpoint,c) for c in candidates}
    with ExitStack() as stack:
        files={name:stack.enter_context(gzip.open(args.output/f'{name}.jsonl.gz','wt',encoding='utf-8')) for name in models}
        for i,subject in enumerate(subjects):
            spacing=nib.as_closest_canonical(nib.load(args.source/subject/'ct.nii.gz')).header.get_zooms()[:3]
            for case,volume,transform in confirmation_scenarios(args.source,subject):
                for name,model in models.items():
                    predicted,boxes=model.predict(volume,transform,spacing)
                    row={**case,**predicted}
                    evaluations[name]['rows'].append(row)
                    evaluations[name]['boxes'].append(boxes)
                    files[name].write(json.dumps({**row,'proposals':boxes})+'\n')
            if (i+1)%5==0:
                print('confirmation',i+1,'/',len(subjects),flush=True)
    del models,model
    gc.collect();torch.cuda.empty_cache()
    reference=evaluations[candidates[0]['name']]
    output={};records={};stress={}
    for candidate in candidates:
        name=candidate['name']
        data=evaluations[name]
        pairs=[(r,p) for r,p in zip(data['rows'],data['boxes']) if r['stress'] is None]
        rows=[r for r,p in pairs];boxes=[p for r,p in pairs]
        results=metrics(rows,boxes)
        records[name],false_boxes=aggregate(rows,boxes)
        stress[name]=[r for r in data['rows'] if r['stress'] is not None]
        comparisons=dict(detection_exact=sum(r['detections']==a['detections'] for r,a in zip(data['rows'],reference['rows'])),
                         hu_logits_exact=sum(r['hu_logits']==a['hu_logits'] for r,a in zip(data['rows'],reference['rows'])),
                         hu_argmax_exact=sum(r['hu_prediction']==a['hu_prediction'] for r,a in zip(data['rows'],reference['rows'])),
                         cases=len(data['rows']))
        model=CoverageFilter(args.base,args.checkpoint,candidate)
        timing=[];peaks=[]
        # Isolated model; verify actual runtime against accuracy path on original CTs.
        original_by_subject={r['subject']:r for r in rows if r['original']}
        for i,subject in enumerate(subjects):
            start=perf_counter();volume,affine=load_volume(args.source/subject/'ct.nii.gz');loaded=perf_counter()
            torch.cuda.reset_peak_memory_stats()
            predicted,_=model.predict(volume,spacing=nib.affines.voxel_sizes(affine))
            torch.cuda.synchronize();end=perf_counter()
            if predicted['coverage_prediction']!=original_by_subject[subject]['coverage_prediction']:
                raise RuntimeError(f'Accuracy/runtime mismatch: {name}')
            if i:
                timing.append([(loaded-start)*1000,(end-loaded)*1000,(end-start)*1000])
                peaks.append(torch.cuda.max_memory_allocated()/2**20)
        output[name]=dict(metrics=results,coverage_detail=coverage_summary([r for r in rows if r['quality']==0]),
                          stress_coverage=coverage_summary(stress[name]),
                          stress_by_variant={label:coverage_summary([r for r in stress[name] if r['stress']==label])
                                             for label in sorted({r['stress'] for r in stress[name]})},
                          parameters=model.parameters,p50_ms=np.percentile(timing,50,axis=0).tolist(),
                          p95_ms=np.percentile(timing,95,axis=0).tolist(),peak_mib=max(peaks),
                          simulated_coverage_boxes=false_boxes,equivalence=comparisons)
        print(name,output[name]['metrics']['coverage']['macro'],output[name]['stress_coverage']['macro'],
              output[name]['p50_ms'][1],comparisons,flush=True)
        (args.output/'partial.json').write_text(json.dumps(output,indent=2))
        del model;gc.collect();torch.cuda.empty_cache()
    reference_name=candidates[0]['name']
    result=dict(subjects=len(subjects),gpu=torch.cuda.get_device_name(),torch=torch.__version__,results=output,
                paired_bootstrap={n:paired(records[reference_name],r) for n,r in records.items() if n!=reference_name},
                paired_stress={n:paired_stress(stress[reference_name],r) for n,r in stress.items() if n!=reference_name})
    (args.output/'results.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
