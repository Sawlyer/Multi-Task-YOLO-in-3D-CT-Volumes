"""Evaluate frozen axial and tabular coverage candidates on the reserved 100 CTs."""
import argparse
from contextlib import ExitStack
import gc
import gzip
import json
from pathlib import Path
from time import perf_counter

import nibabel as nib
import numpy as np
import torch

from prjiav.coverage_runtime import CoverageFilter
from prjiav.coverage_v2 import AxialCoverageFilter
from prjiav.coverage_v2_tree import TreeCoverageV2Filter
from prjiav.coverage_v2_adjust import AdjustedCoverageFilter
from prjiav.coverage_v2_projection import ProjectionCoverageFilter,orthogonal_context
from prjiav.infer import load_volume
from scripts.confirm_joint_filter import paired
from scripts.coverage_confirmation import coverage_summary,paired_stress
from scripts.coverage_v2_cache import digest,scenarios
from scripts.research_confirmation import aggregate
from scripts.research_policy import metrics


def verify_protocol(source,base,checkpoint,protocol):
    if digest(source/'manifest.json')!=protocol['manifest_sha256'] or digest(base)!=protocol['base_sha256'] or digest(checkpoint)!=protocol['checkpoint_sha256']:
        raise ValueError('Frozen cohort or checkpoint mismatch')
    for c in protocol['candidates']:
        if len(c.get('heads',[]))!=len(c.get('head_sha256',[])):raise ValueError('Head manifest length mismatch')
        for path,sha in zip(c.get('heads',[]),c.get('head_sha256',[])):
            if digest(path)!=sha:raise ValueError('Head checksum mismatch')
        if 'tree' in c and digest(c['tree'])!=c['tree_sha256']:raise ValueError('Tree checksum mismatch')
        if 'origin' in c and digest(c['origin'])!=c['origin_sha256']:raise ValueError('Origin checksum mismatch')
        if 'projection' in c and digest(c['projection'])!=c['projection_sha256']:raise ValueError('Projection checksum mismatch')


def make_model(base,checkpoint,candidate):
    engine=candidate.get('engine','packed')
    if candidate['kind']=='reference':
        return CoverageFilter(base,checkpoint,{'kind':'reference','engine':engine})
    if candidate['kind']=='tree':
        runtime=TreeCoverageV2Filter(base,checkpoint,candidate['tree'],engine=engine)
    elif candidate['kind']=='projection':
        runtime=ProjectionCoverageFilter(base,checkpoint,candidate['heads'][0],candidate['projection'],engine=engine)
    else:
        runtime=AxialCoverageFilter(base,checkpoint,candidate['heads'],engine=engine,weights=candidate['weights'])
    if candidate.get('calibration') and any(candidate['calibration'].values()):
        return AdjustedCoverageFilter(runtime,candidate)
    return runtime


def public_case(case):
    return {**{k:v for k,v in case.items() if k!='occupancy'},'stress':None if case['group']=='standard' else case['group']}


def axial_interior_rows(rows):
    return [{**r,'cover':[target if eligible else -1 for target,eligible in zip(r['cover'],r['source_axial_interior'])]} for r in rows]


def fraction_error(rows):
    data=[r for r in rows if 'retained_fraction' in r and r['quality']==0]
    if not data:return None
    truth=np.asarray([r['fraction'] for r in data]);pred=np.asarray([r['retained_fraction'] for r in data]);known=truth>=0
    return float(np.abs(truth[known]-pred[known]).mean())


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('source','base','checkpoint','protocol','output'):p.add_argument(key,type=Path)
    args=p.parse_args();protocol=json.loads(args.protocol.read_text())
    verify_protocol(args.source,args.base,args.checkpoint,protocol)
    subjects=sorted(json.loads((args.source/'manifest.json').read_text())['subjects'])
    if len(subjects)!=100:raise ValueError('Expected 100 reserved subjects')
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'protocol.json').write_bytes(args.protocol.read_bytes())
    torch.set_num_threads(2);torch.manual_seed(2039)
    candidates=protocol['candidates'];names=[c['name'] for c in candidates]
    data={name:dict(rows=[],boxes=[]) for name in names}
    models={c['name']:make_model(args.base,args.checkpoint,c) for c in candidates}
    # Share the frozen detector output across all candidates using the same precision.
    extractors={c.get('engine','packed'):models[c['name']].frozen for c in candidates if c['kind']!='reference'}
    if 'packed' not in extractors:raise ValueError('Expected a packed axial candidate')
    with ExitStack() as stack:
        files={name:stack.enter_context(gzip.open(args.output/f'{name}.jsonl.gz','wt',encoding='utf-8')) for name in names}
        for i,subject in enumerate(subjects):
            for case,volume,spacing,transform in scenarios(args.source,subject):
                extracted={engine:extractor.extract(volume,spacing,transform,True,True) for engine,extractor in extractors.items()}
                projection=orthogonal_context(volume,transform) if any(c['kind']=='projection' for c in candidates) else None
                for candidate in candidates:
                    name=candidate['name'];features,row,boxes=extracted[candidate.get('engine','packed')]
                    if candidate['kind']=='projection':
                        row,boxes=models[name].apply_features(features,row,boxes,projection)
                    elif candidate['kind']!='reference':
                        row,boxes=models[name].apply_features(features,row,boxes)
                    row={**public_case(case),**row}
                    data[name]['rows'].append(row);data[name]['boxes'].append(boxes)
                    files[name].write(json.dumps({**row,'proposals':boxes})+'\n')
            if (i+1)%10==0:print('confirm',i+1,'/',len(subjects),flush=True)
    del models,extractors;gc.collect();torch.cuda.empty_cache()
    reference=data[names[0]];results={};standard_records={};stress_records={}
    for candidate in candidates:
        name=candidate['name'];rows=data[name]['rows'];boxes=data[name]['boxes']
        standard=[(r,b) for r,b in zip(rows,boxes) if r['stress'] is None]
        standard_rows=[r for r,b in standard];standard_boxes=[b for r,b in standard]
        stress=[r for r in rows if r['stress'] is not None];stress_records[name]=stress
        standard_records[name],false_boxes=aggregate(standard_rows,standard_boxes)
        model=make_model(args.base,args.checkpoint,candidate)
        timing=[];peaks=[]
        original={r['subject']:r for r in standard_rows if r['original']}
        for i,subject in enumerate(subjects):
            start=perf_counter();volume,affine=load_volume(args.source/subject/'ct.nii.gz');loaded=perf_counter()
            torch.cuda.reset_peak_memory_stats()
            r,_=model.predict(volume,spacing=nib.affines.voxel_sizes(affine));torch.cuda.synchronize();end=perf_counter()
            if r['coverage_prediction']!=original[subject]['coverage_prediction']:
                raise RuntimeError(f'Runtime prediction mismatch for {name}')
            if i:
                timing.append([(loaded-start)*1000,(end-loaded)*1000,(end-start)*1000]);peaks.append(torch.cuda.max_memory_allocated()/2**20)
        result=dict(metrics=metrics(standard_rows,standard_boxes),coverage_detail=coverage_summary([r for r in standard_rows if r['quality']==0]),
                    axial_interior_coverage=coverage_summary(axial_interior_rows([r for r in standard_rows if r['quality']==0])),
                    axial_interior_stress=coverage_summary(axial_interior_rows(stress)),
                    stress_coverage=coverage_summary(stress),combined_coverage=coverage_summary([r for r in rows if r['quality']==0]),
                    stress_by_variant={label:coverage_summary([r for r in stress if r['stress']==label]) for label in sorted({r['stress'] for r in stress})},
                    fraction_mae=fraction_error(rows),parameters=model.parameters,extra_tree_nodes=getattr(model,'nodes',0),
                    p50_ms=np.percentile(timing,50,axis=0).tolist(),p95_ms=np.percentile(timing,95,axis=0).tolist(),peak_mib=max(peaks),
                    simulated_coverage_boxes=false_boxes,equivalence=dict(cases=len(rows),
                        detection_exact=sum(r['detections']==a['detections'] for r,a in zip(rows,reference['rows'])),
                        hu_logits_exact=sum(r['hu_logits']==a['hu_logits'] for r,a in zip(rows,reference['rows'])),
                        hu_argmax_exact=sum(r['hu_prediction']==a['hu_prediction'] for r,a in zip(rows,reference['rows']))))
        results[name]=result
        print(name,result['metrics']['coverage']['macro'],result['stress_coverage']['macro'],result['p50_ms'][1],result['equivalence'],flush=True)
        (args.output/'partial.json').write_text(json.dumps(results,indent=2))
        del model;gc.collect();torch.cuda.empty_cache()
    # Interleaved measurements avoid disk/cache and fixed-order bias.
    models={c['name']:make_model(args.base,args.checkpoint,c) for c in candidates};rng=np.random.default_rng(2041)
    latency={name:[] for name in names}
    for i,subject in enumerate(subjects):
        volume,affine=load_volume(args.source/subject/'ct.nii.gz');spacing=nib.affines.voxel_sizes(affine)
        for _ in range(2):
            for name in rng.permutation(names):
                torch.cuda.synchronize();start=perf_counter();models[name].predict(volume,spacing=spacing);torch.cuda.synchronize()
                if i:latency[name].append((perf_counter()-start)*1000)
        if (i+1)%20==0:print('interleaved',i+1,'/',len(subjects),flush=True)
    baseline=np.asarray(latency[names[0]])
    for name in names:
        results[name]['interleaved']=dict(p50_ms=float(np.median(latency[name])),p95_ms=float(np.percentile(latency[name],95)),
                                         paired_delta_ms=float(np.median(np.asarray(latency[name])-baseline)),samples=len(latency[name]))
    result=dict(subjects=len(subjects),torch=torch.__version__,gpu=torch.cuda.get_device_name(),results=results,
                paired_bootstrap={n:paired(standard_records[names[0]],v) for n,v in standard_records.items() if n!=names[0]},
                paired_stress={n:paired_stress(stress_records[names[0]],v) for n,v in stress_records.items() if n!=names[0]})
    (args.output/'results.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
