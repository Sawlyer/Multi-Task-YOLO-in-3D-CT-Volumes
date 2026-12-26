"""One independent confirmation of frozen coverage-v3 candidates on 100 CTs."""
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

from prjiav.coverage_v2_projection import orthogonal_context
from prjiav.coverage_v3_cube import context_cube
from prjiav.coverage_v3_runtime import CoverageV3Filter
from prjiav.coverage_v3_seg import CHANNELS,COMPRESSED
from prjiav.infer import load_volume
from scripts.confirm_joint_filter import paired
from scripts.coverage_confirmation import coverage_summary,paired_stress
from scripts.coverage_v2_cache import digest,scenarios
from scripts.research_confirmation import aggregate
from scripts.research_policy import metrics


def verify(source,base,checkpoint,mask,teacher_protocol,protocol):
    for key,path in [('manifest_sha256',source/'manifest.json'),('base_sha256',base),('checkpoint_sha256',checkpoint),('mask_sha256',mask),('teacher_protocol_sha256',teacher_protocol)]:
        if digest(path)!=protocol[key]:raise ValueError(f'Protocol mismatch: {key}')
    for candidate in protocol['candidates']:
        heads=candidate.get('heads',[]);hashes=candidate.get('head_sha256',[])
        if len(heads)!=len(hashes):raise ValueError('Head manifest malformed')
        for path,sha in zip(heads,hashes):
            if digest(path)!=sha:raise ValueError('Head digest mismatch')
        for key in ('tree','cube','dense'):
            if key in candidate and digest(candidate[key])!=candidate[key+'_sha256']:raise ValueError(f'{key} digest mismatch')


def subgroup(rows,interior):
    return [{**r,'cover':[target if eligible==interior else -1 for target,eligible in zip(r['cover'],r['source_axial_interior'])]} for r in rows]


def fraction_error(rows):
    rows=[r for r in rows if r['quality']==0 and 'retained_fraction' in r]
    if not rows:return None
    truth=np.asarray([r['fraction'] for r in rows]);pred=np.asarray([r['retained_fraction'] for r in rows]);known=truth>=0
    return float(np.abs(truth[known]-pred[known]).mean())


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('source','base','checkpoint','mask','teacher_protocol','protocol','output'):p.add_argument(key,type=Path)
    args=p.parse_args();protocol=json.loads(args.protocol.read_text());verify(args.source,args.base,args.checkpoint,args.mask,args.teacher_protocol,protocol)
    subjects=sorted(json.loads((args.source/'manifest.json').read_text())['subjects'])
    if len(subjects)!=100:raise ValueError('Expected 100 reserved subjects')
    args.output.mkdir(parents=True,exist_ok=False);(args.output/'protocol.json').write_bytes(args.protocol.read_bytes())
    torch.set_num_threads(2);torch.manual_seed(2047)
    candidates=protocol['candidates'];names=[c['name'] for c in candidates]
    def make(c):return CoverageV3Filter(args.base,args.checkpoint,args.mask,args.teacher_protocol,c)
    models={c['name']:make(c) for c in candidates};data={name:dict(rows=[],boxes=[]) for name in names}
    # Use one frozen detector pass per precision; mask summaries are calculated
    # once for the candidates that use them. The timed runtime below is isolated.
    engines={c.get('engine','packed') for c in candidates}
    extractors={};teachers={}
    for engine in engines:
        group=[models[c['name']] for c in candidates if c.get('engine','packed')==engine]
        extractors[engine]=max(group,key=lambda m:m.needs_segment).frozen
        teachers[engine]=next((m.teacher for m in group if m.needs_teacher),None)
    with ExitStack() as stack:
        files={name:stack.enter_context(gzip.open(args.output/f'{name}.jsonl.gz','wt',encoding='utf-8')) for name in names}
        for i,subject in enumerate(subjects):
            for case,volume,spacing,transform in scenarios(args.source,subject):
                extracted={engine:extractor.extract(volume,spacing,transform,True,True) for engine,extractor in extractors.items()}
                projection=orthogonal_context(volume,transform) if any(t is not None for t in teachers.values()) else None
                cube=context_cube(volume,transform) if any(m.cube is not None for m in models.values()) else None
                teacher_data={}
                for engine,teacher in teachers.items():
                    if teacher is not None:
                        features,_,_=extracted[engine];batch={k:v[None] for k,v in features.items()}
                        teacher_data[engine]=(teacher(batch,torch.from_numpy(projection).cuda()[None]),teacher.last_origin)
                    else:teacher_data[engine]=(None,None)
                truth={**{k:v for k,v in case.items() if k!='occupancy'},'stress':None if case['group']=='standard' else case['group']}
                for candidate in candidates:
                    name=candidate['name'];model=models[name];engine=candidate.get('engine','packed');features,row,boxes=extracted[engine]
                    if not model.endpoints:
                        features={k:(v[1:-1] if k in ('visual','evidence','segment','positions') else v) for k,v in features.items()}
                    rt_logits,rt_origin=teacher_data[engine]
                    predicted,boxes=model.apply_features(features,row,boxes,projection,rt_logits,rt_origin,cube)
                    if model.dense is not None:predicted=model.apply_dense(predicted,volume,transform)
                    out={**truth,**predicted};data[name]['rows'].append(out);data[name]['boxes'].append(boxes)
                    files[name].write(json.dumps({**out,'proposals':boxes})+'\n')
            if (i+1)%10==0:print('confirm',i+1,'/',len(subjects),flush=True)
    del models,extractors,teachers;gc.collect();torch.cuda.empty_cache()
    reference=data[names[0]];results={};standard_records={};stress_records={}
    for candidate in candidates:
        name=candidate['name'];rows=data[name]['rows'];boxes=data[name]['boxes'];standard=[(r,b) for r,b in zip(rows,boxes) if r['stress'] is None]
        sr=[r for r,b in standard];sb=[b for r,b in standard];clean=[r for r in sr if r['quality']==0];stress=[r for r in rows if r['stress'] is not None]
        standard_records[name],false_boxes=aggregate(sr,sb);stress_records[name]=stress
        model=make(candidate);timing=[];peaks=[];original={r['subject']:r for r in sr if r['original']}
        for i,subject in enumerate(subjects):
            start=perf_counter();volume,affine=load_volume(args.source/subject/'ct.nii.gz');loaded=perf_counter();torch.cuda.reset_peak_memory_stats()
            r,_=model.predict(volume,spacing=nib.affines.voxel_sizes(affine));torch.cuda.synchronize();end=perf_counter()
            if r['coverage_prediction']!=original[subject]['coverage_prediction']:
                raise RuntimeError(f'Runtime prediction mismatch for {name}')
            if i:timing.append([(loaded-start)*1000,(end-loaded)*1000,(end-start)*1000]);peaks.append(torch.cuda.max_memory_allocated()/2**20)
        result=dict(metrics=metrics(sr,sb),coverage_detail=coverage_summary(clean),stress_coverage=coverage_summary(stress),
                    axial_interior_coverage=coverage_summary(subgroup(clean,True)),axial_contact_coverage=coverage_summary(subgroup(clean,False)),
                    axial_interior_stress=coverage_summary(subgroup(stress,True)),combined_coverage=coverage_summary(clean+stress),
                    stress_by_variant={label:coverage_summary([r for r in stress if r['stress']==label]) for label in sorted({r['stress'] for r in stress})},
                    fraction_mae=fraction_error(rows),parameters=model.parameters,extra_tree_nodes=model.nodes,
                    fixed_projection_coefficients=sum(a*b for a,b in zip(CHANNELS,COMPRESSED)) if model.needs_segment else 0,
                    dense_escalation_rate=float(np.mean([r.get('dense_escalated',False) for r in rows])),
                    p50_ms=np.percentile(timing,50,axis=0).tolist(),p95_ms=np.percentile(timing,95,axis=0).tolist(),peak_mib=max(peaks),
                    simulated_coverage_boxes=false_boxes,equivalence=dict(cases=len(rows),detection_exact=sum(r['detections']==a['detections'] for r,a in zip(rows,reference['rows'])),
                        hu_logits_exact=sum(r['hu_logits']==a['hu_logits'] for r,a in zip(rows,reference['rows'])),hu_argmax_exact=sum(r['hu_prediction']==a['hu_prediction'] for r,a in zip(rows,reference['rows']))))
        results[name]=result;print(name,result['metrics']['coverage']['macro'],result['metrics']['coverage']['by_class']['1'],result['stress_coverage']['macro'],result['p50_ms'][1],result['equivalence'],flush=True)
        (args.output/'partial.json').write_text(json.dumps(results,indent=2));del model;gc.collect();torch.cuda.empty_cache()
    models={c['name']:make(c) for c in candidates};rng=np.random.default_rng(2051);latency={name:[] for name in names}
    for i,subject in enumerate(subjects):
        volume,affine=load_volume(args.source/subject/'ct.nii.gz');spacing=nib.affines.voxel_sizes(affine)
        for _ in range(2):
            for name in rng.permutation(names):
                torch.cuda.synchronize();start=perf_counter();models[name].predict(volume,spacing=spacing);torch.cuda.synchronize()
                if i:latency[name].append((perf_counter()-start)*1000)
        if (i+1)%20==0:print('interleaved',i+1,'/',len(subjects),flush=True)
    baseline=np.asarray(latency[names[0]])
    for name in names:results[name]['interleaved']=dict(p50_ms=float(np.median(latency[name])),p95_ms=float(np.percentile(latency[name],95)),paired_delta_ms=float(np.median(np.asarray(latency[name])-baseline)),samples=len(latency[name]))
    result=dict(subjects=len(subjects),torch=torch.__version__,gpu=torch.cuda.get_device_name(),results=results,
        paired_bootstrap={n:paired(standard_records[names[0]],v) for n,v in standard_records.items() if n!=names[0]},
        paired_stress={n:paired_stress(stress_records[names[0]],v) for n,v in stress_records.items() if n!=names[0]})
    (args.output/'results.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
