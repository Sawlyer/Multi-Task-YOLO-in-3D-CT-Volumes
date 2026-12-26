"""Development-only selection and grouped calibration of segmentation-aware coverage."""
import argparse
from itertools import product
import json
from pathlib import Path

import joblib
import numpy as np
import torch

from prjiav.coverage_v3_adjust import adjust_segment
from prjiav.coverage_v3_model import load_head,output_probability
from prjiav.coverage_v3_cube import CubeCoverage
from prjiav.coverage_v3_dense import cascade_probability,dense_probability
from prjiav.coverage_v3_teacher import CoverageTeacher
from prjiav.coverage_v3_tree import tree_probabilities
from scripts.coverage_v2_cache import digest
from scripts.train_coverage_v2 import coverage_metrics
from scripts.train_coverage_v3 import FEATURES,load_cache
from scripts.train_coverage_v3_cube import load_cubes


def rank(metrics):
    return .6*metrics['standard']['macro']+.2*metrics['standard']['by_class']['1']+.2*metrics['stress']['macro']


def rules():
    presets=[{}, {'edge_down':.35},{'edge_down':.65},{'edge_up':.15},{'edge_up':.3},
             {'outside_down':.3},{'outside_down':.6},{'outside_up':.25},{'origin_alpha':.25},
             {'edge_down':.35,'edge_up':.15},{'edge_down':.35,'outside_down':.3},
             {'edge_down':.35,'outside_up':.25},{'edge_down':.35,'origin_alpha':.25},
             {'edge_up':.15,'origin_alpha':.25},{'outside_down':.3,'outside_up':.25},
             {'edge_down':.35,'edge_up':.15,'outside_down':.3,'origin_alpha':.25},
             {'edge_down':.65,'outside_down':.3,'origin_alpha':.25}]
    for preset,(partial,outside) in product(presets,product((-.25,0.,.25),(-.2,0.,.2))):
        yield {**preset,'partial_bias':partial,'outside_bias':outside}


def calibrate(prob,segment,evidence,origin,labels,groups,subjects,segment_allowed=True):
    rng=np.random.default_rng(2048);folds=np.array_split(rng.permutation(np.unique(subjects)),5)
    options=[(setting,adjust_segment(prob,segment,evidence,origin,setting).argmax(-1)) for setting in rules() if segment_allowed or not any(setting.get(k,0) for k in ('edge_down','edge_up','outside_down','outside_up'))]
    def evaluate(pred,mask):return coverage_metrics(labels[mask],pred[mask],groups[mask])
    def select(mask):return max(options,key=lambda pair:(rank(evaluate(pair[1],mask)),-sum(abs(v) for v in pair[0].values())))
    oof=np.empty_like(labels);decisions=[]
    for fold in folds:
        test=np.isin(subjects,fold);setting,pred=select(~test);oof[test]=pred[test];decisions.append(setting)
    baseline=coverage_metrics(labels,prob.argmax(-1),groups);oof_result=coverage_metrics(labels,oof,groups)
    setting,pred=select(np.ones(len(labels),bool));full=coverage_metrics(labels,pred,groups)
    accepted=rank(oof_result)>rank(baseline) and oof_result['standard']['macro']>=baseline['standard']['macro'] and oof_result['standard']['by_class']['1']>=baseline['standard']['by_class']['1']
    if not accepted:setting={};full=baseline
    return dict(baseline=baseline,oof=oof_result,full=full,adjustment=setting,accepted=accepted,folds=decisions)


@torch.inference_mode()
def neural_probabilities(path,data,teacher,device):
    state=torch.load(path,map_location='cpu',weights_only=True);model=load_head(state,device)
    probs=[];origins=[]
    for ids in torch.arange(len(data['cover']),device=device).split(128):
        with torch.autocast(device.type,enabled=device.type=='cuda'):
            out=model({k:data[k][ids] for k in FEATURES},teacher[ids])
        probs.append(output_probability(out,state['fraction_weight'],state.get('side_weight',0.)).cpu().numpy());origins.append(out['origin'].float().sigmoid().cpu().numpy())
    return np.concatenate(probs),np.concatenate(origins),state['architecture'],sum(p.numel() for p in model.parameters())


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('cache','neural','tree','teacher_protocol','output'):p.add_argument(key,type=Path)
    p.add_argument('--device',choices=('cuda','cpu'),default='cuda');p.add_argument('--side',type=Path);p.add_argument('--refined',type=Path);p.add_argument('--dense-probe',type=Path);p.add_argument('--dense-checkpoint',type=Path);p.add_argument('--cube-cache',type=Path);p.add_argument('--cube-train',type=Path);args=p.parse_args();torch.set_num_threads(4);device=torch.device(args.device)
    data,groups,subjects,_=load_cache(args.cache/'tune',device);labels=data['cover'].cpu().numpy();segment=data['segment'].float().cpu().numpy();evidence=data['evidence'].float().cpu().numpy()
    teacher_model=CoverageTeacher(args.teacher_protocol,device).eval();teacher=[];teacher_origin=[]
    for ids in torch.arange(len(labels),device=device).split(128):
        logits=teacher_model({k:data[k][ids] for k in FEATURES},data['projection'][ids]);teacher.append(logits);teacher_origin.append(teacher_model.last_origin.copy())
    teacher=torch.cat(teacher);prior=teacher.float().softmax(-1).cpu().numpy();prior_origin=np.concatenate(teacher_origin);del teacher_model
    candidates=[];cache={}
    def add(name,kind,prob,origin,**extra):
        metrics=coverage_metrics(labels,prob.argmax(-1),groups);candidate=dict(name=name,kind=kind,metrics=metrics,rank=rank(metrics),**extra)
        candidates.append(candidate);cache[name]=(prob,origin);return candidate
    add('teacher_gate','teacher_gate',prior,prior_origin,parameters=0,endpoints=True,needs_teacher=True)
    for directory in (args.neural,args.side,args.refined):
        if directory is None:continue
        neural=json.loads((directory/'results.json').read_text())
        for arm in neural['arms']:
            for suffix in ('','-standard'):
                path=directory/f'{arm+suffix}.pt';prob,origin,arch,params=neural_probabilities(path,data,teacher,device)
                add(arm+suffix,'neural',prob,origin,heads=[str(path)],head_sha256=[digest(path)],weights=[1.],parameters=params,endpoints=arch['endpoints'],needs_teacher=arch['teacher_base'])
    tree_results=json.loads((args.tree/'results.json').read_text());arrays={k:data[k].cpu().numpy() for k in FEATURES}
    for name in tree_results['arms']:
        path=args.tree/f'{name}.joblib';bundle=joblib.load(path);prob=tree_probabilities(bundle,arrays,teacher.cpu().numpy())
        add('tree-'+name,'tree',prob,prior_origin if bundle['teacher'] else np.zeros(len(labels)),tree=str(path),tree_sha256=digest(path),parameters=0,nodes=tree_results['arms'][name]['nodes'],endpoints=bundle['endpoints'],needs_teacher=bundle['teacher'])
    if args.cube_cache and args.cube_train:
        cubes,_=load_cubes(args.cube_cache,args.cache,'tune');cube_report=json.loads((args.cube_train/'results.json').read_text())
        for arm in cube_report['arms']:
            for suffix in ('','-standard'):
                name=arm+suffix;path=args.cube_train/f'{name}.pt';state=torch.load(path,map_location='cpu',weights_only=True);model=CubeCoverage(**state['architecture']).to(device).eval();model.load_state_dict(state['model'])
                baseline=teacher if model.teacher_base else data['base_logits'];outputs=[];origins=[]
                for ids in torch.arange(len(labels)).split(24):
                    idx=ids.to(device)
                    with torch.autocast(device.type,enabled=device.type=='cuda'):
                        out=model(cubes[ids].to(device),data['head'][idx],data['physical'][idx],baseline[idx])
                    outputs.append(output_probability(out,state['fraction_weight'],state['side_weight']).cpu().numpy());origins.append(out['origin'].float().sigmoid().cpu().numpy())
                cube_origin=np.concatenate(origins)
                add(name,'cube',np.concatenate(outputs),cube_origin,cube=str(path),cube_sha256=digest(path),parameters=sum(p.numel() for p in model.parameters()),endpoints=model.teacher_base,needs_teacher=model.teacher_base)
                if model.teacher_base:
                    add(name+'-origin','cube',prior,cube_origin,cube=str(path),cube_sha256=digest(path),parameters=sum(p.numel() for p in model.parameters()),endpoints=True,needs_teacher=True,origin_only=True)
    ranked=sorted([r for r in candidates if r['kind']=='neural'],key=lambda r:r['rank'],reverse=True);distinct=[]
    for r in ranked:
        if r['name'].removesuffix('-standard') not in [x['name'].removesuffix('-standard') for x in distinct]:distinct.append(r)
        if len(distinct)==3:break
    for subset in (distinct[:2],distinct):
        prob=np.mean([cache[r['name']][0] for r in subset],axis=0);origin=np.mean([cache[r['name']][1] for r in subset],axis=0)
        add('ensemble'+str(len(subset)),'neural',prob,origin,heads=[p for r in subset for p in r['heads']],head_sha256=[p for r in subset for p in r['head_sha256']],
            weights=[1/len(subset)]*len(subset),parameters=sum(r['parameters'] for r in subset),endpoints=any(r['endpoints'] for r in subset),needs_teacher=any(r['needs_teacher'] for r in subset))
    compact=max((r for r in candidates if r['kind']=='neural' and not r['needs_teacher']),key=lambda r:r['rank'])
    for weight in (.25,.5):
        prob=(1-weight)*cache[compact['name']][0]+weight*prior
        add('student-teacher-'+str(weight),'neural',prob,cache[compact['name']][1],heads=compact['heads'],head_sha256=compact['head_sha256'],weights=compact['weights'],
            parameters=compact['parameters'],endpoints=True,needs_teacher=True,teacher_mix=weight)
    shortlist=sorted(candidates,key=lambda r:r['rank'],reverse=True)[:8]
    cube_candidates=[r for r in candidates if r['kind']=='cube']
    for extra in ([max(cube_candidates,key=lambda r:r['rank'])] if cube_candidates else [])+[candidates[0],compact,max(candidates,key=lambda r:r['metrics']['standard']['macro']),max(candidates,key=lambda r:r['metrics']['standard']['by_class']['1']),
                  max((r for r in candidates if not r['endpoints']),key=lambda r:r['rank']),max((r for r in candidates if r['kind']=='tree'),key=lambda r:r['rank'])]:
        if extra not in shortlist:shortlist.append(extra)
    corrected=[]
    for candidate in shortlist:
        prob,origin=cache[candidate['name']]
        # If a compact candidate has no exact endpoints, its unadjusted prediction
        # is still cheap; an accepted face rule requests the exact endpoint pass.
        result=calibrate(prob,segment,evidence,origin,labels,groups,subjects,segment_allowed=candidate['kind']!='cube')
        corrected.append({**candidate,'metrics':result['full'],'rank':rank(result['full']),'adjustment':result['adjustment'],'calibration_evidence':result})
        print(candidate['name'],'raw',candidate['metrics']['standard']['macro'],'oof',result['oof']['standard']['macro'],'final',result['full']['standard']['macro'],'partial',result['full']['standard']['by_class']['1'],flush=True)
    dense_results=[]
    if args.dense_probe and args.dense_checkpoint:
        evidence3d=np.load(args.dense_probe/'evidence.npy');cases=json.loads((args.dense_probe/'cases.json').read_text())
        if len(cases)!=len(labels) or not np.array_equal(np.asarray([c['cover'] for c in cases]),labels) or not np.array_equal(np.asarray([c['group'] for c in cases]),groups):raise ValueError('Dense probe alignment mismatch')
        standalone=[]
        for confidence,margin in product((.6,.7,.8,.9),(0.,.015,.03,.05)):
            m=coverage_metrics(labels,dense_probability(evidence3d,confidence,margin).argmax(-1),groups)
            standalone.append(dict(confidence=confidence,margin=margin,metrics=m,rank=rank(m)))
        print('dense standalone',max(standalone,key=lambda r:r['rank']),flush=True)
        base_candidates=sorted(corrected,key=lambda r:r['rank'],reverse=True)[:3]
        if not any(r['name']=='teacher_gate' for r in base_candidates):base_candidates.append(next(r for r in corrected if r['name']=='teacher_gate'))
        for candidate in base_candidates:
            p0,org=cache[candidate['name']];primary=adjust_segment(p0,segment,evidence,org,candidate['adjustment'])
            options=[]
            for conf,margin,weight,uncertain,partial in product((.65,.75,.85),(.01,.025,.04),(.25,.5,.75),(.7,.85,1.),(False,True)):
                setting=dict(confidence=conf,margin=margin,weight=weight,uncertain=uncertain,partial=partial)
                prob,escalate=cascade_probability(primary,evidence3d,**setting);options.append((setting,prob.argmax(-1),escalate))
            rng=np.random.default_rng(2049);folds=np.array_split(rng.permutation(np.unique(subjects)),5);oof=np.empty_like(labels);used=np.zeros(len(labels),bool)
            def choose(mask):return max(options,key=lambda pair:(rank(coverage_metrics(labels[mask],pair[1][mask],groups[mask]))-.015*pair[2][mask].mean()))
            for fold in folds:
                test=np.isin(subjects,fold);setting,pr,es=choose(~test);oof[test]=pr[test];used[test]=es[test]
            setting,pr,es=choose(np.ones(len(labels),bool));metric=coverage_metrics(labels,pr,groups);oof_metric=coverage_metrics(labels,oof,groups)
            base_metric=coverage_metrics(labels,primary.argmax(-1),groups)
            accepted=rank(oof_metric)>rank(base_metric) and oof_metric['standard']['macro']>=base_metric['standard']['macro']
            r={**candidate,'name':'dense-'+candidate['name'],'dense':str(args.dense_checkpoint),'dense_sha256':digest(args.dense_checkpoint),'cascade':setting,
                'metrics':metric,'rank':rank(metric),'dense_oof':oof_metric,'dense_base':base_metric,'escalation_rate':float(es.mean()),'oof_escalation_rate':float(used.mean()),'accepted':accepted}
            dense_results.append(r);print(r['name'],metric['standard']['macro'],metric['standard']['by_class']['1'],oof_metric['standard']['macro'],r['escalation_rate'],accepted,flush=True)
        corrected.extend([r for r in dense_results if r['accepted']])
    selected=dict(best_standard=max(corrected,key=lambda r:(r['metrics']['standard']['macro'],r['rank'])),
                  best_partial=max(corrected,key=lambda r:(r['metrics']['standard']['by_class']['1'],r['rank'])),
                  balanced=max(corrected,key=lambda r:r['rank']),compact=max((r for r in corrected if not r['needs_teacher']),key=lambda r:r['rank']),
                  raw_compact=compact,reference=corrected[next(i for i,r in enumerate(corrected) if r['name']=='teacher_gate')])
    result=dict(baseline=coverage_metrics(labels,prior.argmax(-1),groups),candidates=candidates,calibrated=corrected,dense_results=dense_results,selected=selected,
                cache_sha256=digest(args.cache/'metadata.json'),neural_sha256=digest(args.neural/'results.json'),tree_sha256=digest(args.tree/'results.json'))
    with args.output.open('x') as file:json.dump(result,file,indent=2)
    for key,row in selected.items():print(key,row['name'],row['metrics']['standard']['macro'],row['metrics']['standard']['by_class']['1'],row['metrics']['stress']['macro'],flush=True)


if __name__=='__main__':main()
