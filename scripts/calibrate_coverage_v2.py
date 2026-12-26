"""Grouped validation of conservative coverage corrections and model mixtures."""
import argparse
from itertools import product
import json
from pathlib import Path

import joblib
import numpy as np
import torch

from prjiav.coverage_v2_adjust import adjust_probabilities
from prjiav.coverage_v2_tree import tree_probabilities
from scripts.coverage_v2_cache import digest
from scripts.select_coverage_v2 import probabilities
from scripts.train_coverage_v2 import FEATURES,load_cache,coverage_metrics,rank


def score(pred,labels,groups,mask):
    return coverage_metrics(labels[mask],pred[mask],groups[mask])


def tuning_grid():
    for bw,edge,origin,pb,ob in product((0.,.25,.5),(0.,.35),(0.,.25,.5),(-.5,-.25,0.,.25),(-.25,0.,.25)):
        yield dict(base_weight=bw,edge_alpha=edge,origin_alpha=origin,partial_bias=pb,outside_bias=ob)


def calibrate(prob,base,evidence,origin,labels,groups,subjects):
    names=np.unique(subjects);rng=np.random.default_rng(2042);folds=np.array_split(rng.permutation(names),5)
    identity={key:0. for key in ('base_weight','edge_alpha','origin_alpha','partial_bias','outside_bias')}
    options=[]
    for settings in tuning_grid():
        pred=adjust_probabilities(prob,base,evidence,origin,**settings).argmax(-1)
        options.append((settings,pred))
    oof=np.empty_like(labels);decisions=[]
    def select(mask):
        return max(options,key=lambda pair:(rank(score(pair[1],labels,groups,mask)),-sum(abs(v) for v in pair[0].values())))
    for fold in folds:
        test=np.isin(subjects,fold);settings,pred=select(~test);oof[test]=pred[test];decisions.append(settings)
    settings,pred=select(np.ones(len(labels),bool))
    baseline=coverage_metrics(labels,prob.argmax(-1),groups)
    oof_result=coverage_metrics(labels,oof,groups)
    full=coverage_metrics(labels,pred,groups)
    accepted=rank(oof_result)>rank(baseline) and oof_result['standard']['macro']>=baseline['standard']['macro']
    if not accepted:settings=identity;full=baseline
    return dict(baseline=baseline,oof=oof_result,full=full,calibration=settings,accepted=accepted,folds=decisions)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('cache','initial','reweighted','tree','origin','output'):p.add_argument(key,type=Path)
    args=p.parse_args();torch.set_num_threads(2)
    data,groups,subjects=load_cache(args.cache/'tune',torch.device('cuda'))
    labels=data['cover'].cpu().numpy();base=data['base_logits'].float().softmax(-1).cpu().numpy()
    evidence=data['evidence'].float().cpu().numpy();origin=np.load(args.origin/'tune-probabilities.npy')
    arrays={k:data[k].cpu().numpy() for k in FEATURES};candidates=[];probs={}
    for directory in (args.initial,args.reweighted):
        report=json.loads((directory/'results.json').read_text())
        for arm in report['arms']:
            for suffix in ('','-standard'):
                name=arm+suffix;path=directory/f'{name}.pt';pval,arch,params=probabilities(path,data)
                measure=coverage_metrics(labels,pval.argmax(-1),groups)
                candidates.append(dict(name=name,kind='axial',heads=[str(path)],head_sha256=[digest(path)],weights=[1.],
                                       parameters=params,endpoints=arch['endpoints'],metrics=measure,rank=rank(measure)))
                probs[name]=pval
    tree_report=json.loads((args.tree/'results.json').read_text());tree_name=tree_report['selected'];tree_path=args.tree/f'{tree_name}.joblib'
    tree=joblib.load(tree_path);pval=tree_probabilities(tree,arrays);measure=coverage_metrics(labels,pval.argmax(-1),groups)
    candidates.append(dict(name='tree-'+tree_name,kind='tree',tree=str(tree_path),tree_sha256=digest(tree_path),parameters=0,nodes=tree_report['arms'][tree_name]['nodes'],
                           endpoints=True,metrics=measure,rank=rank(measure)));probs['tree-'+tree_name]=pval
    ranked=sorted((r for r in candidates if r['kind']=='axial'),key=lambda r:r['rank'],reverse=True)
    distinct=[]
    for r in ranked:
        if r['name'].removesuffix('-standard') not in [x['name'].removesuffix('-standard') for x in distinct]:distinct.append(r)
        if len(distinct)==4:break
    for subset in (distinct[:2],distinct[:3],distinct):
        name='ensemble'+str(len(subset));pval=np.mean([probs[x['name']] for x in subset],axis=0);measure=coverage_metrics(labels,pval.argmax(-1),groups)
        candidates.append(dict(name=name,kind='axial',heads=[p for r in subset for p in r['heads']],head_sha256=[p for r in subset for p in r['head_sha256']],
                               weights=[1/len(subset)]*len(subset),parameters=sum(r['parameters'] for r in subset),endpoints=any(r['endpoints'] for r in subset),metrics=measure,rank=rank(measure)))
        probs[name]=pval
    # Limit calibration to top single/ensemble, best stress tree, and lightest competitive head.
    shortlist=sorted(candidates,key=lambda r:r['rank'],reverse=True)[:6]
    for extra in (max(candidates,key=lambda r:r['metrics']['standard']['macro']),max(candidates,key=lambda r:r['metrics']['stress']['macro']),max((r for r in candidates if not r['endpoints']),key=lambda r:r['rank'])):
        if extra not in shortlist:shortlist.append(extra)
    calibrated=[]
    for candidate in shortlist:
        result=calibrate(probs[candidate['name']],base,evidence,origin,labels,groups,subjects)
        config=result['calibration']
        row={**candidate,'calibration':config,'calibration_evidence':result,'metrics':result['full'],'rank':rank(result['full'])}
        if config['origin_alpha']:
            path=args.origin/'origin.joblib';row.update(origin=str(path),origin_sha256=digest(path))
        calibrated.append(row)
        print(candidate['name'],'uncal',candidate['metrics']['standard']['macro'],'oof',result['oof']['standard']['macro'],'final',result['full']['standard']['macro'],result['full']['stress']['macro'],config,flush=True)
    best_standard=max(calibrated,key=lambda r:(r['metrics']['standard']['macro'],r['rank'],-r['parameters']))
    best_balanced=max(calibrated,key=lambda r:(r['rank'],-r['parameters']))
    lightest=max((r for r in calibrated if not r['endpoints']),key=lambda r:r['rank'])
    report=dict(candidates=candidates,calibrated=calibrated,selected={'best_standard':best_standard,'best_balanced':best_balanced,'no_endpoint':lightest},
                origin_sha256=digest(args.origin/'results.json'),cache_sha256=digest(args.cache/'metadata.json'))
    with args.output.open('x') as file:json.dump(report,file,indent=2)


if __name__=='__main__':main()
