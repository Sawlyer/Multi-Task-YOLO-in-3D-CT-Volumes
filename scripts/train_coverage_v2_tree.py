"""Fit histogram-boosting coverage classifiers on the same frozen development cache."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from prjiav.coverage_v2_tree import tabular_features,tree_probabilities
from scripts.coverage_v2_cache import digest
from scripts.train_coverage_v2 import FEATURES,coverage_metrics,rank


def load(root,projection):
    arrays=[];labels=[];groups=[];subjects=[]
    for path in sorted(root.glob('*.npz')):
        with np.load(path,allow_pickle=False) as data:
            if 'skipped' in data:continue
            features={k:data[k] for k in FEATURES}
            arrays.append(tabular_features(features,projection));labels.append(data['cover']);groups.append(data['group'])
            subjects.extend([path.stem]*len(data['cover']))
    return np.concatenate(arrays),np.concatenate(labels),np.concatenate(groups),subjects


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('cache',type=Path);p.add_argument('output',type=Path);args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    rng=np.random.default_rng(2039);projection=(rng.standard_normal((256,16))/np.sqrt(256)).astype(np.float32)
    with threadpool_limits(limits=4):
        x,y,_,train_subjects=load(args.cache/'train',projection)
        tx,ty,groups,tune_subjects=load(args.cache/'tune',projection)
        if set(train_subjects)&set(tune_subjects):raise ValueError('Training and tune overlap')
        known=y>=0;train=x[known];target=y[known]
        summary=dict(train_subjects=len(set(train_subjects)),tune_subjects=len(set(tune_subjects)),seed=2039,
                     sklearn=sklearn.__version__,features=x.shape[-1],cache_sha256=digest(args.cache/'metadata.json'),arms={})
        arms=[('compact',15,None,100),('balanced',15,'balanced',100),('deep',31,None,160),('deep_balanced',31,'balanced',160)]
        for name,leaves,balance,iterations in arms:
            start=perf_counter()
            model=HistGradientBoostingClassifier(max_iter=iterations,max_leaf_nodes=leaves,max_depth=6,learning_rate=.07,
                        l2_regularization=2.,min_samples_leaf=20,class_weight=balance,early_stopping=False,random_state=2039)
            model.fit(train,target)
            pred=model.predict_proba(tx.reshape(-1,tx.shape[-1])).reshape(len(tx),4,3)
            measure=coverage_metrics(ty,pred.argmax(-1),groups)
            path=args.output/f'{name}.joblib'
            joblib.dump(dict(model=model,projection=projection,sklearn=sklearn.__version__),path,compress=3)
            nodes=sum(len(tree.nodes) for stage in model._predictors for tree in stage)
            summary['arms'][name]=dict(metrics=measure,rank=rank(measure),nodes=nodes,bytes=path.stat().st_size,seconds=perf_counter()-start,sha256=digest(path))
            print(name,measure['standard']['macro'],measure['stress']['macro'],'nodes',nodes,flush=True)
            (args.output/'results.json').write_text(json.dumps(summary,indent=2))
        summary['selected']=max(summary['arms'],key=lambda name:summary['arms'][name]['rank'])
        (args.output/'results.json').write_text(json.dumps(summary,indent=2))


if __name__=='__main__':main()
