"""Train a scan-context auxiliary classifier on development crops only."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score,balanced_accuracy_score
from threadpoolctl import threadpool_limits

from prjiav.coverage_v2_origin import origin_features
from scripts.coverage_v2_cache import digest
from scripts.train_coverage_v2 import FEATURES


def load(root,projection):
    x=[];y=[];groups=[]
    for path in sorted(root.glob('*.npz')):
        with np.load(path,allow_pickle=False) as data:
            if 'skipped' in data:continue
            x.append(origin_features({k:data[k] for k in FEATURES},projection));y.append(data['original']);groups.append(data['group'])
    return np.concatenate(x),np.concatenate(y),np.concatenate(groups)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('cache',type=Path);p.add_argument('output',type=Path);args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    rng=np.random.default_rng(2042);projection=(rng.standard_normal((256,16))/np.sqrt(256)).astype(np.float32)
    with threadpool_limits(limits=4):
        x,y,_=load(args.cache/'train',projection);tx,ty,groups=load(args.cache/'tune',projection)
        model=HistGradientBoostingClassifier(max_iter=130,max_leaf_nodes=15,max_depth=6,min_samples_leaf=15,learning_rate=.07,
                        l2_regularization=2.,class_weight='balanced',early_stopping=False,random_state=2042)
        model.fit(x,y.astype(int));prob=model.predict_proba(tx)[:,1]
        joblib.dump(dict(model=model,projection=projection,sklearn=sklearn.__version__),args.output/'origin.joblib',compress=3)
        np.save(args.output/'tune-probabilities.npy',prob)
        standard=groups=='standard'
        report=dict(seed=2042,train_cases=len(y),tune_cases=len(ty),train_original=int(y.sum()),auc=float(roc_auc_score(ty,prob)),
                    standard_auc=float(roc_auc_score(ty[standard],prob[standard])),balanced_accuracy=float(balanced_accuracy_score(ty,prob>=.5)),
                    nodes=sum(len(t.nodes) for stage in model._predictors for t in stage),sha256=digest(args.output/'origin.joblib'))
        (args.output/'results.json').write_text(json.dumps(report,indent=2));print(report,flush=True)


if __name__=='__main__':main()
