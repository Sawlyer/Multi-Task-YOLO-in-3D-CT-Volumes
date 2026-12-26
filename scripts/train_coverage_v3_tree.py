"""Compare compact histogram boosting with and without the previous teacher."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import sklearn
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from prjiav.coverage_v3_tree import segmentation_tabular
from scripts.coverage_v2_cache import digest
from scripts.reweight_coverage_v2 import sampling_weights
from scripts.train_coverage_v2 import coverage_metrics,rank
from scripts.train_coverage_v3 import load_cache,FEATURES


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('cache','neural','output'):p.add_argument(key,type=Path)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4);device=torch.device('cpu')
    train,_,subjects,_=load_cache(args.cache/'train',device);tune,groups,_,_=load_cache(args.cache/'tune',device)
    train_teacher=np.load(args.neural/'teacher-train.npy');tune_teacher=np.load(args.neural/'teacher-tune.npy')
    x0={k:train[k].numpy() for k in FEATURES};v0={k:tune[k].numpy() for k in FEATURES};y=train['cover'].numpy();target=tune['cover'].numpy();known=y>=0
    weights=sampling_weights(train,subjects,4.,2.).numpy();sample_weight=np.broadcast_to(weights[:,None],y.shape)[known]
    report=dict(sklearn=sklearn.__version__,cache_sha256=digest(args.cache/'metadata.json'),neural_sha256=digest(args.neural/'results.json'),seed=2047,arms={})
    with threadpool_limits(limits=6):
        for name,teacher,leaves in [('compact',False,15),('compact_deep',False,31),('teacher',True,15),('teacher_deep',True,31)]:
            started=perf_counter();x=segmentation_tabular(x0,train_teacher if teacher else None);v=segmentation_tabular(v0,tune_teacher if teacher else None)
            model=HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=leaves,max_depth=6,min_samples_leaf=20,l2_regularization=3.,learning_rate=.07,early_stopping=False,random_state=2047)
            model.fit(x[known],y[known],sample_weight=sample_weight)
            probability=model.predict_proba(v.reshape(-1,v.shape[-1])).reshape(len(v),4,3);metric=coverage_metrics(target,probability.argmax(-1),groups)
            path=args.output/f'{name}.joblib';joblib.dump(dict(model=model,teacher=teacher,endpoints=True,sklearn=sklearn.__version__),path,compress=3)
            nodes=sum(len(t.nodes) for stage in model._predictors for t in stage)
            report['arms'][name]=dict(metrics=metric,rank=rank(metric),nodes=nodes,bytes=path.stat().st_size,seconds=perf_counter()-started,sha256=digest(path))
            print(name,metric['standard']['macro'],metric['stress']['macro'],nodes,flush=True)
            (args.output/'results.json').write_text(json.dumps(report,indent=2))
    report['selected']=max(report['arms'],key=lambda name:report['arms'][name]['rank']);(args.output/'results.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':main()
