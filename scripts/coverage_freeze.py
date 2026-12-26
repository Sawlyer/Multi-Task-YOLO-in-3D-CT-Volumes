"""Freeze coverage-only finalists from development evidence before confirmation."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from prjiav.coverage_geometry import predict_proba
from prjiav.coverage_runtime import verify_head_only, CONFIG
from prjiav.research_policy import proposals, softmax
from prjiav.train import f1
from scripts.coverage_confirmation import digest


def load_rows(path):
    with gzip.open(path,'rt',encoding='utf-8') as file:
        return [json.loads(row) for row in file]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('root','base','checkpoint','output'):
        p.add_argument(key,type=Path)
    args=p.parse_args()
    root=args.root
    head=json.loads((root/'head-train/results.json').read_text())
    geometry=json.loads((root/'geometry/results.json').read_text())
    calibration=json.loads((root/'calibration-expanded/results.json').read_text())
    precision=json.loads((root/'precision/results.json').read_text())
    selected=head['selected'];best_geo=geometry['selection']['best']
    head_path=root/'head-train'/f'{selected}.pt'
    reference=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    changed=torch.load(head_path,map_location='cpu',weights_only=True)
    verify_head_only(reference,changed)
    source=load_rows(root/'head-cache/tune.jsonl.gz')
    corrected=load_rows(root/'head-train'/f'{selected}-tune.jsonl.gz')
    keys=('subject','original','quality','cover','boxes')
    if [[r[k] for k in keys] for r in source]!=[[r[k] for k in keys] for r in corrected]:
        raise ValueError('Head predictions and tuning cache not aligned')
    if len({r['subject'] for r in source})!=25:
        raise ValueError('Expected development subjects only')
    head_p=np.asarray([softmax(r['coverage_logits']) for r in corrected])
    clean=np.asarray([r['quality']==0 for r in source])
    target=np.asarray([r['cover'] for r in source])[clean].ravel()
    boxes=[proposals(r,CONFIG) for r in source]
    mixture=[]
    for label in ('geometry_linear',best_geo):
        path=root/'geometry'/f'{label}.json'
        bundle=json.loads(path.read_text())
        geo_p=np.asarray([predict_proba(r,bundle,b) for r,b in zip(source,boxes)])
        for weight in (.25,.5,.75):
            pred=(weight*head_p+(1-weight)*geo_p).argmax(-1)
            result=f1(target,pred[clean].ravel(),range(3))
            mixture.append(dict(geometry=label,head_weight=weight,metrics=result,parameters=bundle['parameters']))
    best_mix=max(mixture,key=lambda r:(r['metrics']['macro'],-r['parameters'],r['head_weight']))
    def geometry_candidate(name):
        path=root/'geometry'/f'{name}.json'
        return dict(name=name,kind='geometry',geometry=str(path),geometry_sha256=digest(path))
    candidates=[dict(name='reference40',kind='reference'),
                dict(name='distill40',kind='head',head=str(head_path),head_sha256=digest(head_path)),
                geometry_candidate('geometry_linear'),geometry_candidate(best_geo)]
    blend=geometry_candidate(best_mix['geometry'])
    candidates.append({**blend,'name':'blend40','kind':'blend','head':str(head_path),'head_sha256':digest(head_path),
                       'head_weight':best_mix['head_weight']})
    if precision['admissible']:
        candidates.append({**candidates[1],'name':'distill40_fused','engine':'fused_fast'})
    summary=dict(subjects=60,manifest_sha256=digest(root/'confirmation/manifest.json'),base_sha256=digest(args.base),
                 checkpoint_sha256=digest(args.checkpoint),head_results_sha256=digest(root/'head-train/results.json'),
                 geometry_results_sha256=digest(root/'geometry/results.json'),calibration_results_sha256=digest(root/'calibration-expanded/results.json'),
                 precision_results_sha256=digest(root/'precision/results.json'),config=CONFIG,mixture_tune=mixture,
                 selected_mixture=best_mix,candidates=candidates,scenario_seed=2032,bootstrap_seed=2034,stress_bootstrap_seed=2037,
                 standard='Original, 2 axial truncations, four simulated HU corruptions; same as previous campaign',
                 stress='First/last 15% and first 60% removed, separately scored; no tuning on these outcomes',
                 rule='Report every frozen finalist, no threshold/weight changes on the new 60 subjects. Calibration alone rejected due to grouped cross-validation. Fused arm included only if fixed noninferiority tuning margins and lower peak VRAM pass.')
    with args.output.open('x',encoding='utf-8') as file:
        json.dump(summary,file,indent=2)
    print('Blend',best_mix,'Candidates',[c['name'] for c in candidates],flush=True)


if __name__=='__main__':
    main()
