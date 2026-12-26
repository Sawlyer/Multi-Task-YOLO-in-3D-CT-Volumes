"""Freeze a fair quality/latency shortlist before opening the reserved CTs."""
import argparse
import json
from pathlib import Path

import torch

from scripts.coverage_v2_cache import digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('root','base','checkpoint','output'):p.add_argument(key,type=Path)
    args=p.parse_args();root=args.root
    reservation=json.loads((root/'reservation.json').read_text())
    if digest(root/'confirmation/manifest.json')!=reservation['manifest_sha256']:
        raise ValueError('Reserved cohort changed')
    if any(any(check.values()) for check in reservation['duplicate_checks'].values()):
        raise ValueError('Reserved cohort duplicates')
    calibration=json.loads((root/'calibrated.json').read_text());projection=json.loads((root/'projection-selection.json').read_text())
    raw=calibration['candidates'];selected=calibration['selected']
    def raw_candidate(name):
        return next(r for r in raw if r['name']==name)
    candidates=[dict(name='reference40_distill',kind='reference'),
                {**raw_candidate('weighted_no_edge'),'name':'axial40_light'},
                {**raw_candidate('weighted_ce'),'name':'axial42_raw'},
                {**selected['best_standard'],'name':'axial42_calibrated'},
                {**selected['best_balanced'],'name':'axial42_balanced'},
                {**projection['selected'],'name':'projection_global'}]
    # FP16 fusion was validated in the previous campaign; measure numerical differences here too.
    candidates.append({**candidates[3],'name':'axial42_calibrated_fused','engine':'fused_fast'})
    for c in candidates:
        for path,sha in zip(c.get('heads',[]),c.get('head_sha256',[])):
            if digest(path)!=sha:raise ValueError('Head mismatch')
            state=torch.load(path,map_location='cpu',weights_only=True)
            if state['checkpoint_sha256']!=digest(args.checkpoint):raise ValueError('Head trained on different YOLO weights')
        if 'projection' in c:
            if digest(c['projection'])!=c['projection_sha256']:raise ValueError('Projection mismatch')
            state=torch.load(c['projection'],map_location='cpu',weights_only=True)
            if state['parent_sha256']!=c['head_sha256'][0]:raise ValueError('Projection parent mismatch')
        if 'origin' in c and digest(c['origin'])!=c['origin_sha256']:raise ValueError('Origin mismatch')
    protocol=dict(subjects=100,manifest_sha256=reservation['manifest_sha256'],reservation_sha256=digest(root/'reservation.json'),
                  base_sha256=digest(args.base),checkpoint_sha256=digest(args.checkpoint),calibration_sha256=digest(root/'calibrated.json'),
                  projection_selection_sha256=digest(root/'projection-selection.json'),candidates=candidates,target_f1=.90,
                  selection='Best standard, balanced, uncalibrated axial controls, best orthogonal context and fused efficiency arm; all fixed on 75 development CTs',
                  primary='Macro coverage F1 on original plus two standard simulated crops, all source masks nonempty',
                  secondary='Three additional axial cuts; source-interior subgroup with no source mask occupancy on either native axial face (reported separately, not selection target)',
                  no_adjustment_after_confirmation=True)
    with args.output.open('x') as file:json.dump(protocol,file,indent=2)
    print([(c['name'],c.get('metrics',{}).get('standard',{}).get('macro')) for c in candidates],flush=True)


if __name__=='__main__':main()
