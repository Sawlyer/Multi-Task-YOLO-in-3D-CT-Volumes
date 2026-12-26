"""Freeze train/tune/confirmation roles for coverage-v3 before any search."""
import argparse
import json
from pathlib import Path

from scripts.coverage_v2_cache import digest


PRIOR=('dense-cohort/manifest.json','pilot-cohort/manifest.json','hu-extra-holdout/manifest.json',
       'fast-filter-v1/joint-confirmation/manifest.json','joint-research/confirmation/manifest.json',
       'coverage-research/confirmation/manifest.json','coverage-v2/development/manifest.json','coverage-v2/confirmation/manifest.json')
NEW=('coverage-v3/confirmation/manifest.json','coverage-v3/tune/manifest.json','coverage-v3/train-extra/manifest.json')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('local',type=Path);p.add_argument('output',type=Path);args=p.parse_args()
    root=args.local
    manifests={name:json.loads((root/name).read_text()) for name in (*PRIOR,*NEW)}
    checks={}
    for i,name in enumerate(NEW):
        current=manifests[name];matches={}
        for previous in (*PRIOR,*NEW[:i]):
            previous_manifest=manifests[previous]
            matches[previous]=dict(subjects=len(set(current['subjects'])&set(previous_manifest['subjects'])),
                                  nifti_sha256=len(set(current['pilot_ct_nifti_sha256'].values())&set(previous_manifest['pilot_ct_nifti_sha256'].values())))
        if any(any(value.values()) for value in matches.values()) or current['partition_counts']['test']!=0:
            raise ValueError(f'Exclusion failure for {name}')
        if len(set(current['pilot_ct_nifti_sha256'].values()))!=len(current['subjects']):raise ValueError('Internal duplicate')
        if set(current['subjects'])&{'s0305','s1475','s1882'}:raise ValueError('Previously audited subjects')
        checks[name]=matches
    old=json.loads((root/'coverage-v2/cache/metadata.json').read_text());dense=manifests[PRIOR[0]]['subjects'];dev=manifests[PRIOR[6]]['subjects']
    train=[]
    for subject in old['train']+old['tune']:
        source='dense-cohort' if subject in dense else 'coverage-v2/development'
        if subject not in (dense if source=='dense-cohort' else dev):raise ValueError('Missing prior subject')
        train.append(dict(subject=subject,source=source))
    train.extend(dict(subject=s,source='coverage-v3/train-extra') for s in manifests[NEW[2]]['subjects'])
    tune=[dict(subject=s,source='coverage-v3/tune') for s in manifests[NEW[1]]['subjects']]
    confirmation=list(manifests[NEW[0]]['subjects'])
    groups=[{x['subject'] for x in train},{x['subject'] for x in tune},set(confirmation)]
    if len(groups[0])!=len(train) or any(groups[i]&groups[j] for i in range(3) for j in range(i)):raise ValueError('Partition overlap')
    if len(tune)!=75 or len(confirmation)!=100:raise ValueError('Unexpected holdout size')
    report=dict(train=train,tune=tune,confirmation=confirmation,duplicate_checks=checks,manifest_sha256={k:digest(root/k) for k in (*PRIOR,*NEW)},
                roles='New manifests drawn from official train population; actual roles are train/tune/confirmation here. Previous 75 development tuning subjects now train. Previous 30/40/60/100 confirmation cohorts excluded.')
    with args.output.open('x') as out:json.dump(report,out,indent=2)
    print(len(train),len(tune),len(confirmation))


if __name__=='__main__':main()
