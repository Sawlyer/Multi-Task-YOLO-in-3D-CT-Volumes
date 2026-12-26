"""Record holdout identity and duplicate checks before coverage-v2 development."""
import argparse
import hashlib
import json
from pathlib import Path


PRIOR=('dense-cohort/manifest.json','pilot-cohort/manifest.json','hu-extra-holdout/manifest.json',
       'fast-filter-v1/joint-confirmation/manifest.json','joint-research/confirmation/manifest.json',
       'coverage-research/confirmation/manifest.json','coverage-v2/development/manifest.json')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('local',type=Path);p.add_argument('output',type=Path);args=p.parse_args()
    root=args.local/'coverage-v2';manifest=root/'confirmation/manifest.json';new=json.loads(manifest.read_text());checks={}
    for path in PRIOR:
        m=json.loads((args.local/path).read_text());checks[path]=dict(subject_overlap=len(set(new['subjects'])&set(m['subjects'])),
            nifti_sha256_overlap=len(set(new['pilot_ct_nifti_sha256'].values())&set(m['pilot_ct_nifti_sha256'].values())))
    if len(new['subjects'])!=100 or any(any(x.values()) for x in checks.values()) or new['partition_counts']['test']!=0:
        raise ValueError('Confirmation cohort does not satisfy protocol')
    report=dict(confirmation_subjects=100,manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),seed=2040,
                role='reserved holdout from published train population; staging train label not used for fitting',duplicate_checks=checks,
                official_test_excluded=True,audited_subjects_excluded=not bool(set(new['subjects'])&{'s0305','s1475','s1882'}))
    if not report['audited_subjects_excluded']:raise ValueError('Previously audited subjects in confirmation')
    with args.output.open('x') as out:json.dump(report,out,indent=2)


if __name__=='__main__':main()
