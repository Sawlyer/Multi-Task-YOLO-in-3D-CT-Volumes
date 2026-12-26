"""Freeze shortlisted coverage-v3 candidates and all confirmation endpoints."""
import argparse
import json
from pathlib import Path

import torch

from scripts.coverage_v2_cache import digest


def same(a,b):
    keys=('kind','heads','weights','cube','tree','teacher_mix','origin_only','adjustment','dense','cascade','engine')
    return all(a.get(k)==b.get(k) for k in keys)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('root','base','checkpoint','mask','teacher_protocol','selection','output'):p.add_argument(key,type=Path)
    args=p.parse_args();root=args.root;partition=json.loads((root/'partitions.json').read_text())
    manifest=root/'confirmation/manifest.json'
    if digest(manifest)!=partition['manifest_sha256']['coverage-v3/confirmation/manifest.json']:raise ValueError('Reserved confirmation changed')
    selection=json.loads(args.selection.read_text());selected=selection['selected'];candidates=[dict(name='reference_projection90',kind='reference')]
    options=[('best_standard95',selected['best_standard']),('best_partial95',selected['best_partial']),('balanced',selected['balanced']),
             ('compact',selected['compact']),('raw_compact',selected['raw_compact'])]
    cubes=[r for r in selection['calibrated'] if r['kind']=='cube']
    if cubes:options.append(('cube_context',max(cubes,key=lambda r:r['rank'])))
    for name,row in options:
        candidate={**row,'development_name':row['name'],'name':name}
        if not any(same(candidate,old) for old in candidates):candidates.append(candidate)
    candidates.append({**candidates[1],'name':'best_standard95_fused','engine':'fused_fast'})
    for c in candidates:
        if len(c.get('heads',[]))!=len(c.get('head_sha256',[])):raise ValueError('Head manifest malformed')
        for path,sha in zip(c.get('heads',[]),c.get('head_sha256',[])):
            if digest(path)!=sha:raise ValueError('Head digest mismatch')
            state=torch.load(path,map_location='cpu',weights_only=True)
            if state['checkpoint_sha256']!=digest(args.checkpoint) or state['mask_sha256']!=digest(args.mask) or state['teacher_protocol_sha256']!=digest(args.teacher_protocol):raise ValueError('Head provenance mismatch')
        for key in ('tree','cube','dense'):
            if key in c and digest(c[key])!=c[key+'_sha256']:raise ValueError('Artifact checksum mismatch')
        if 'cube' in c:
            state=torch.load(c['cube'],map_location='cpu',weights_only=True)
            if state['checkpoint_sha256']!=digest(args.checkpoint) or state['teacher_protocol_sha256']!=digest(args.teacher_protocol):raise ValueError('Cube provenance mismatch')
    protocol=dict(subjects=100,manifest_sha256=digest(manifest),partitions_sha256=digest(root/'partitions.json'),base_sha256=digest(args.base),
                  checkpoint_sha256=digest(args.checkpoint),mask_sha256=digest(args.mask),teacher_protocol_sha256=digest(args.teacher_protocol),selection_sha256=digest(args.selection),
                  target_macro=.95,target_partial=.95,candidates=candidates,primary='All nonempty source masks, original + two standard axial crops; macro F1 and F1 partial',
                  secondary='Three additional crops, source axial-interior and source-contact subgroups, retained fraction severity, selective confidence/coverage tradeoff.',
                  selective_thresholds=[.6,.7,.8,.9],partial_fraction_bins=[0.,.25,.75,.95,1.],no_adjustment_after_confirmation=True)
    with args.output.open('x') as file:json.dump(protocol,file,indent=2)
    print([(c['name'],c.get('metrics',{}).get('standard',{}).get('macro')) for c in candidates],flush=True)


if __name__=='__main__':main()
