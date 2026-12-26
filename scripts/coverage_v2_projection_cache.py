"""Cache orthogonal context maps for precisely the existing development cases."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from prjiav.coverage_v2_projection import orthogonal_context
from scripts.coverage_v2_cache import digest,scenarios


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('source','prior_source','cache','output'):p.add_argument(key,type=Path)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    cv2.setNumThreads(1)
    metadata=json.loads((args.cache/'metadata.json').read_text())
    new=json.loads((args.source/'manifest.json').read_text())['subjects']
    report=dict(cache_sha256=digest(args.cache/'metadata.json'),size=64,groups={})
    for group in ('train','tune'):
        directory=args.output/group;directory.mkdir();start=perf_counter();count=0
        for i,subject in enumerate(metadata[group]):
            with np.load(args.cache/group/f'{subject}.npz',allow_pickle=False) as frozen:
                if 'skipped' in frozen:continue
                expected=frozen['cover'];expected_group=frozen['group']
            source=args.source if subject in new else args.prior_source
            maps=[];labels=[];groups=[]
            for case,volume,_,transform in scenarios(source,subject,group=='train'):
                if case['quality']!=0:continue
                maps.append(orthogonal_context(volume,transform));labels.append(case['cover']);groups.append(case['group'])
            if not np.array_equal(expected,np.asarray(labels)) or not np.array_equal(expected_group,np.asarray(groups)):
                raise ValueError(f'Projection cache misaligned: {subject}')
            np.save(directory/f'{subject}.npy',np.stack(maps),allow_pickle=False);count+=len(maps)
            if (i+1)%25==0:print(group,i+1,'/',len(metadata[group]),count,flush=True)
        report['groups'][group]=dict(cases=count,seconds=perf_counter()-start)
        (args.output/'metadata.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':main()
