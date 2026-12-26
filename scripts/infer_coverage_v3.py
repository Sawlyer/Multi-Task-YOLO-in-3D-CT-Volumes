"""Run a frozen coverage-v3 candidate on a NIfTI or classic DICOM CT."""
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from prjiav.annotations import physical_box
from prjiav.cohort import ORGANS
from prjiav.coverage_v3_runtime import CoverageV3Filter
from prjiav.hu_reference import CLASSES
from prjiav.infer import load_volume
from prjiav.research_policy import softmax
from scripts.coverage_v2_cache import digest


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('source', 'base', 'checkpoint', 'mask', 'teacher_protocol', 'protocol'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--candidate', default='best_standard95')
    parser.add_argument('--artifact-root', type=Path)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    for key in ('base', 'checkpoint', 'mask', 'teacher_protocol'):
        if digest(getattr(args, key)) != protocol[key + '_sha256']:
            parser.error(f'{key} checksum mismatch')
    candidate = next((dict(c) for c in protocol['candidates'] if c['name'] == args.candidate), None)
    if candidate is None:
        parser.error('Unknown frozen candidate')

    def relocate(path):
        path = Path(str(path).replace('\\', '/'))
        if args.artifact_root is None:
            return path
        parts = path.parts
        for root in ('coverage-v3', 'dense-tuned-2027'):
            if root in parts:
                relative = parts[parts.index(root) + 1:]
                return args.artifact_root.joinpath(*relative) if root == 'coverage-v3' else args.artifact_root.parent.joinpath(root, *relative)
        raise ValueError(f'Cannot relocate {path}')

    paths, hashes = candidate.get('heads', []), candidate.get('head_sha256', [])
    if len(paths) != len(hashes):
        parser.error('Head manifest length mismatch')
    candidate['heads'] = [str(relocate(path)) for path in paths]
    for path, sha in zip(candidate['heads'], hashes):
        if digest(path) != sha:
            parser.error('Head checksum mismatch')
    for key in ('tree', 'cube', 'dense'):
        if key in candidate:
            candidate[key] = str(relocate(candidate[key]))
            if digest(candidate[key]) != candidate[key + '_sha256']:
                parser.error(f'{key} checksum mismatch')
    if not torch.cuda.is_available():
        parser.error('CUDA required by validated runtime')
    torch.set_num_threads(2)
    model = CoverageV3Filter(args.base, args.checkpoint, args.mask, args.teacher_protocol, candidate)
    volume, affine = load_volume(args.source)
    row, boxes = model.predict(volume, spacing=nib.affines.voxel_sizes(affine))
    labels = ('covered_proxy', 'partially_cropped', 'cropped_outside')
    organs = {}
    for index, organ in enumerate(ORGANS):
        label = labels[row['coverage_prediction'][index]]
        box = boxes[index]
        bounds = np.asarray(box['box']).reshape(2, 3) * volume.shape if box else None
        physical = physical_box(bounds, affine) if bounds is not None else None
        organs[organ] = dict(box_ras_mm=physical, box_after_coverage_gate=None if label == labels[2] else physical,
                             coverage_proxy=label if box or label == labels[2] else 'indeterminate',
                             coverage_scores=dict(zip(labels, softmax(row['coverage_logits'][index]).tolist())),
                             score=box['score'] if box else None)
    print(json.dumps(dict(candidate=args.candidate, organs=organs,
                          quality_scores=dict(zip(CLASSES, softmax(row['hu_logits']).tolist()))), indent=2))


if __name__ == '__main__':
    main()
