"""Run a frozen research preset on a native NIfTI or classic DICOM series."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from prjiav.annotations import physical_box
from prjiav.cohort import ORGANS
from prjiav.hu_reference import CLASSES
from prjiav.infer import load_volume
from prjiav.research_policy import softmax
from scripts.research_confirmation import digest, predict
from scripts.research_speed import load_model


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('source', 'base', 'checkpoint', 'protocol'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--candidate', default='packed24')
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    candidate = next((c for c in protocol['candidates'] if c['name'] == args.candidate), None)
    if candidate is None:
        parser.error('Unknown frozen candidate')
    if digest(args.base) != protocol['base_sha256'] or digest(args.checkpoint) != candidate['sha256']:
        parser.error('Checkpoint digest mismatch')
    if not torch.cuda.is_available():
        parser.error('This research runtime requires CUDA')
    torch.set_num_threads(2)
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    model = load_model(args.base, state, candidate['engine'], torch.device('cuda'))
    volume, affine = load_volume(args.source)
    row, boxes, escalation = predict(model, state, candidate, volume)
    labels = ('covered_proxy', 'partially_cropped', 'cropped_outside')
    organs = {}
    for i, organ in enumerate(ORGANS):
        proposal = boxes[i]
        scores = softmax(row['coverage_logits'][i])
        category = labels[row['coverage_prediction'][i]]
        bounds = np.asarray(proposal['box']).reshape(2, 3) * volume.shape if proposal else None
        physical = physical_box(bounds, affine) if bounds is not None else None
        organs[organ] = dict(box_ras_mm=physical, box_after_coverage_gate=None if category == labels[2] else physical,
                             coverage_proxy=category if proposal or category == labels[2] else 'indeterminate',
                             coverage_scores=dict(zip(labels, scores.tolist())), score=proposal['score'] if proposal else None)
    print(json.dumps(dict(candidate=args.candidate, escalated=escalation, organs=organs,
                          quality_scores=dict(zip(CLASSES, softmax(row['hu_logits']).tolist()))), indent=2))


if __name__ == '__main__':
    main()
