"""Coverage-only experiments with unchanged localization and HU paths."""
import copy
import json
from pathlib import Path

import numpy as np
import torch

from prjiav.research_policy import proposals, softmax
from scripts.research_speed import fast_hu_features, fast_sampled_input, load_model, packed_decode, tensor_inputs


CONFIG = dict(size=320, count=40, threshold=.1, gap=0, mode='baseline')


def verify_head_only(reference, changed):
    if reference.get('variant') != changed.get('variant') or reference['model'].keys() != changed['model'].keys():
        raise ValueError('Checkpoint architecture changed')
    if reference['config'] != changed['config']:
        raise ValueError('Checkpoint configuration changed')
    for key, tensor in reference['model'].items():
        if not key.startswith('auxiliary.coverage.') and not torch.equal(tensor, changed['model'][key]):
            raise ValueError(f'Non-coverage weights changed: {key}')
    for key in ('hu_mean', 'hu_scale'):
        if not torch.equal(reference[key], changed[key]):
            raise ValueError(f'HU preprocessing changed: {key}')


class CoverageFilter:
    """Apply one frozen coverage candidate to the same packed YOLO40 detector."""
    def __init__(self, base, checkpoint, candidate, device='cuda'):
        self.device = torch.device(device)
        self.state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        self.candidate = candidate
        self.kind = candidate['kind']
        if self.kind not in ('reference', 'head', 'geometry', 'blend', 'calibration'):
            raise ValueError(f'Unsupported coverage candidate: {self.kind}')
        self.config = {**self.state['config'], **CONFIG}
        self.extra_head = None
        self.geometry = None
        self.features = None
        model_state = self.state
        if self.kind in ('head', 'blend'):
            changed = torch.load(candidate['head'], map_location='cpu', weights_only=True)
            verify_head_only(self.state, changed)
            if self.kind == 'head':
                model_state = changed
        self.engine = candidate.get('engine', 'packed')
        if self.engine not in ('packed', 'fused_fast'):
            raise ValueError(f'Unsupported coverage engine: {self.engine}')
        self.model = load_model(base, model_state, self.engine, self.device)
        if self.kind == 'blend':
            self.extra_head = copy.deepcopy(self.model.auxiliary.coverage).eval()
            self.extra_head.load_state_dict({k.removeprefix('auxiliary.coverage.'): v for k,v in changed['model'].items()
                                             if k.startswith('auxiliary.coverage.')})
            self.model.auxiliary.coverage.register_forward_pre_hook(self._capture)
        if self.kind in ('geometry', 'blend'):
            self.geometry = json.loads(Path(candidate['geometry']).read_text())
        self.calibration = candidate.get('calibration')

    def _capture(self, module, inputs):
        self.features = inputs[0]

    @property
    def parameters(self):
        count = sum(p.numel() for p in self.model.parameters())
        if self.extra_head is not None:
            count += sum(p.numel() for p in self.extra_head.parameters())
        if self.geometry is not None:
            count += sum(np.asarray(layer['weight']).size + np.asarray(layer['bias']).size
                         for layer in self.geometry['layers'])
        return int(count)

    @torch.inference_mode()
    def predict(self, volume, transform=None, spacing=None):
        config = self.config
        gray, _ = fast_sampled_input(volume, config['size'], config['count'], transform)
        values = volume.ravel(order='K')
        sample = values[::max(1, values.size//80000)]
        hu = fast_hu_features(transform(sample) if transform is not None else sample)
        x,y = tensor_inputs(gray,hu,self.state,self.device)
        with torch.autocast(self.device.type, enabled=self.device.type=='cuda'):
            prediction, cover, quality = self.model(x,y)
            extra_logits = self.extra_head(self.features) if self.extra_head is not None else None
        if 'coverage_bias' in config:
            bias = torch.tensor(config['coverage_bias'],device=self.device)
            cover = cover+bias
            if extra_logits is not None:
                extra_logits = extra_logits+bias
        if 'hu_bias' in config:
            quality = quality+torch.tensor(config['hu_bias'],device=self.device)
        cover, quality = cover[0].float().cpu().numpy(), quality[0].float().cpu().numpy()
        records = packed_decode(prediction,config['count'],config['size'])
        row = dict(detections=records,coverage_logits=cover.tolist(),coverage_prediction=cover.argmax(-1).tolist(),
                   hu_logits=quality.tolist(),hu_prediction=int(quality.argmax()),shape=list(volume.shape),
                   spacing_mm=[float(v) for v in spacing] if spacing is not None else None)
        boxes = proposals(row,config)
        if self.kind in ('geometry','blend'):
            from prjiav.coverage_geometry import geometry_logits
            geometry_logits_value = geometry_logits(row,self.geometry,boxes)
            if self.kind=='blend':
                weight = self.candidate.get('head_weight',.5)
                probabilities = weight*softmax(extra_logits[0].float().cpu().numpy()) + (1-weight)*softmax(geometry_logits_value)
                cover = np.log(np.maximum(probabilities,1e-12))
            else:
                cover = geometry_logits_value
        if self.kind=='calibration':
            from prjiav.coverage_calibration import predict_coverage
            row['coverage_prediction'] = np.asarray(predict_coverage(cover,self.calibration)).tolist()
        else:
            row['coverage_logits'] = cover.tolist()
            row['coverage_prediction'] = cover.argmax(-1).tolist()
        return row, boxes
