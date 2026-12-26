"""Evaluate frozen multi-task candidates on unused subjects, with native latency."""
import argparse
import gc
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from prjiav.hu_reference import intensity_features
from prjiav.infer import load_volume
from prjiav.joint_yolo import sampled_input
from prjiav.research_policy import proposals, uncertain
from prjiav.research_architecture import load_architecture
from prjiav.train import iou3d
from scripts.confirm_joint_filter import paired
from scripts.research_policy import metrics, utility
from scripts.research_sampling import scenarios
from scripts.research_speed import fast_hu_features, fast_sampled_input, load_model, run_case


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def config_with_bias(config, state):
    return {**state['config'], **config}


def public_case(case):
    return {k: v for k, v in case.items() if k != 'hu'}


def predict(model, state, candidate, volume, transform=None):
    engine = candidate.get('engine', 'baseline')
    optimized = engine not in ('baseline', 'architecture')
    sample_input = fast_sampled_input if optimized else sampled_input
    features = fast_hu_features if optimized else intensity_features
    flat = volume.ravel(order='K')
    sample = flat[::max(1, flat.size // 80000)]
    hu = features(transform(sample) if transform is not None else sample)
    device = torch.device('cuda')

    def single(raw_config):
        config = config_with_bias(raw_config, state)
        gray, _ = sample_input(volume, config['size'], config['count'], transform)
        detections, cover, quality, cp, qp, _ = run_case(
            model, gray, hu, state, config, device, 'baseline' if engine == 'architecture' else engine, assemble_boxes=False)
        row = dict(detections=detections, coverage_prediction=cover.tolist(), hu_prediction=quality,
                   coverage_logits=np.log(np.maximum(cp, 1e-12)).tolist(),
                   hu_logits=np.log(np.maximum(qp, 1e-12)).tolist())
        return row, proposals(row, config)

    if candidate['type'] == 'static':
        row, boxes = single(candidate['config'])
        return row, boxes, False
    row, boxes = single(candidate['low'])
    escalation = uncertain(row, candidate['low'], candidate['coverage_conf'],
                           candidate['box_conf'], candidate['hu_conf'])
    if escalation:
        row, boxes = single(candidate['high'])
    return row, boxes, escalation


def aggregate(rows, boxes):
    subjects = {}
    outside = outside_box = outside_gated = visible = visible_box = visible_gated = 0
    for row, proposed in zip(rows, boxes):
        entry = subjects.setdefault(row['subject'], dict(coverage_target=[], coverage_pred=[], hu_target=[], hu_pred=[]))
        if row['quality'] == 0:
            entry['coverage_target'].extend(row['cover'])
            entry['coverage_pred'].extend(row['coverage_prediction'])
            for target, prediction, box in zip(row['cover'], row['coverage_prediction'], proposed):
                outside += target == 2
                outside_box += target == 2 and box is not None
                visible += target in (0, 1)
                visible_box += target in (0, 1) and box is not None
                outside_gated += target == 2 and box is not None and prediction != 2
                visible_gated += target in (0, 1) and box is not None and prediction != 2
        if row['original'] or row['quality'] != 0:
            entry['hu_target'].append(row['quality'])
            entry['hu_pred'].append(row['hu_prediction'])
        if row['original']:
            entry['present'] = row['present']
            entry['iou'] = iou3d(np.asarray([p['box'] if p else np.zeros(6) for p in proposed]),
                                 np.asarray(row['boxes'])).tolist()
            entry['score'] = [p['score'] if p else None for p in proposed]
    return subjects, dict(outside=outside, outside_boxes=outside_box, outside_boxes_after_gate=outside_gated,
                          visible=visible, visible_boxes=visible_box, visible_boxes_after_gate=visible_gated)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('source', 'base', 'protocol', 'output'):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    manifest = args.source / 'manifest.json'
    if digest(manifest) != protocol['manifest_sha256'] or digest(args.base) != protocol['base_sha256']:
        raise ValueError('Frozen base/manifest mismatch')
    subjects = sorted(json.loads(manifest.read_text())['subjects'])
    if len(subjects) != 40:
        raise ValueError('Expected 40 confirmation subjects')
    for candidate in protocol['candidates']:
        if digest(Path(candidate['checkpoint'])) != candidate['sha256']:
            raise ValueError('Checkpoint mismatch')
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'protocol.json').write_text(json.dumps(protocol, indent=2))
    torch.set_num_threads(2)
    torch.manual_seed(2032)
    summary = {}
    records = {}
    groups = {}
    evaluations = {c['name']: dict(rows=[], boxes=[], escalation=[]) for c in protocol['candidates']}
    # Reuse the native case across candidates; profile each model in isolation later.
    def make_model(candidate):
        state = torch.load(candidate['checkpoint'], map_location='cpu', weights_only=True)
        engine = candidate.get('engine', 'baseline')
        if engine == 'architecture':
            model = load_architecture(args.base, state).cuda().eval()
        else:
            model = load_model(args.base, state, engine, torch.device('cuda'))
        return model, state

    from contextlib import ExitStack
    with ExitStack() as stack:
        files = {}
        for candidate in protocol['candidates']:
            key = (candidate['checkpoint'], candidate.get('engine', 'baseline'))
            if key not in groups:
                groups[key] = make_model(candidate)
            files[candidate['name']] = stack.enter_context(gzip.open(
                args.output / f"{candidate['name']}.jsonl.gz", 'wt', encoding='utf-8'))
        for i, subject in enumerate(subjects):
            for case, volume, transform in scenarios(args.source, subject):
                for candidate in protocol['candidates']:
                    name = candidate['name']
                    model, state = groups[(candidate['checkpoint'], candidate.get('engine', 'baseline'))]
                    predicted, proposed, escalated = predict(model, state, candidate, volume, transform)
                    row = {**public_case(case), **predicted}
                    data = evaluations[name]
                    data['rows'].append(row)
                    data['boxes'].append(proposed)
                    data['escalation'].append(escalated)
                    files[name].write(json.dumps({**row, 'proposals': proposed, 'escalated': escalated}) + '\n')
            print('accuracy', i+1, '/', len(subjects), flush=True)
    del model, state, groups
    gc.collect()
    torch.cuda.empty_cache()
    for candidate in protocol['candidates']:
        name = candidate['name']
        model, state = make_model(candidate)
        data = evaluations[name]
        rows, boxes, escalation = data['rows'], data['boxes'], data['escalation']
        result = metrics(rows, boxes)
        records[name], false_boxes = aggregate(rows, boxes)
        timings, peaks = [], []
        for i, subject in enumerate(subjects):
            start = perf_counter()
            volume, _ = load_volume(args.source / subject / 'ct.nii.gz')
            loaded = perf_counter()
            torch.cuda.reset_peak_memory_stats()
            predict(model, state, candidate, volume)
            torch.cuda.synchronize()
            end = perf_counter()
            if i:
                timings.append([(loaded-start)*1000, (end-loaded)*1000, (end-start)*1000])
                peaks.append(torch.cuda.max_memory_allocated()/2**20)
        summary[name] = dict(metrics=result, utility=utility(result), parameters=sum(p.numel() for p in model.parameters()),
                             p50_ms=np.percentile(timings, 50, axis=0).tolist(), p95_ms=np.percentile(timings, 95, axis=0).tolist(),
                             peak_mib=max(peaks), simulated_coverage_boxes=false_boxes,
                             clean_escalation_rate=float(np.mean([e for e,r in zip(escalation,rows) if r['original']])),
                             all_escalation_rate=float(np.mean(escalation)))
        print(name, summary[name], flush=True)
        (args.output / 'partial.json').write_text(json.dumps(summary, indent=2))
        del model, state
        gc.collect()
        torch.cuda.empty_cache()
    reference = records[protocol['candidates'][0]['name']]
    result = {'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__, 'subjects': len(subjects), 'results': summary,
              'paired_bootstrap': {name: paired(reference, row) for name, row in records.items() if row is not reference}}
    (args.output / 'results.json').write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
