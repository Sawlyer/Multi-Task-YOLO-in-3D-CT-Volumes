"""Freeze candidates from tuning evidence before confirmation data are evaluated."""
import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('root', 'base', 'checkpoint', 'output'):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    root = args.root
    policy = json.loads((root / 'policy/results.json').read_text())
    speed = json.loads((root / 'speed-gpu/results.json').read_text())
    architecture = json.loads((root / 'architecture/results.json').read_text())
    static = {r['config']['count']: r for r in policy['static']}
    packed = speed['variants']['packed']['probability_equivalence']
    if packed['box_max_absolute_normalized_delta'] != 0 or packed['coverage_argmax_agreement'] != 1 or packed['hu_argmax_agreement'] != 1:
        raise ValueError('Packed optimization must agree on tuning cases')
    if any(arm['selected_epoch'] != 0 for arm in architecture['arms'].values()):
        raise ValueError('Architecture decision requires review')
    baseline = static[24]['baseline_config']
    best = policy['selected']['best']
    balanced = policy['selected']['balanced']
    fast = policy['selected']['fast']
    if best['type'] != 'static' or fast['type'] != 'static' or balanced['type'] != 'adaptive':
        raise ValueError('Unexpected tuning selections')
    checkpoint = str(args.checkpoint)
    checksum = digest(args.checkpoint)
    def candidate(name, config, engine='packed'):
        return dict(name=name, checkpoint=checkpoint, sha256=checksum, config=config, engine=engine, type='static')
    candidates = [candidate('reference24', baseline, 'baseline'), candidate('packed24', baseline),
                  candidate('track24', fast['config']), candidate('static26', static[26]['config']),
                  candidate('static32', static[32]['config']), candidate('static40', best['config']),
                  dict(name='adaptive24_40', checkpoint=checkpoint, sha256=checksum, engine='packed',
                       **{k: balanced[k] for k in ('type', 'low', 'high', 'coverage_conf', 'box_conf', 'hu_conf')}),
                  candidate('fused40', best['config'], 'fused_fast')]
    result = dict(manifest_sha256=digest(root / 'confirmation/manifest.json'), base_sha256=digest(args.base),
                  tuning_policy_sha256=digest(root / 'policy/results.json'), speed_sha256=digest(root / 'speed-gpu/results.json'),
                  architecture_sha256=digest(root / 'architecture/results.json'), subjects=40, scenario_seed=2032,
                  selection=policy['selection'], candidates=candidates,
                  rationale='Reference + exact packed optimization; 24/26/32/40 slice tradeoffs; adaptive policy; fused FP16 memory arm. Axial branch stayed at epoch zero on tuning.',
                  confirmation_rule='No hyperparameter or checkpoint changes after confirmation; report every frozen candidate.')
    with args.output.open('x', encoding='utf-8') as file:
        json.dump(result, file, indent=2)


if __name__ == '__main__':
    main()
