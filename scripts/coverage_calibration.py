"""Compare coverage-only calibrators with subject-grouped cross-validation."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter
from itertools import product

import numpy as np

from prjiav.coverage_calibration import predict_coverage


def read_rows(path, clean=True):
    with gzip.open(path, 'rt', encoding='utf-8') as file:
        rows = [json.loads(row) for row in file]
    return [row for row in rows if row['quality'] == 0] if clean else rows


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def class_f1(target, pred):
    known = target >= 0
    target, pred = target[known], pred[known]
    result = []
    for c in range(3):
        tp = np.count_nonzero((target == c) & (pred == c))
        denominator = np.count_nonzero(target == c) + np.count_nonzero(pred == c)
        result.append(float(2 * tp / denominator) if denominator else None)
    return result


def score(target, pred):
    return float(np.mean([v for v in class_f1(target, pred) if v is not None]))


def metrics(target, pred):
    known = target >= 0
    confusion = np.zeros((3, 3), dtype=int)
    np.add.at(confusion, (target[known], pred[known]), 1)
    return dict(macro=score(target, pred), by_class=class_f1(target, pred), confusion=confusion.tolist(),
                by_organ=[class_f1(target[:, i], pred[:, i]) for i in range(4)], known=int(known.sum()))


def grid():
    # 625 pairs; tie-break towards the unmodified model.
    return sorted(product(np.arange(-3, 3.01, .25), repeat=2), key=lambda x: sum(abs(v) for v in x))


def fit(logits, target, method, presence=None):
    if method == 'identity':
        return {'method': method}
    if method == 'uncertain_partial':
        best = (-np.inf, None)
        # Conservative prior: zero intervention wins tied training scores.
        for high, partial in product((0.,.4,.5,.6,.7,.8,.9),(.05,.1,.2,.3,.4)):
            config = {'method': method, 'thresholds': [high, partial]}
            pred = predict_coverage(logits, config, presence)
            utility = score(target, pred) - .01 * np.mean(pred != logits.argmax(-1))
            if utility > best[0] + 1e-12:
                best = (utility,config)
        return best[1]
    if method == 'organ_bias':
        global_config = fit(logits, target, 'global_bias')
        bias = np.tile(global_config['bias'], (4, 1))
        reference = bias.copy()
        for _ in range(2):
            for organ in range(4):
                for category in (1, 2):
                    best_value = bias[organ, category]
                    best_score = -np.inf
                    for delta in (0., -.5, .5, -1., 1., -1.5, 1.5):
                        bias[organ, category] = reference[organ, category] + delta
                        pred = (logits + bias).argmax(-1)
                        utility = score(target, pred) - .002 * np.abs(bias-reference).sum()
                        if utility > best_score + 1e-12:
                            best_score, best_value = utility, bias[organ, category]
                    bias[organ, category] = best_value
        return {'method': method, 'bias': bias.tolist()}
    best = None
    for a, b in grid():
        config = {'method': method}
        if method == 'global_bias':
            config['bias'] = [0., a, b]
        else:
            config['thresholds'] = [a,b]
        pred = predict_coverage(logits, config)
        utility = score(target, pred) - .001 * (abs(a) + abs(b))
        if best is None or utility > best[0] + 1e-12:
            best = utility, config
    return best[1]


def cross_validate(logits, target, folds, method, presence):
    predicted = np.zeros_like(target)
    configurations = []
    for test in folds:
        train = ~test
        config = fit(logits[train], target[train], method, presence[train])
        predicted[test] = predict_coverage(logits[test], config, presence[test])
        configurations.append(config)
    return metrics(target, predicted), configurations


def paired(target, before, after, groups, seed=2037):
    rng = np.random.default_rng(seed)
    subjects = np.unique(groups)
    rows = [np.flatnonzero(groups == s) for s in subjects]
    diffs = []
    for _ in range(500):
        indices = np.concatenate([rows[i] for i in rng.integers(len(subjects), size=len(subjects))])
        diffs.append(score(target[indices], after[indices]) - score(target[indices], before[indices]))
    return np.percentile(diffs, [2.5, 97.5]).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sampling', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.sampling/'cases-40.jsonl.gz'
    rows = read_rows(path)
    groups = np.asarray([r['subject'] for r in rows])
    subjects = np.unique(groups)
    if len(subjects) != 25 or len(rows) != 75:
        raise ValueError('Expected 25 tuning CT and three clean/crop scenarios per CT')
    target = np.asarray([r['cover'] for r in rows])
    logits = np.asarray([r['coverage_logits'] for r in rows])
    presence = np.asarray([[any(d[1] >= .1 for d in organ) for organ in r['detections']] for r in rows])
    baseline = predict_coverage(logits, {'method': 'identity'})
    if not np.array_equal(baseline, np.asarray([r['coverage_prediction'] for r in rows])):
        raise ValueError('Baseline mismatch')
    # Grouped by CT: all original/cropped cases together.
    rng = np.random.default_rng(2036)
    folds = [np.isin(groups, f) for f in np.array_split(rng.permutation(subjects), 5)]
    results = {}
    for method in ('identity', 'global_bias', 'ordinal', 'outside_first', 'organ_bias', 'uncertain_partial'):
        out_of_fold, configs = cross_validate(logits, target, folds, method, presence)
        config = fit(logits, target, method, presence)
        predicted = predict_coverage(logits, config, presence)
        results[method] = dict(config=config, oof=out_of_fold, fold_configs=configs,
                               full_tune=metrics(target,predicted),
                               full_tune_paired_ci=paired(target,baseline,predicted,groups))
        print(method, 'OOF',out_of_fold['macro'], 'full',results[method]['full_tune']['macro'],config,flush=True)
    # Diagnostic: availability of a second forward would double some cost. No fusion selected.
    fusion = {}
    key = [(r['subject'],r['original'],r['cover']) for r in rows]
    for count in (24,32,48):
        other = read_rows(args.sampling/f'cases-{count}.jsonl.gz')
        if [(r['subject'],r['original'],r['cover']) for r in other] != key:
            raise ValueError('Different scenarios')
        average = (logits + np.asarray([r['coverage_logits'] for r in other])) / 2
        fusion[str(count)] = metrics(target,average.argmax(-1))
    selected = max(results, key=lambda k: results[k]['oof']['macro'])
    # Median CPU postprocessing cost on a single scan; no detector or HU work.
    timings = {}
    for name in results:
        config = results[name]['config']
        samples = []
        for _ in range(10):
            start = perf_counter()
            for i in range(500):
                index = i % len(logits)
                predict_coverage(logits[index], config, presence[index])
            samples.append((perf_counter()-start)*1e6/500)
        timings[name] = float(np.median(samples))
    selected_config = results[selected]['config']
    with gzip.open(args.output/'selected-cases-40.jsonl.gz','wt',encoding='utf-8') as file:
        for row in read_rows(path, clean=False):
            current = np.asarray(row['coverage_logits'])
            current_presence = [any(d[1] >= .1 for d in organ) for organ in row['detections']]
            probability = np.exp(current-current.max(-1,keepdims=True))
            probability /= probability.sum(-1,keepdims=True)
            row['calibration_prediction'] = predict_coverage(current, selected_config, current_presence).tolist()
            row['coverage_probability'] = probability.tolist()
            file.write(json.dumps(row)+'\n')
    report = dict(subjects=25, cases=len(rows), seed=2036, count=40, sampling_sha256=digest(path),
                  methods=results, selected=selected, additional_forward_diagnostic=fusion, median_single_scan_cpu_microseconds=timings,
                  scope='Development tuning group only. Candidate family selected by grouped OOF; final calibration fit on all 25 CT. OOF still optimistic after comparing families.')
    (args.output/'results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('selected',selected, 'fusion', {k:v['macro'] for k,v in fusion.items()},flush=True)


if __name__ == '__main__':
    main()
