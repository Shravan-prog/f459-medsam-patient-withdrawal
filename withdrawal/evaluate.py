"""Evaluate leave-one-patient-out unlearning against exact local retraining."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from withdrawal.adapter import RIDGE, TARGET_LOGIT, average_stats, dice_iou, frame_stats, log_loss, probability, retrain, retain_update

ARMS = ('single_box', 'varied_boxes', 'image_augmentations')
METHODS = ('original', 'retain_update', 'retrain')
UPDATE_STEPS = 5


def arm_indices(query_count):
    return {'single_box': [0], 'varied_boxes': list(range(query_count)),
            'image_augmentations': [0, *range(query_count, 2*query_count-1)]}


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def paired_win(loss_delta):
    """Fraction of requests the fixed lower-loss membership rule ranks correctly."""
    loss_delta = np.asarray(loss_delta)
    return np.where(np.abs(loss_delta) <= 1e-7, .5, (loss_delta > 0).astype(float))


def interval(values, draws):
    values = np.asarray(values)
    means = values[draws].mean(axis=1)
    return dict(mean=float(values.mean()), ci95=np.percentile(means, [2.5,97.5]).tolist())


def audit_patient(frames, heads, query_count):
    values = defaultdict(list)
    for _, features, mask in frames:
        outputs = {name: probability(features, head) for name, head in heads.items()}
        reference = outputs['retrain']
        reference_loss = log_loss(reference, mask)
        for arm, indices in arm_indices(query_count).items():
            for name in ('original', 'retain_update'):
                delta = reference_loss - log_loss(outputs[name], mask)
                gap = np.abs(reference - outputs[name]).mean(axis=(-2, -1))
                values[arm, name].append((delta[indices].mean(), gap[indices].mean()))
    return [dict(arm=arm, method=name, query_count=len(arm_indices(query_count)[arm]),
                 loss_advantage=float(np.mean(scores, axis=0)[0]),
                 probability_gap=float(np.mean(scores, axis=0)[1]))
            for (arm, name), scores in values.items()]


def utility(frames, head):
    groups = defaultdict(list)
    for row, features, mask in frames:
        scores = dice_iou(probability(features[:1], head)[0], mask)
        groups[row['patient'] or row['key']].append(scores)
    return np.mean([np.mean(scores, axis=0) for scores in groups.values()], axis=0)


def plotting(path, summary):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.1), sharey=True)
    labels = ['Single box', 'Varied boxes', 'Augmented images']
    for ax, method in zip(axes, ('original', 'retain_update')):
        stats = [summary[method][arm]['paired_win'] for arm in ARMS]
        y = np.array([x['mean'] for x in stats])
        lo, hi = np.array([x['ci95'] for x in stats]).T
        ax.errorbar(range(3), y, yerr=[np.maximum(0,y-lo), np.maximum(0,hi-y)],
                    marker='o', capsize=4, color='#17588d', ls='none')
        ax.axhline(.5, color='gray', linestyle='--')
        ax.set(xticks=range(3), xticklabels=labels, ylim=(0,1.04),
               title={'original':'Before removal', 'retain_update':'After approximate update'}[method])
        ax.tick_params(axis='x', labelrotation=18)
    axes[0].set_ylabel('Paired fraction ranked by lower mask loss')
    fig.tight_layout()
    fig.savefig(path, dpi=175)
    plt.close(fig)


def evaluate(cache, output):
    manifest = json.loads((cache/'manifest.json').read_text())
    query_count = manifest['settings']['queries']
    cases = manifest['cases']
    missing = [row['key'] for row in cases if not (cache/row['feature']).is_file()]
    if missing:
        raise ValueError(f'{len(missing)} missing feature files; complete extraction before evaluation')
    output.mkdir(parents=True, exist_ok=False)
    train_stats = defaultdict(list)
    audit_frames = defaultdict(list)
    test_frames = defaultdict(list)
    for row in cases:
        with np.load(cache/row['feature'], allow_pickle=False) as saved:
            features, mask = saved['features'], saved['mask']
        expected_queries = 2*query_count-1 if row['audit'] else 1
        if len(features) != expected_queries or not np.isfinite(features).all():
            raise ValueError(f'Invalid cache entry: {row["key"]}')
        frame = (row, features, mask)
        if row['split'] == 'train':
            train_stats[row['patient']].append(frame_stats(features[0], mask))
            if row['audit']:
                audit_frames[row['patient']].append(frame)
        else:
            test_frames[row['split']].append(frame)
    if not audit_frames or not test_frames['far_test']:
        raise ValueError('Missing test or audit patients')
    for patient, frames in audit_frames.items():
        if len(frames) != len(train_stats[patient]):
            raise ValueError(f'Partial patient request: {patient}')
    patient_stats = {patient: average_stats(stats) for patient, stats in train_stats.items()}
    before = time.perf_counter()
    original = retrain(average_stats(patient_stats.values()))
    original_ms = (time.perf_counter() - before)*1e3
    rows, utility_rows, weights = [], [], {'original': original}
    timing = []
    starting_metrics = {split: dict(zip(('dice','iou'), utility(frames, original)))
                        for split, frames in test_frames.items()}
    frozen_metrics = {split: dict(zip(('dice','iou'), utility(frames, np.zeros_like(original))))
                      for split, frames in test_frames.items()}
    heldout_patients = {row['patient'] for row, *_ in test_frames['far_test']}
    if heldout_patients & patient_stats.keys():
        raise ValueError('Training/test patient leakage')
    for i, (patient, frames) in enumerate(sorted(audit_frames.items()), 1):
        start = time.perf_counter()
        retained = average_stats(value for key, value in patient_stats.items() if key != patient)
        prep_ms = (time.perf_counter()-start)*1e3
        start = time.perf_counter()
        exact = retrain(retained)
        exact_ms = (time.perf_counter()-start)*1e3
        start = time.perf_counter()
        updated = retain_update(original, retained, steps=UPDATE_STEPS)
        approximate_ms = (time.perf_counter()-start)*1e3
        heads = dict(original=original, retain_update=updated, retrain=exact)
        timing.append(dict(patient=patient, retained_stats_ms=prep_ms,
                           solve_ms=exact_ms, update_ms=approximate_ms))
        for name in METHODS[1:]:
            weights[f'{patient}_{name}'] = heads[name]
            for split, examples in test_frames.items():
                dice, iou = utility(examples, heads[name])
                utility_rows.append(dict(patient=patient, method=name, split=split, dice=dice, iou=iou))
        rows.extend(dict(patient=patient, frames=len(frames), **row)
                    for row in audit_patient(frames, heads, query_count))
        if i == 1 or i % 8 == 0 or i == len(audit_frames):
            print(f'Evaluated {i}/{len(audit_frames)} withdrawal requests', flush=True)
    audit_summary = {}
    draws = np.random.default_rng(manifest['settings']['seed'] + 1).integers(
        0, len(audit_frames), size=(5000,len(audit_frames)))
    for method in METHODS[:2]:
        by_arm = {arm: [row for row in rows if row['method']==method and row['arm']==arm] for arm in ARMS}
        wins = {arm: paired_win([row['loss_advantage'] for row in by_arm[arm]]) for arm in ARMS}
        audit_summary[method] = {
            arm: dict(paired_win=interval(wins[arm],draws),
                      loss_advantage=interval([r['loss_advantage'] for r in by_arm[arm]],draws),
                      probability_gap=interval([r['probability_gap'] for r in by_arm[arm]],draws))
            for arm in ARMS}
        for comparator in ('single_box','image_augmentations'):
            audit_summary[method][f'boxes_minus_{comparator}'] = interval(
                wins['varied_boxes']-wins[comparator], draws)
    mean_utility = {method: {split: {
        metric: float(np.mean([row[metric] for row in utility_rows
                              if row['method']==method and row['split']==split]))
        for metric in ('dice','iou')} for split in test_frames} for method in METHODS[1:]}
    extract_log = cache/'extraction.jsonl'
    extract_times = {}
    if extract_log.is_file():
        extract_times = {entry['feature']: entry for entry in
                         map(json.loads, extract_log.read_text().splitlines())}
    per_case_times = [extract_times[row['feature']] for row in cases if row['feature'] in extract_times]
    summary = dict(settings=manifest['settings'],
                   head_protocol=dict(ridge=RIDGE, target_logit=TARGET_LOGIT, update_steps=UPDATE_STEPS,
                                      patient_bootstrap_draws=len(draws)),
                   extraction=dict(logged_cases=len(per_case_times),
                                   total_seconds=sum(entry['seconds'] for entry in per_case_times),
                                   devices=sorted({entry['device'] for entry in per_case_times})),
                   train_patients=len(train_stats),
                   withdrawal_requests=len(audit_frames), audit_frames=sum(map(len,audit_frames.values())),
                   train_frames=sum(map(len,train_stats.values())), far_test_patients=len(heldout_patients),
                   test_frames={split: len(frames) for split,frames in test_frames.items()},
                   audit=audit_summary, utility=dict(frozen_head=frozen_metrics, original=starting_metrics, **mean_utility),
                   timings_ms=dict(original_fit_with_stats_aggregation=original_ms, **{
                       field: float(np.median([row[field] for row in timing])) for field in list(timing[0])[1:]}))
    for filename, table in [('audit_per_patient.csv',rows),('utility_per_request.csv',utility_rows),
                            ('head_timings.csv',timing)]:
        write_csv(output/filename, table)
    np.savez(output/'heads.npz', **weights)
    (output/'protocol.json').write_text(json.dumps(manifest, indent=2)+'\n')
    plotting(output/'audit.png', audit_summary)
    (output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=Path('data/withdrawal_cache'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.cache, args.output)
