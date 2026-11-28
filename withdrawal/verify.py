"""Check study coverage and recompute a sample of saved audit scores."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from withdrawal.adapter import average_stats, frame_stats, log_loss, probability, retrain, retain_update
from withdrawal.evaluate import ARMS, UPDATE_STEPS, arm_indices


def verify(cache, run):
    manifest = json.loads((run/'protocol.json').read_text())
    cases = manifest['cases']
    summary = json.loads((run/'summary.json').read_text())
    training = Counter(row['patient'] for row in cases if row['split']=='train')
    held = {row['patient'] for row in cases if row['split']=='far_test'}
    expected = Counter(row['patient'] for row in cases if row['audit'])
    assert not (training.keys() & held)
    assert len(training) == summary['train_patients']
    assert len(expected) == summary['withdrawal_requests']
    assert sum(expected.values()) == summary['audit_frames']
    assert all(training[patient] == count for patient, count in expected.items())
    with (run/'audit_per_patient.csv').open() as stream:
        scores = list(csv.DictReader(stream))
    assert len(scores) == 6*len(expected)
    assert len({(row['method'],row['arm'],row['patient']) for row in scores}) == len(scores)
    assert all(int(row['frames']) == expected[row['patient']] for row in scores)
    assert all(np.isfinite(float(row['loss_advantage'])) for row in scores)
    patient = sorted(expected)[0]
    stats = {}
    with np.load(run/'heads.npz', allow_pickle=False) as heads:
        samples = []
        for row in cases:
            with np.load(cache/row['feature'], allow_pickle=False) as record:
                data, mask = record['features'], record['mask']
            if row['split'] == 'train':
                stats.setdefault(row['patient'], []).append(frame_stats(data[0],mask))
            if row['patient'] == patient:
                samples.append((data, mask))
        grouped = {name: average_stats(frames) for name, frames in stats.items()}
        original = retrain(average_stats(grouped.values()))
        remaining = average_stats(stat for name, stat in grouped.items() if patient != name)
        np.testing.assert_allclose(heads['original'], original)
        np.testing.assert_allclose(heads[f'{patient}_retrain'], retrain(remaining))
        np.testing.assert_allclose(heads[f'{patient}_retain_update'], retain_update(original,remaining,UPDATE_STEPS))
        for row in (score for score in scores if score['patient']==patient):
            candidate = original if row['method']=='original' else heads[f"{patient}_{row['method']}"]
            reference = heads[f'{patient}_retrain']
            selection = arm_indices(manifest['settings']['queries'])[row['arm']]
            delta, gap = [], []
            for data, mask in samples:
                a, b = probability(data[selection], reference), probability(data[selection], candidate)
                delta.append((log_loss(a,mask)-log_loss(b,mask)).mean())
                gap.append(np.abs(a-b).mean())
            np.testing.assert_allclose([float(row['loss_advantage']),float(row['probability_gap'])],
                                       [np.mean(delta),np.mean(gap)], rtol=1e-5, atol=1e-8)
    assert set(summary['audit']['original']) >= set(ARMS)
    print(f"Verified {len(cases)} frame records, {len(expected)} complete withdrawal requests, "
          f"{len(scores)} audit rows, plus all saved heads and audit scores for {patient}.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=Path('data/withdrawal_cache'))
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    verify(args.cache,args.run)
