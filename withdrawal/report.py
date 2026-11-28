"""Render one measured run into a short report."""
import argparse
import json
from pathlib import Path

from withdrawal.evaluate import ARMS


def percent(row):
    lo, hi = row['ci95']
    return f"{row['mean']*100:.1f}% ({lo*100:.1f}–{hi*100:.1f}%)"


def render(run, pilot=False):
    summary = json.loads((run/'summary.json').read_text())
    audit = summary['audit']
    labels = ['Single standard box', 'Varied boxes', 'Image augmentation']
    lines = [
        '# MedSAM patient withdrawal pilot' if pilot else '# MedSAM patient withdrawal results',
        '',
        f"Trained the local head on {summary['train_patients']} patients "
        f"({summary['train_frames']} frames), then tested {summary['withdrawal_requests']} "
        f"separate simulated withdrawals ({summary['audit_frames']} frames).",
        '',
        '| Query condition | Before removal | After five-step update |',
        '|---|---:|---:|',
    ]
    for label, arm in zip(labels, ARMS):
        lines.append(f"| {label} | {percent(audit['original'][arm]['paired_win'])} | "
                     f"{percent(audit['retain_update'][arm]['paired_win'])} |")
    lines.extend(['', 'Entries are the fraction of requests where a fixed lower mask loss rule '
                  'ranks the candidate ahead of its patient-excluded reference. Parentheses give '
                  '95% bootstrap intervals over requests, conditional on the original head and split.', ''])
    for comparator, label in [('single_box', 'single box'), ('image_augmentations', 'image augmentation')]:
        estimate = audit['retain_update'][f'boxes_minus_{comparator}']
        lo, hi = estimate['ci95']
        lines.append(f"- After the update, varied boxes minus {label} measured "
                     f"{estimate['mean']*100:+.1f} percentage points "
                     f"(95% interval {lo*100:+.1f} to {hi*100:+.1f}).")
    original = audit['original']
    after = audit['retain_update']
    labels_by_arm = dict(zip(ARMS, labels))
    lines.extend(['', '| Query condition | Mean probability gap before | Mean probability gap after |',
                  '|---|---:|---:|'])
    for arm in ARMS:
        lines.append(f"| {labels_by_arm[arm]} | {original[arm]['probability_gap']['mean']:.5f} | "
                     f"{after[arm]['probability_gap']['mean']:.5f} |")
    lines.extend(['', '| Model | Benchmark | Dice | IoU |', '|---|---|---:|---:|'])
    for method, benchmarks in summary['utility'].items():
        for split, metrics in benchmarks.items():
            lines.append(f"| {method.replace('_',' ')} | {split.replace('_',' ')} | "
                         f"{metrics['dice']:.3f} | {metrics['iou']:.3f} |")
    timing = summary['timings_ms']
    seconds = summary['extraction']['total_seconds']
    lines.extend(['', 'Utility is measured on a 64 × 64 grid. FAR scores average by patient, '
                  'and Kvasir scores average by image.', '',
                  f"Frozen feature extraction took {seconds/60:.2f} minutes of recorded per-frame "
                  f"time on {', '.join(summary['extraction']['devices']) or 'an unlogged device'}. "
                  f"After assembling the shared retained statistics, the median exact solve took "
                  f"{timing['solve_ms']:.3f} ms and the five-step update took {timing['update_ms']:.3f} ms.", ''])
    if pilot:
        lines.extend(['The pilot verifies end-to-end execution. The small request count limits any '
                      'comparative conclusion. The full-study configuration was fixed before this pilot.', ''])
    elif any(after[f'boxes_minus_{key}']['ci95'][0] <= 0 for key in ('single_box','image_augmentations')):
        lines.extend(['The paired intervals do not support an improvement over both controls for this '
                      'local adapter and audit score.', ''])
    lines.extend(['[Audit plot](audit.png) · [Patient scores](audit_per_patient.csv) · [Raw summary](summary.json)', ''])
    (run/'RESULTS.md').write_text('\n'.join(lines))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    render(args.run, args.pilot)
