"""Build CVPR paper tables and vector plots from the measured run."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from PIL import Image

from withdrawal.adapter import probability
from withdrawal.evaluate import ARMS


def point_ci(row):
    return '{:.1f} [{:.1f}, {:.1f}]'.format(row['mean']*100, *(v*100 for v in row['ci95']))


def write_rows(path, rows):
    body = ''.join(' & '.join(row) + r' \\' + '\n' for row in rows)
    path.write_text(body + r'\bottomrule' + '\n')


def make_tables(run, dest):
    summary = json.loads((run/'summary.json').read_text())
    labels = ('Standard box', 'Varied boxes', 'Image augmentations')
    audit = summary['audit']
    write_rows(dest/'audit_rows.tex', [
        (label, str(count), point_ci(audit['original'][arm]['paired_win']),
         point_ci(audit['retain_update'][arm]['paired_win']))
        for label, count, arm in zip(labels, (1,4,4), ARMS)])
    write_rows(dest/'utility_rows.tex', [
        (label, *(f"{values[split][metric]:.3f}"
                  for split in ('far_test','kvasir_test') for metric in ('dice','iou')))
        for key, label in [('frozen_head','Frozen MedSAM'),('original','Original adapter'),
                           ('retain_update','Five-step update'),('retrain','Exact refit')]
        for values in [summary['utility'][key]]])
    write_rows(dest/'probability_rows.tex', [
        (label, *(f"{audit[method][arm]['probability_gap']['mean']:.6f}"
                  for method in ('original','retain_update')),
         *(f"{audit[method][arm]['loss_advantage']['mean']:.6f}"
           for method in ('original','retain_update')))
        for label, arm in zip(labels, ARMS)])
    return summary


def contrasts_plot(summary, path):
    fig, ax = plt.subplots(figsize=(3.36, 1.36), layout='constrained')
    names = ['vs. image augmentation', 'vs. standard box']
    ax.axvline(0, lw=.9, ls='--', color='#64748b')
    for y, key in enumerate(('image_augmentations','single_box')):
        row = summary['audit']['retain_update'][f'boxes_minus_{key}']
        x, (lo,hi) = 100*row['mean'], [100*v for v in row['ci95']]
        ax.errorbar(x, y, xerr=[[x-lo],[hi-x]], fmt='o', color='#1f6387', capsize=3)
    ax.set(yticks=[0,1], yticklabels=names, ylim=(-.5,1.5), xlim=(-11,6),
           xlabel='Varied boxes minus control (percentage points)')
    ax.tick_params(labelsize=7.5)
    ax.xaxis.label.set_size(7.5)
    ax.spines[['top','right']].set_visible(False)
    fig.savefig(path)
    plt.close(fig)


def pipeline(path):
    fig, ax = plt.subplots(figsize=(7,2.05))
    ax.set(xlim=(0,14), ylim=(0,4.1))
    ax.axis('off')
    blocks = [
        (0.12,2.54,2.65,.91,'Colonoscopy frame\nand box', '#e9f1f8'),
        (3.13,2.54,3.17,.91,'MedSAM image and prompt\nencoders and mask decoder', '#e9f1f8'),
        (6.73,2.54,3.10,.91,'Cached decoder features\nand base logits', '#e9f1f8'),
        (10.25,2.54,3.55,.91,'Residual head\n33 trainable coefficients', '#e0f0e8'),
        (0.12,.55,4.25,.97,'Same patient frames\nStandard box | Varied boxes | Image changes','#fff2da'),
        (4.87,.55,4.15,.97,'Original head | Five-step update\nExact patient-excluded refit','#e0f0e8'),
        (9.55,.55,4.25,.97,'Paired loss comparison\nHeld-out Dice and IoU','#fff2da')]
    for x,y,w,h,label,color in blocks:
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.04,rounding_size=.14',
                                   linewidth=.8,edgecolor='#42627a',facecolor=color))
        ax.text(x+w/2,y+h/2,label,ha='center',va='center',fontsize=8.1,color='#173046')
    for x0,x1,y in [(2.81,3.10,2.99),(6.33,6.70,2.99),(9.86,10.22,2.99),
                    (4.40,4.84,1.02),(9.06,9.52,1.02)]:
        ax.annotate('', (x1,y),(x0,y),arrowprops=dict(arrowstyle='->',color='#42627a',lw=1))
    ax.text(.12,3.73,'A. Feature extraction and local adaptation',fontsize=9.5,weight='bold',color='#173046')
    ax.text(.12,1.85,'B. Patient withdrawal audit',fontsize=9.5,weight='bold',color='#173046')
    fig.savefig(path,bbox_inches='tight',pad_inches=.04)
    plt.close(fig)


def examples(run, cache, path):
    spec = json.loads((run/'protocol.json').read_text())
    frames = [case for case in spec['cases'] if case['split']=='far_test']
    selected = [frames[i] for i in (0,len(frames)//2,len(frames)-1)]
    audit_patient = min(row['patient'] for row in spec['cases'] if row['audit'])
    fig, axes = plt.subplots(3,4,figsize=(7.0,4.1),layout='constrained')
    with np.load(run/'heads.npz', allow_pickle=False) as weights:
        for row, case in enumerate(selected):
            with Image.open(case['image']) as handle:
                image = handle.convert('RGB')
            with np.load(cache/case['feature'],allow_pickle=False) as record:
                feature, mask, box = record['features'][0],record['mask'],record['boxes'][0]
            panels = [None, mask, probability(feature,weights[audit_patient+'_retain_update'])>.5,
                      probability(feature,weights[audit_patient+'_retrain'])>.5]
            for col, overlay in enumerate(panels):
                ax = axes[row,col]
                ax.imshow(image)
                if col == 0:
                    from matplotlib.patches import Rectangle
                    ax.add_patch(Rectangle(box[:2], box[2]-box[0], box[3]-box[1],
                                           fill=False, lw=1, edgecolor='#ffe06b'))
                else:
                    rgba = np.zeros((*overlay.shape,4))
                    rgba[..., :3], rgba[...,3] = (.12,.86,.55),overlay*.48
                    ax.imshow(rgba,extent=(-.5,image.width-.5,image.height-.5,-.5),
                              interpolation='nearest')
                ax.axis('off')
                if row == 0:
                    ax.set_title(('Frame and prompt','Reference mask','Five-step update','Exact refit')[col],fontsize=8)
    fig.savefig(path,dpi=210)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--dest', type=Path, required=True)
    args = parser.parse_args()
    args.dest.mkdir(parents=True,exist_ok=True)
    summary = make_tables(args.run,args.dest)
    contrasts_plot(summary,args.dest/'audit_contrasts.pdf')
    pipeline(args.dest/'pipeline.pdf')
    examples(args.run,args.cache,args.dest/'examples.pdf')
