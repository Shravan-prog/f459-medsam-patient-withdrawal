# Patient withdrawal audit for MedSAM polyp segmentation

This project asks whether several plausible boxes reveal a stronger residual training signal after simulated patient withdrawal than a standard box or an equal number of image augmentations.

The study extends a question left open by two lines of work. Lethe evaluates medical segmentation unlearning against retraining with U-Net. Loke et al. compare varied box prompts with image augmentation for detecting errors in SAM and MedSAM predictions. Here the comparison concerns the model's response after a simulated removal request. [Lethe, §4.2 and Appendix C.3](https://arxiv.org/html/2608.01094v1), [Loke et al.](https://papers.miccai.org/miccai-2026-sat/UNSURE2026_002.html)

## Data and model

- [FAR-POLYP-SEG](https://doi.org/10.5281/zenodo.20284781) provides 432 positive frames from 187 patients. Use the original files under `Polyp` with the corresponding `BinaryMask` files. The study uses positive frames, with each patient assigned entirely to training or test. From the training patients, a seeded selection supplies 32 separate removal requests, each starting from the same original head.
- The 100 images from the earlier sealed Kvasir-SEG manifest supply an external utility benchmark. They are outside the adapter training population. Independence from the original MedSAM pretraining corpus is unverified.
- The [MedSAM ViT-B checkpoint](https://zenodo.org/records/10689643) is frozen throughout. The trainable component is a 33-parameter residual head on fixed spatial features from the mask decoder. Inference for this experiment uses a 64 × 64 grid. The task is segmentation given a box derived from the reference annotation.
- The local head fits a ridge-regularized, pixelwise squared error against target logits of +4 or −4. It gives each patient the same total weight, averages frames within the patient, and balances foreground and background within each frame. The model trained with all local training patients starts each request. The approximate update takes five gradient steps using only the retained patients. The retrained reference solves the same local objective with every frame from the requested patient excluded.

## Audit

Each model sees the same frames and queries. The single query condition uses the standard box. The other conditions use four queries each, consisting of the base query and three box variations or three image transformations. The image transformations keep coordinates fixed and use two gamma shifts and a Gaussian blur. A fixed lower-loss scoring rule compares the candidate and retrained reference on the same images. Average binary cross entropy over pixels, the chosen queries, and each patient’s frames. A positive reference-minus-candidate difference is a correct ranking under this rule. Report the patient-level fraction ranked correctly, paired bootstrap intervals, and the mean absolute difference in mask probabilities. The before-removal head is the positive control. Bootstrap intervals resample withdrawal requests and are conditional on this trained head and split.

Report Dice and IoU on held-out FAR-POLYP-SEG patients and the external Kvasir-SEG sample. These utility scores are measured on the 64 × 64 grid. An audit signal measures the tested output-based rule, and the comparison concerns the local adapter.

## Reproduce

Start in this directory using a Python 3.11 environment.

```sh
python -m pip install -r requirements.txt
python -m pytest -q
python -m withdrawal.cache --far /path/to/Dataset \
  --checkpoint /path/to/medsam_vit_b.pth \
  --external-manifest /path/to/test.json
python -m withdrawal.evaluate --output outputs/full_run
python -m withdrawal.verify outputs/full_run
python -m withdrawal.report outputs/full_run
```

The cache verifies the checkpoint SHA-256 and keys each frame by its image and mask contents, prompts, and extraction settings. Repeating the cache command resumes finished frames. Output directories are created exclusively to protect prior results. To omit the external benchmark, use `--external-count 0`. To test the pipeline with a small real-data subset while a full cache is being made, run `python -m withdrawal.pilot` followed by `python -m withdrawal.evaluate --cache data/pilot_cache --output outputs/pilot_run`.

`summary.json` contains the study estimates and intervals. `audit_per_patient.csv` records each comparison. `utility_per_request.csv` contains the segmentation scores, `head_timings.csv` separates retained-statistics collection from each head update, and `audit.png` plots the comparisons. The fit timings concern the cached local objective. Feature extraction is tracked separately.

## One-command paper reproduction

Download and extract the official [FAR-POLYP-SEG archive](https://zenodo.org/records/20284781)
and [Kvasir-SEG archive](https://datasets.simula.no/kvasir-seg/). FAR uses CC BY 4.0.
Kvasir-SEG is released for research and education under the [authors' terms](https://github.com/DebeshJha/Kvasir-SEG).
Download `medsam_vit_b.pth` from the [authors' weight release](https://zenodo.org/records/10689643).
The shipped Kvasir manifest contains the 100 original public image IDs, in order.

```sh
python -m withdrawal.reproduce \
  --far /path/to/Dataset \
  --kvasir /path/to/Kvasir-SEG \
  --checkpoint /path/to/medsam_vit_b.pth \
  --output outputs/reproduction
```

This command prints the main results table and writes the full run to the selected output
directory. The first run runs all image encodings. The measured Apple MPS run took roughly
23 minutes for feature extraction. A later run can reuse the cached features. The checked
in [aggregate summary](reference_results/summary.json) provides the submitted values.
Backend and library differences can change low precision features and rankings near ties.
The original local head is included at `weights/original_adapter.npz`.

### Reproduce from an existing feature cache

From the repository root, pass an existing cache containing `manifest.json` and
the feature records. Choose a new output directory. This one-line command
recomputes and verifies the main results table from the cache:

```sh
python -m withdrawal.evaluate --cache data/withdrawal_cache --output outputs/cached_reproduction && python -m withdrawal.verify --cache data/withdrawal_cache outputs/cached_reproduction && python -m withdrawal.report outputs/cached_reproduction && cat outputs/cached_reproduction/RESULTS.md
```

This route uses the cached features and does not load MedSAM or need the raw
dataset archives. Start with the preceding one-command workflow to create a
cache from the official datasets and checkpoint.

For a quick segmentation demonstration, choose a new image and a valid pixel box
`x_min y_min x_max y_max` enclosing its polyp. The demo loads existing weights and saves
an overlay.

```sh
python -m withdrawal.demo --checkpoint /path/to/medsam_vit_b.pth \
  --image /path/to/image.jpg --box 80 60 250 210 --output outputs/demo.png
```

### Live demo with the model preloaded

Before the slot, activate the environment and run:

```sh
python -m withdrawal.demo --checkpoint /path/to/medsam_vit_b.pth --interactive
```

Wait for the ready message, then warm up with a practice image. Leave the same
process open. During the slot, enter a new image, its pixel box and a fresh output
path at the `medsam>` prompt:

```text
"/path/to/unseen image.jpg" 80 60 250 210 outputs/live-demo.png
```

Open the saved PNG to show the box and mask overlay. The process reuses the
loaded MedSAM and residual weights. It performs inference only and needs no
network access. Enter `quit` to exit. The demo shows segmentation given a box.
Use the reproduced results table to explain the separate patient-withdrawal audit.
