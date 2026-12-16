
# Phase 4 — Auxiliary Pathology Supervision

## Objective

Evaluate whether multi-task supervision using poor
corticomedullary differentiation (PCD) and hyperechoic
cortex (HC) improves binary kidney ultrasound classification.

## Label Audit

- Total images: 1,985
- Pathological images: 1,535
- Healthy images: 450
- PCD-positive: 595
- HC-positive: 509
- Pathological images with lesion boxes: 1,323
- SRM lesion class: 11 images (too sparse for the initial experiment)

PCD and HC were selected as auxiliary targets instead
of a nine-class lesion prediction head.

## Model

- Backbone: URFM (ViT-Base, Stage 1 kidney-adapted)
- Fine-tuning: final two transformer blocks and final norm
- Main head: healthy/pathological classification
- Auxiliary head: two independent PCD/HC logits
- Loss: class-weighted cross-entropy + 0.2 * auxiliary BCE
- Auxiliary BCE applied only to pathological training images
- Optimizer: AdamW
- Maximum epochs: 15
- Early stopping patience: 5
- Checkpoint selection: inner-validation ROC-AUC
- Batch size: 2 (Apple MPS)

## Five-Fold OOF Results

| Metric | Binary URFM | URFM + PCD/HC |
|---|---:|---:|
| ROC-AUC | 0.8739 | 0.8710 |
| F1 | 0.8948 | 0.8960 |
| Sensitivity | 0.8977 | 0.8925 |
| Specificity | 0.6289 | 0.6600 |
| False negatives | 157 | 165 |
| False positives | 167 | 153 |

Paired group-aware bootstrap (2,000 resamples):

- ROC-AUC difference: -0.0029
- 95% confidence interval: [-0.0146, +0.0091]

## Decision

Provisional NO-GO for retaining PCD/HC auxiliary supervision.

The auxiliary model did not improve pooled ROC-AUC.
Its small F1 and specificity improvements were accompanied
by lower sensitivity and eight additional false negatives.

This does not prove auxiliary supervision is ineffective.
The baseline used batch size 16, while this experiment used
batch size 2, so the comparison does not isolate the effect
of auxiliary supervision completely.

The auxiliary weight was fixed at 0.2 for this experiment;
no outer-test-based hyperparameter selection was performed.

## Reproducibility

Download Person 2's URFM weights:

    bash scripts/download_backbone_weights.sh

Train a fold:

    python scripts/train_auxiliary.py --fold 0 --epochs 15 --batch-size 2 --alpha 0.2

Evaluate its held-out predictions:

    python scripts/evaluate_auxiliary.py --fold 0 --alpha 0.2 --batch-size 2

Regenerate inner-validation predictions:

    python scripts/save_auxiliary_validation.py --fold 0 --alpha 0.2 --batch-size 2

Results are stored in:

    results/auxiliary_supervision/alpha_0.2/

Trained auxiliary checkpoints are stored locally under:

    results/checkpoints/auxiliary_supervision/alpha_0.2/

These checkpoints are excluded from Git and must be
distributed separately for model-level reproducibility.
