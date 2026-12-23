# Damage classifier training experiments

Goal: check whether simple training changes improve the damage classifier,
mainly its weak points (clean prints predicted as noise or scratch, noise and
scratch confused). Every model was compared on the **validation** subjects
only (2, 8, 11, 13, 22); the test subjects were not used to choose anything.

## Bug fixed: the "best" checkpoint was the last epoch

`train()` kept the best validation epoch with
`value.detach().cpu()`. On a CPU-only machine `.cpu()` returns the same
tensor, so the stored "best" state kept changing with training and the saved
checkpoint was always the **last** epoch. With augmentation this mattered a
lot: the best epoch reached 76.9% validation accuracy, while the saved last
epoch gave 43.1%. The state is now copied with `.clone()`, and
`tests/test_classification_training.py` checks that the saved weights are
those of the best validation epoch (the test fails with the old line).

Models trained on a CPU with the old code should be retrained.

## New training options

```bash
python -m src.classification.training data/prepared/manifest.csv \
  --output models/damage_classifier.pt --augment
```

- `--augment`: random horizontal flip and random 90-degree rotation of every
  training image. Damage type and severity do not depend on orientation.
- `--class-weights`: inverse-frequency loss weights for damage and severity
  (clean is 1 of every 16 training images).

Both are off by default, so existing commands behave as before (apart from
the bug fix).

## Results (validation subjects, 800 images, app inference adapter, gate off)

| Model | Damage accuracy | Damage macro F1 | Clean recall | Severity accuracy | Severity macro F1 |
|---|---|---|---|---|---|
| Current model (`damage_classifier.pt`, class weights, early stopping) | 72.8% | **69.2%** | 34% | 54.2% | 48.2% |
| main training code, no options | 67.4% | 59.7% | 0% | 63.7% | 48.8% |
| `--augment` | **76.9%** | 67.4% | 0% | **68.5%** | **53.3%** |
| `--augment --class-weights` | 62.6% | 60.2% | 42% | 54.9% | 52.6% |

All runs: 20 epochs, AdamW 1e-3, batch 32, seed 42, best epoch by validation
damage macro F1. The last row comes from the run before the bug fix; its
numbers are those of its best epoch as recorded during training.

## Decision

The selection metric is validation damage macro F1, and on it the current
model is still the best (69.2% vs 67.4%). The application keeps
`damage_classifier.pt`; the test results in `docs/classification-results.md`
stay valid.

Augmentation clearly helps damage accuracy (+9 points over the same code
without it) and severity (+5 points), but without class weights the model never
predicts clean. Adding class weights brought clean back (42% recall) but
lowered the other classes, so validation macro F1 fell. Next things to try, judged on validation only:

1. `--augment` with the class weighting, early stopping and learning-rate
   schedule used for the current model (its training code is not in `main`
   yet).
2. A lower learning rate or a cosine schedule: with augmentation the
   validation accuracy jumps between 28% and 77% from epoch to epoch.

## Round 3: cosine schedule and mean-F1 selection

Both runs: 25 epochs, `--augment --cosine --select mean` (the best epoch is
picked by the mean of damage and severity macro F1 on validation). Scores come
from the application adapter with no confidence gate.

| Model (validation subjects) | Damage acc | Damage macro F1 | Clean recall | Severity acc | Severity macro F1 |
|---|---|---|---|---|---|
| current `damage_classifier.pt` | 72.8% | 69.2% | 34% | 54.2% | 48.2% |
| `--class-weights` (awc) | **74.8%** | **72.7%** | **58%** | 58.8% | 54.6% |
| no class weights (ac) | 78.7% | 69.1% | 0% | 70.8% | 55.1% |

Without class weights the model again never predicts clean, so it is rejected.
The class-weighted run is better than the current model on every validation
metric, so it was checked once on test subjects:

| Model (test subjects) | Damage acc | Damage macro F1 | Severity acc | Severity macro F1 |
|---|---|---|---|---|
| current | 70.8% | 65.0% | 53.6% | 45.0% |
| awc | 72.3% | 66.2% | 59.5% | 50.3% |

The gain is modest, and clean recall on test stays at 12% for both models.

Reproduce:

    python -m src.classification.training data/prepared/manifest.csv \
        --output models/damage_classifier_v2.pt --epochs 25 \
        --augment --class-weights --cosine --select mean

### Confidence warning in the application

On validation, labels with confidence below 0.5 contained 198 of the 202
errors, and labels at or above 0.5 were right 99% of the time (the current
model gives a similar result: 214 of 218 errors, 99%). On test subjects, the
same rule caught 148 of 177 errors, and labels at or above 0.5 were right 92%
of the time. The application now shows a "Low confidence" warning under 0.5
but still lets the user continue.
