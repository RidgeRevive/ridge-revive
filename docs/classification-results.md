# Classification and localization results (Person 2)

Held-out test subjects (7, 10, 17, 21), 640 images: 40 clean and 120 per
damage type (40 per severity). Models: `models/damage_classifier.pt` and
`models/damage_localizer.pt`, both trained on the training subjects and
selected on the validation subjects. Setup and training are in
`docs/classification.md`.

Reproduce (writes local files to `results/classification_report/`):

```bash
python -m src.classification.report --classifier models/damage_classifier.pt \
  --localizer-metrics models/damage_localizer.metrics.json
```

The report runs the same inference adapter as the application
(`TorchDamageClassifier`, confidence gate off). The damage confusion matrix
is identical to the one written by training (`damage_classifier.metrics.json`).

## Damage type

Accuracy 70.8%, macro precision 67.7%, macro recall 64.3%, macro F1 65.0%.

| Damage | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| clean | 19.2% | 12.5% | 15.2% | 40 |
| blur | 92.1% | 87.5% | 89.7% | 120 |
| noise | 50.9% | 69.2% | 58.7% | 120 |
| scratch | 53.7% | 65.8% | 59.2% | 120 |
| partial missing | 96.4% | 88.3% | 92.2% | 120 |
| low contrast | 93.8% | 62.5% | 75.0% | 120 |

Confusion matrix (rows = true, columns = predicted):

| | clean | blur | noise | scratch | partial missing | low contrast |
|---|---|---|---|---|---|---|
| clean | **5** | 0 | 24 | 11 | 0 | 0 |
| blur | 1 | **105** | 0 | 8 | 1 | 5 |
| noise | 5 | 0 | **83** | 32 | 0 | 0 |
| scratch | 10 | 0 | 31 | **79** | 0 | 0 |
| partial missing | 2 | 5 | 0 | 7 | **106** | 0 |
| low contrast | 3 | 4 | 25 | 10 | 3 | **75** |

## Severity

The app's rule: clean is always `none`; a damaged prediction picks the most
likely of mild, moderate and severe. Accuracy 53.6%, macro F1 45.0%.

| Severity | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| none | 19.2% | 12.5% | 15.2% | 40 |
| mild | 50.7% | 58.0% | 54.1% | 200 |
| moderate | 49.4% | 38.0% | 42.9% | 200 |
| severe | 63.2% | 73.0% | 67.7% | 200 |

| | none | mild | moderate | severe |
|---|---|---|---|---|
| none | **5** | 29 | 6 | 0 |
| mild | 14 | **116** | 56 | 14 |
| moderate | 6 | 47 | **76** | 71 |
| severe | 1 | 37 | 16 | **146** |

Training's own metrics file reports 46.9% severity accuracy, because there
the severity head is scored on its own without the clean/none rule.

## Localization

Thresholds were chosen on validation (0.35, and 0.10 for scratch and partial
missing). Test subjects, per damage type:

| Damage | IoU | Dice | Pixel precision | Pixel recall |
|---|---|---|---|---|
| blur | 0.844 | 0.915 | 98.4% | 85.6% |
| noise | 0.357 | 0.526 | 42.8% | 68.4% |
| low contrast | 0.832 | 0.908 | 97.7% | 84.8% |
| scratch | 0.568 | 0.724 | 88.7% | 61.2% |
| partial missing | 0.823 | 0.903 | 92.8% | 87.9% |

Macro Dice 0.795. On the unsafe types, 13.9% of the damaged pixels are not
excluded at the 0.10 threshold.

## Findings

- Blur, partial missing and low contrast are recognized reliably (F1 75-92%).
- Clean prints are rarely predicted as clean (recall 12.5%): most go to noise
  or scratch. A likely reason is the speckle texture of SOCOFing prints,
  which resembles light noise.
- Noise and scratch are confused in both directions (32 and 31 images).
- Moderate severity is the hardest level; mild and severe are separated better.
- Noise is the weakest localization (IoU 0.36): noise looks like the
  natural print texture.
- About 39% of scratch pixels are missed. Missed unsafe pixels can stay in
  matching, so the app shows the damage mask for review and the confidence
  gate can send uncertain scratch predictions to manual review.

All numbers are synthetic damage on SOCOFing prints, so they do not measure
performance on real damaged acquisitions.
