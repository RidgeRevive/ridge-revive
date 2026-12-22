# Dataset and AI damage classification

This module owns the dataset pipeline and predicts the primary fingerprint
damage type and its severity. Raw fingerprints, generated images and weights
must stay in the ignored `data/` and `models/` directories.

## Dataset decision

SOCOFing is the recommended starting dataset. Its authors describe 6,000
fingerprints from 600 subjects and provide synthetic alteration variants for
noncommercial research under CC BY-NC-SA. It is useful for prototyping, but its
alterations (obliteration, central rotation and z-cut) do not map one-to-one to
all six RidgeRevive labels. RidgeRevive therefore generates controlled blur,
noise, scratch, partial-missing and low-contrast samples from clean impressions.

Primary references:

- [SOCOFing publication and licence](https://pureportal.coventry.ac.uk/en/publications/sokoto-coventry-fingerprint-dataset/)
- [SOCOFing paper](https://arxiv.org/abs/1807.10609)
- [NIST Special Database 302](https://www.nist.gov/itl/iad/btg/nist-special-database-302)

NIST SD 302 is a stronger later validation option because it contains images
from several acquisition settings. Access is request-based and its terms must
be accepted before use. Do not redistribute either dataset through this repo.

## Labels

The exact labels come from `src.common.contracts`:

- damage: `clean`, `blur`, `noise`, `scratch`, `partial_missing`, `low_contrast`
- severity: `none`, `mild`, `moderate`, `severe`

Only `clean` can use `none`. Split data by `subject_id`, not by image, so the
same person's fingers cannot appear in both training and evaluation.

## Local workflow

1. Place authorized images under `data/`.
2. Point the preparation command at clean/original impressions:

   ```bash
   python -m src.classification.prepare data/SOCOFing/Real \
     --output data/prepared
   ```

   This writes 16 samples per clean impression (clean plus five damage types at
   three severities), aligned masks and `data/prepared/manifest.csv`.
3. Install training dependencies with
   `python -m pip install -r requirements-training.txt`.
4. Train with:

   ```bash
   python -m src.classification.training data/prepared/manifest.csv \
     --output models/damage_classifier.pt
   ```

The training command performs a deterministic 70/15/15 subject split, saves
the best validation checkpoint, and writes accuracy, macro F1 and confusion
matrices to `models/damage_classifier.metrics.json`.

## Integration contract

`DamagePrediction.to_request(image)` creates the shared `RestorationRequest`.
Load the optional adapter with
`from src.classification import TorchDamageLocalizer` and pass
`localizer=TorchDamageLocalizer(Path("models/damage_localizer.pt"), device="cpu")`
to the classifier. Keep weights outside Git. Constructor errors propagate.
Runtime localization failures retain the predicted labels without a mask.

The reference U-Net uses two MaxPool2d(2) stages and independent sigmoid
channels. Load a strict state dict from `build_localizer()` or a checkpoint
with `model_state`. The default order is blur, noise, scratch, partial_missing,
low_contrast. A localization_classes list overrides the order. Inputs are
128 x 128 grayscale (INTER_AREA, scaled to [0, 1]). Resize probabilities with
INTER_LINEAR before thresholding at 0.35, or 0.10 for scratch and partial
missing. Checkpoint thresholds override these defaults. For non-clean predictions,
the classifier also excludes the union of both unsafe channels at the
safety threshold independently of the primary label. Direct localize()
returns only the primary mask.

`TorchDamageClassifier` accepts an optional localizer whose public boundary is:

```python
localize(image, damage_type, severity) -> bool_mask | None
```

The returned mask must be aligned with the original image. `None` means that
localization is unavailable; an empty mask means that the localizer ran but did
not find affected pixels. Without a usable mask, scratch and partial-missing
predictions conservatively exclude the whole image from matching. Other damage
types retain the safe global-restoration behavior used before localization was
connected. Clean predictions do not invoke the localizer.

### Optional confidence gate for unsafe labels

The default `unsafe_confidence=None` keeps the classifier's most probable
label. An explicit threshold enables the experimental gate before localization.
When scratch or partial missing wins below the threshold, the next most
probable non-unsafe label replaces it unless that label is clean. In that
case the original label stays, `needs_review=True` blocks matching and
the localizer is never called. This is a label decision, not a pixel
threshold. A changed label can hide actual damage, especially without the
secondary exclusions from the U-Net. Keep known exclusions in all cases.

Run with local checkpoints and the ordered prepared dataset:

```sh
python scripts/check_confidence_gate.py --classifier models/damage_classifier.pt --matcher models/logistic.json --localizer models/damage_localizer.pt
```

Omit `--localizer` to reproduce the unlocalized pipeline. The label sweep
runs before localization in either mode. Selection uses damage accuracy on
800 validation images from subjects 2, 8, 11, 13 and 22 only. Ties prefer
the baseline, then the lower numeric threshold.

| Gate | Off | 0.50 | 0.60 | 0.70 | 0.80 | 0.90 |
|---|---:|---:|---:|---:|---:|---:|
| Validation accuracy | 72.75% | 71.875% | 69.00% | 67.875% | 67.00% | 64.375% |

The released local classifier selected **off**. The table compares that
baseline with the best numeric candidate and the former 0.70 default.
The test set contains 640 synthetic and source images from subjects 7, 10,
17 and 21. Matching uses predicted labels and U-Net masks on 600 damaged
probes paired with their clean source and one different finger each.

| Gate | Test accuracy | Review | Unmatched | Genuine rejected | False accepts |
|---|---:|---:|---:|---:|---:|
| Off | 70.78% | 0 | 135 | 156/600 (26.00%) | 0/465 |
| 0.50 | 69.84% | 26 | 133 | 154/600 (25.67%) | 0/467 |
| 0.70 | 65.31% | 58 | 146 | 167/600 (27.83%) | 0/454 |

Genuine rejections include unmatched probes. False accepts use only scored
impostor pairs. The two fewer rejections at 0.50 did not determine threshold
selection. These measurements do not establish performance on new captures.
