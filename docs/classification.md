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

## Training the U-Net localizer

Install the training dependencies above. From the repository root, use the
single-damage manifest produced by the preparation step and a fresh local path.

```sh
python -m src.classification.localizer_training data/prepared/manifest.csv models/damage_localizer_run1.pt --device cpu --epochs 12 --batch-size 32 --seed 42
```

The command creates a checkpoint and a sibling
`models/damage_localizer_run1.metrics.json`. It refuses to overwrite either.
Keep both local. Load the candidate with
`TorchDamageLocalizer(Path("models/damage_localizer_run1.pt"), device="cpu")`
and pass that object as the classifier's `localizer` argument.

Use only the prepared single-damage format. Explicit clean examples have no
mask files. Every damaged image requires a nonempty aligned damage mask.
Scratch and partial missing require identical exclusion annotations. Extra
untyped exclusions are rejected because their class cannot be inferred.
Training uses the intact grayscale input and five independent binary targets.
Any positive area survives target resizing to 128 by 128. This conversion
applies only to training labels. Inference still maps probabilities to the
original coordinates and combines unsafe regions before matching.

The subject split is 70/15/15 (3360/800/640 for the prepared data, seed 42).
Adam starts at 0.001 with binary cross-entropy plus soft Dice loss. Validation
macro Dice at 0.5 selects the best epoch. A plateau reduces the learning rate
and four epochs without improvement stop training. The selected weights are
evaluated once on the test split at the existing deployment thresholds
(0.35 general, 0.10 scratch and partial missing). The report pools pixels per
class at 128 by 128. Undefined metrics are null. Compare runs with identical
splits, resolution and thresholds.

This is a reconstructed training recipe. The original handoff did not specify
all optimizer, loss and resizing choices. Re-evaluate new weights before
replacing the supplied model. Historical checkpoint scores apply only to
that checkpoint.

For an exact 12-epoch budget add `--no-early-stopping`. The checkpoint still
uses the highest validation macro Dice. Use `--device mps` on supported Macs.
The training report uses area-preserving binary targets. To compare with
the original handoff's primary Dice, independently resize reference masks
with INTER_NEAREST to 128 by 128 and use 0.35 for every channel. For the
application comparison resize sigmoid outputs to the original dimensions
with INTER_LINEAR and score against untouched annotations at deployment
thresholds. Keep these protocols separate.

### Optional class-specific localization cutoffs

A local checkpoint may include a `localization_thresholds` dictionary keyed
by channel name. Missing entries use the original scalar defaults. Scratch
and partial missing cutoffs must never exceed the checkpoint's
`unsafe_exclusion_threshold`. Each unsafe channel uses its own cutoff for
both primary localization and secondary exclusion, regardless of the primary
damage label. Known external exclusions must still be unioned before restoration.

The run1 matching experiment used a single sequential validation sweep over
low contrast, blur, noise, scratch and partial missing. Starting at 0.35 for
ordinary channels and 0.10 for unsafe ones, try 0.15, 0.25, 0.45, 0.55, 0.65,
0.75 and 0.85 for ordinary channels and 0.075 and 0.05 for unsafe channels.
Keep the incumbent on ties. Prioritize genuine accepts, then fewer false
rejects and false accepts, without increasing false accepts or reducing
coverage below baseline. Use a fixed classifier, logistic matcher and seeded
reference pairs. This selects a matching candidate on validation only.
It does not establish improved segmentation Dice or generalization.
