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

### Confidence gate for unsafe labels

Without a usable localizer mask, a scratch or partial-missing prediction
excludes the whole image, so `TorchDamageClassifier` only reports such a
label automatically when its softmax probability is at least
`unsafe_confidence` (default `0.7`). The gate runs before localization. Below
that, `choose_damage` applies a fallback:

* the most probable *damage* label among blur, noise and low contrast is
  reported instead;
* a low-confidence prediction is never turned into `clean`: if `clean` would
  be the most probable remaining label, the unsafe label is kept (the whole
  image stays excluded) and `needs_review` is set on the `DamagePrediction`,
  so a person decides. `needs_review` always blocks matching, and the
  localizer is not called for such a prediction.

Pass `unsafe_confidence=None` for the plain argmax.

**How the threshold was chosen.** Only the validation subjects (2, 8, 11,
13, 22; seed-42 split) were used: the candidates 0.5, 0.6, 0.7, 0.8 and 0.9
were swept and the value with the highest validation damage accuracy was kept
(0.6312, 0.6388, **0.6538**, 0.6388, 0.6112). The test subjects (7, 10, 17,
21) were only used afterwards to report the result.
`scripts/check_confidence_gate.py` repeats the selection and all numbers
below with the real checkpoint.

Results on the test subjects without a localizer (600 damaged probes; end to
end means prediction -> unlocalized request -> AdaptiveRestorer -> logistic
matcher, Person 4's protocol):

| Rule | Damage accuracy | Probes that cannot be matched | Genuine rejection (incl. unmatched) | False accepts |
|---|---|---|---|---|
| Plain argmax | 64.8% | 338 / 600 | 60.2% | 0 / 262 |
| Gate at 0.7 | 66.4% | 221 / 600 | 40.8% | 0 / 379 |
| Dataset masks (user-painted, upper bound) | - | 89 / 600 | 18.0% | 0 |

On these subjects the gate changed 136 test (215 validation) predictions, all
to a damage label: no prediction fell back towards clean and none needed
review. Undamaged images wrongly excluded drop from 36% to 15%. The cost is
that more real scratch or partial-missing images go unflagged (10% to 32%);
none of them caused a false accept. Most remaining unmatched probes are real
scratch and partial-missing images, which the gate keeps excluded:
localization (or a user-painted mask in the app's mask editor) is the
remaining fix.

Re-run `scripts/check_confidence_gate.py` once a real localizer is connected:
with localized masks an unsafe label costs only its own region, so a lower
threshold may then be preferable.
