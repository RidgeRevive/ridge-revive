# Learned restoration: blur, noise, low contrast (Person 3, restoration)

`src/restoration/learned_deblur.py` (model and restorer) and
`src/restoration/deblur_training.py` (training). PyTorch is needed only for
these two modules.

## Why

For localized blur the classical restorer changes little (mild +0.3 dB,
moderate +0.01 dB, severe unchanged). The `test` branch regrows severe blur
with an oriented Gabor filter, but those ridges are invented: on the 300
severe blur images PSNR in the damaged region drops from 10.7 to 7.7 dB and
SSIM from 0.140 to 0.023 against the clean print, and the region is not
excluded from matching.

The dataset holds the clean print of every blurred image, so a model can
learn the inverse directly.

## Model and training

- Three-level U-Net (`DeblurNet`, width 24). Input: the image and the damage
  mask; output: a residual added to the image inside the damage mask only.
  Pixels outside the mask never change.
- Training uses the train subjects only. Every epoch draws new synthetic blur
  (mild, moderate, severe; random masks) on their clean prints with
  `SyntheticDamageGenerator`, 3 per print and severity, plus random flips.
  Loss: L1 against the clean print inside the damage mask. Adam 1e-3 with a
  cosine schedule, 25 epochs.
- The epoch is chosen by validation PSNR inside the damage mask, on the
  dataset's own blurred images of the validation subjects (epoch 22). Test
  subjects were used only for the final numbers below.

```bash
python -m src.restoration.deblur_training data/prepared/manifest.csv \
  --output models/deblur.pt --epochs 25 --repeats 3 --width 24
```

About 30 minutes on a laptop CPU. The checkpoint stays local (`models/`).

## Results on the test subjects (120 blurred images)

Inside the damage mask, against the clean print:

| Severity | Damaged | Classical restorer | Learned model |
|---|---|---|---|
| mild | 12.9 dB / SSIM 0.595 | 13.2 dB / 0.642 | **23.7 dB / 0.983** |
| moderate | 10.6 dB / 0.178 | 10.6 dB / 0.183 | **15.4 dB / 0.804** |
| severe | 10.8 dB / 0.165 | unchanged | **12.1 dB / 0.489** |

Matching (logistic matcher, genuine pairs accepted out of 40, false accepts
out of 40 impostor pairs):

| Severity | Damaged | Classical restorer | Learned, `severe="skip"` | Learned, `severe="trust"` |
|---|---|---|---|---|
| mild | 40 | 40 | 40 | 40 |
| moderate | 40 | 40 | 40 | 40 |
| severe | 22 | 22 | 22 | **30** |
| false accepts | 0 | 0 | 0 | 0 |

With `severe="exclude"` the severe region leaves matching and 39 of the 40
severe probes cannot be scored.

## Blur model v2: trained to generalize (current `models/deblur.pt`)

The first blur model (now `deblur_v1.pt`) learned SOCOFing's look: on other
ridge images it pushed every print to pure black and white and added
SOCOFing's speckle texture. The ridges were in the right place, but the gray
levels were wrong. The second model was trained so that 3 of every 4 blur
samples come from `src/restoration/blur_augment.py`:

- Gaussian, motion or defocus blur with a continuous strength per severity,
  on an ellipse or on the whole image, sometimes with sensor noise;
- the print rescaled by 0.8-3.0 (ridge spacing about 3-10 px);
- random contrast (30-100%) and brightness, sometimes light smoothing.

The severity is an extra input channel. Width 32, 30 epochs, about 60
minutes on a laptop CPU:

```bash
python -m src.restoration.deblur_training data/prepared/manifest.csv \
  --output models/deblur.pt --epochs 30 --repeats 4 --width 32 \
  --varied-blur --severity-channel
```

| | Classical | Blur v1 | **Blur v2** |
|---|---|---|---|
| Test subjects, mild (PSNR / SSIM) | 13.2 / 0.642 | 23.7 / 0.983 | 21.6 / 0.966 |
| Test subjects, moderate | 10.6 / 0.183 | 15.4 / 0.804 | 13.7 / 0.686 |
| Test subjects, severe | 10.8 / 0.165 | 12.1 / 0.489 | 10.9 / 0.257 |
| 250 generic ridge images: improved / worsened / unchanged | 228 / 0 / 22 | 44 / 206 / 0 | **247 / 3 / 0** |
| Severe blur genuine matches (of 40, `severe="trust"`), false accepts | 22, 0 | 30, 0 | 26, 0 |

v2 gives up a little on the dataset's own blur and wins everywhere else: it
improves more generic images than the classical restorer and almost never
makes one worse. That makes it the safer default; v1 stays available for
SOCOFing-only experiments.

## Second model: blur, noise and low contrast together

```bash
python -m src.restoration.deblur_training data/prepared/manifest.csv \
  --output models/learned_restoration.pt --types blur noise low_contrast \
  --epochs 25 --repeats 2 --width 24
```

One model for the three types; one extra input channel per type tells it
which damage it restores (`LearnedDeblur` reads the types from the
checkpoint). About 50 minutes on a laptop CPU; epoch 24 chosen on validation.

Test subjects, inside the damage mask, PSNR (dB) / SSIM against the clean
print:

| Damage | Severity | Damaged | Classical restorer | Learned (3 types) |
|---|---|---|---|---|
| low contrast | mild | 18.5 / 0.913 | 18.7 / 0.916 | **37.0 / 0.999** |
| low contrast | moderate | 13.1 / 0.715 | 19.4 / 0.931 | **35.2 / 0.998** |
| low contrast | severe | 10.2 / 0.488 | 25.2 / 0.981 | **34.0 / 0.997** |
| noise | mild | 31.1 / 0.993 | 31.4 / 0.994 | 30.9 / 0.994 |
| noise | moderate | 24.4 / 0.951 | 24.9 / 0.957 | **25.0 / 0.977** |
| noise | severe | 19.8 / 0.850 | 20.1 / 0.859 | **21.0 / 0.921** |
| blur | mild | 12.9 / 0.595 | 13.2 / 0.642 | 20.5 / 0.955 |
| blur | moderate | 10.6 / 0.178 | 10.6 / 0.183 | 13.1 / 0.621 |

Matching (logistic, genuine pairs accepted out of 120 per type, no false
accepts anywhere): blur 102, noise 120, low contrast 120, the same as the
classical restorer. Matching is already at its ceiling for these probes, so
the gain is in fidelity, not in match decisions.

**Recommended use:** blur with the blur-only model (`models/deblur.pt`; the
shared model is weaker on blur: SSIM 0.955 / 0.621 against 0.983 / 0.804),
noise and low contrast with `models/learned_restoration.pt`.

Synthetic low contrast is a simple intensity change, which a network can
undo almost exactly; real faint prints are harder. Noise gains are small:
the dataset's mild noise is close to the speckle SOCOFing prints already
carry.

## Severe blur is a team decision

Severe blur removes most of the ridge pattern; the model recovers about half
of it (SSIM 0.49) and the rest is an estimate. `LearnedDeblur(weights,
severe=...)`:

- `"skip"` (default): left unchanged and matched, as today.
- `"exclude"`: left out of matching; the contract keeps the original pixels.
- `"trust"`: model output written and matched (+8 genuine matches above, no
  false accepts in 40 impostor pairs, a small sample).

README rule 3 says not to synthesize ridges. `"trust"` should only be the
default if the team agrees that this output counts as restored evidence.

## Limits

- The model learned the dataset's synthetic Gaussian blur. Real motion or
  defocus blur with sensor noise is harder; check on real blurred prints
  before relying on it.
- Written pixels within 24 px (the receptive field) of an exclusion are
  marked excluded (README rule 3); excluded pixels are never read.
- **Out of distribution:** blur v1 worsened most generic ridge images; blur
  v2 fixes this for blur (247 improved, 3 worse of 250). The noise / low
  contrast model was trained without that variety and has not been checked
  out of distribution.

## Using it in the application (opt-in)

`AdaptiveRestorer` uses the learned models only when the environment variable
`RIDGEREVIVE_LEARNED_RESTORATION=1` is set. It then loads `models/deblur.pt`
and `models/learned_restoration.pt` if they exist; the first one that
supports the request's damage type restores it. Severe blur follows
`RIDGEREVIVE_SEVERE_BLUR` (`skip` by default: the classical path handles
it). Without the variable, without PyTorch or without the files, nothing
changes. With the variable set, the classical-behaviour tests in
`tests/test_adaptive_restoration.py` no longer apply to blur, noise and low
contrast, so run the test suite without it.

```bash
RIDGEREVIVE_LEARNED_RESTORATION=1 python -m src.app
```

The app's method text still names the classical policy; it does not yet say
that a learned model was used.
