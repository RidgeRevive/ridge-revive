# Quality assessment and visualization (Person 5)

Modules: `src/quality` (metrics, score, calibration) and `src/visualization`
(quality heatmaps, damage heatmap, experiments, presentation figures).

## Mask rules

- Every metric takes the verified area (`RestorationResult.matching_mask()`,
  True = may be scored). A metric that reads a neighbourhood counts only
  pixels whose whole window is verified and inside the image: sharpness
  radius 1, ridge clarity and noise radius 7 (`CLARITY_RADIUS`), SSIM radius 3.
- Before and after are always scored on the same verified area. In the A/B/C
  experiment every method is scored on the pixels that no method excluded.
- With no verified pixels, or none left after the window erosion, no score is
  produced: `QualityReport.scored` is False and only the coverage is reported.
- `tests/test_quality_leakage.py` fills excluded pixels with random values and
  checks that every metric, the score, the comparison and the heatmap blocks
  stay exactly the same.

The structure-tensor blur in `metrics.py` uses an explicit 13 x 13 window
(3 sigma). With OpenCV's automatic window, float images got a 17 x 17 window
(radius 8, 9 with the Sobel step), so pixels just outside the declared
footprint leaked into clarity and noise. The score constants were recalibrated
after this fix (held-out Spearman with SSIM 0.34).

## Two different heatmaps

| | Quality heatmap (`heatmap.py`) | Damage heatmap (`damage_heatmap.py`) |
|---|---|---|
| Shows | ridge clarity or sharpness per block | where the localizer marked damage, and how dense it is |
| Input | the image and the verified area | the damage mask and the exclusion mask |
| Colors | red (poor) to green (clear), gray = too few verified pixels | yellow (sparse) to dark red (dense), cyan outline = excluded from matching |
| Is it damage detection? | No | Yes, from the AI localization mask |

A block can be red on the quality map because the print is naturally faint,
and small localized damage can leave a block green. Before/after quality
heatmaps always share one color scale and one verified area.

## Experiments

```bash
python -m src.visualization.experiments --data data/prepared --out results/experiments --workers 2
python -m src.matching.quality_relationship results/quality_relationship   # Person 4
python -m src.visualization.presentation --raw results/experiments/raw.csv \
  --trials results/quality_relationship/trials.csv --data data/prepared --out results/presentation
```

`raw.csv` has, per image and method, the quality score on the shared verified
area (`score`), the same score and its four metrics inside the damaged pixels
(`score_damage`, `ridge_clarity_damage`, ...), and PSNR/SSIM against the
clean source inside the damaged pixels. The presentation step writes five
figures and `quality_improvement.csv` (after minus before, paired per image,
with 95% confidence intervals).

## Results (all 4500 damaged images, after = adaptive restoration)

Mean change after minus before, inside the damaged pixels:

| Damage | Severity | Quality score | PSNR (dB) | SSIM |
|---|---|---|---|---|
| blur | mild / moderate / severe | +3.7 / +1.6 / 0.0 | +0.31 / +0.01 / 0.00 | +0.052 / +0.003 / 0.000 |
| noise | mild / moderate / severe | -0.1 / +0.1 / +0.5 | +0.28 / +0.48 / +0.38 | +0.001 / +0.006 / +0.010 |
| low contrast | mild / moderate / severe | +0.2 / +4.8 / +5.9 | +0.10 / +0.92 / +0.31 | +0.000 / +0.056 / +0.044 |

- Severe blur is left unchanged by the restorer, so nothing changes.
- Low-contrast restoration raises contrast and SSIM but lowers ridge clarity
  in the damaged region (-0.05 moderate, -0.09 severe).
- Scratch and partial missing are excluded from matching by contract. No
  damaged pixel is left to score, so they have no damage-region score.
  Their verified coverage is 96% and 72% on average.

The link between quality improvement and matching improvement is weak on the
test subjects (genuine pairs, Person 4's trials): Pearson r = -0.07
(classical) and +0.15 (logistic). 4 of 511 scored probes change from no match
to match, all of them low contrast, and none change the other way. Quality
change is therefore not a reliable predictor of a matching gain.
