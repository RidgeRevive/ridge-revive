# Feature extraction and matching results (Person 4)

Modules: `src/features` (binarization, skeletonization, ridge detection,
minutiae, descriptors) and `src/matching` (classical and logistic-regression
matchers, evaluation, analyses). Usage and the mask rules are in
`src/matching/README.md`.

## Pipeline

1. **Binarization** inside the verified area (`matching_mask()`); excluded
   pixels are never filled.
2. **Skeletonization** to one-pixel ridges.
3. **Ridge detection** keeps ridge pixels with full support.
4. **Minutiae**: ridge endings and bifurcations on the skeleton, only where the
   whole detector footprint is verified and inside the image.
5. **Descriptor** per minutia; a descriptor whose support crosses excluded
   pixels is rejected.
6. **Matching**: geometric alignment and minutia pairing, then a similarity
   score (0-100). Two scorers are available:
   - the classical score;
   - a logistic-regression model on pair features (`models/logistic.json`),
     trained on the training subjects' before-restoration features only.

## Protocol

- Subject split as in classification (seed 42). The test subjects are 7, 10,
  17 and 21.
- Every damaged probe is compared with its clean source (genuine pair) and one
  other finger (impostor pair, seed 123).
- Operating thresholds were chosen on training scores and checked on
  validation (classical 4.51, logistic 62.70). A score equal to the threshold
  is a match.
- Before = damaged input, after = adaptive restoration with the dataset labels
  and masks. Only pairs that can be scored at both stages enter the paired
  metrics.

Reproduce, from the repository root (models and results stay local):

```sh
python -m pip install -r requirements.txt -r src/matching/requirements-training.txt
python -m src.matching.final_evaluation        # results/prepared/final.csv
python -m src.matching.summary --model models/logistic.json
python -m src.matching.damage_performance results/damage_performance
```

## Results on the test subjects

1200 attempts (600 genuine, 600 impostor). 178 attempts are excluded because
a stage has no verified matching area, which leaves 511 genuine and 511
impostor pairs.

| Matcher | Stage | False rejects | FRR | False accepts | FAR | EER | AUC | Accuracy |
|---|---|---|---|---|---|---|---|---|
| Classical | before | 24 | 4.70% | 0 | 0% | 4.32% | 0.977 | 97.7% |
| Classical | after | 20 | 3.91% | 0 | 0% | 3.61% | 0.981 | 98.0% |
| Logistic | before | 23 | 4.50% | 0 | 0% | 4.32% | 0.977 | 97.8% |
| Logistic | after | 19 | 3.72% | 0 | 0% | 3.61% | 0.981 | 98.1% |

FRR by damage type (logistic, genuine pairs, before → after):

| Damage | Scored attempts | FRR |
|---|---|---|
| blur | 234/240 | 12.8% → 12.8% |
| noise | 240/240 | 0.0% → 0.0% |
| low contrast | 234/240 | 6.8% → 3.4% |
| scratch | 214/240 | 0.0% → 0.0% |
| partial missing | 100/240 | 0.0% → 0.0% |

The gain comes from low contrast. Blur stays the hardest type: severe blur is
not changed by the restorer.

### Similarity and minutiae (genuine pairs, `python -m src.matching.summary`)

Means over the 511 genuine probes scored at both stages. Minutiae counts do
not depend on the matcher.

| Damage | Scored | Classical similarity | Logistic similarity | Detected minutiae | Matched minutiae |
|---|---|---|---|---|---|
| all | 511/600 | 53.7 → 55.5 | 95.5 → 96.3 | 102.4 → 103.5 | 50.1 → 51.9 |
| blur | 117/120 | 37.1 → 37.4 | 87.1 → 87.1 | 87.1 → 87.2 | 34.0 → 34.2 |
| noise | 120/120 | 73.8 → 73.9 | 100.0 → 100.0 | 132.1 → 131.9 | 74.5 → 74.4 |
| low contrast | 117/120 | 66.9 → 74.8 | 93.1 → 96.5 | 120.8 → 125.8 | 67.9 → 75.6 |
| scratch | 107/120 | 48.3 → 48.3 | 100.0 → 100.0 | 83.6 → 83.6 | 36.8 → 36.8 |
| partial missing | 50/120 | 24.5 → 24.5 | 100.0 → 100.0 | 64.1 → 64.1 | 16.2 → 16.2 |

## Limitations

- The damage is synthetic and every probe shares its source image with the
  genuine reference, so these rates do not measure generalization to separate
  acquisitions.
- Scratch and partial-missing regions are excluded from matching by contract.
  The restorer does not change them, so before and after are identical, and
  many partial-missing probes (70 of 120) have no verified area left to score.
- Logistic similarity is close to 0 or 100, so a decision change is a jump,
  not a gradual increase.
- The results use the dataset's labels and masks. The fully automatic mode
  (classifier + localizer) has its own evaluation in
  `scripts/check_confidence_gate.py`.
