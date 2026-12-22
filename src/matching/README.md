# Fingerprint matching

Run commands from the repository root with Python 3.11. Install the project
dependencies first. Training, model studies and the full test suite also need
the matching training requirements.

```sh
python -m pip install -r requirements.txt -r src/matching/requirements-training.txt
python -m unittest discover -s tests
```

## Application integration

Supply two RestorationResult objects from the shared restoration pipeline.
Use an independent reference acquisition. The caller must verify provenance.
The comparison uses the original reference and its own eligibility mask.
Both probe versions use the same matching_mask() and require full verified
filter and descriptor support. Never fill excluded pixels to bypass masking.

```python
from pathlib import Path
from src.matching import MLMatcher, compare_matching

model = MLMatcher.load(Path("models/logistic.json"))
report = compare_matching(probe_result, reference_result, matcher=model)
for stage in (report.before, report.after):
    decision = model.accepts(stage.match)
    if decision is None:
        print(stage.match.skip_reason)
    else:
        print(stage.match.similarity, decision)
```

Scores range from 0 to 100. A score equal to the stored threshold passes.
A skipped comparison has no score or decision. Models without a threshold
support scoring only. Omit matcher for classical scoring. Use report.similarity_delta
only when both scores exist. Pair indices refer to descriptor-bearing minutiae.

## Reproducing the local model

Keep weights, biometric data and reports local. The following command replaces
models/logistic.json and results/prepared/final.csv. It requires the original
ordered data/prepared/manifest.csv and corresponding images and masks from
the seed 42 synthetic generator.

```sh
python -m src.matching.final_evaluation
```

The protocol verifies generation in manifest order, splits by subject and
pairs each damaged probe with its clean source and one other finger (seed 123).
Only pairs scored at both stages enter the paired metrics. Training uses
before features only. The operating thresholds were selected on training
scores and checked on validation. Revalidate them for any new dataset.
Empty scored cohorts have undefined accuracy. Report exclusions alongside rates.
Synthetic variants share their source image, so results do not measure
generalization to independent acquisitions.

Run development experiments with python -m src.matching.experiments.model_study
or substitute radius_study, trace_study or threshold_study. The exploratory
benchmark uses separate training sampling and selects thresholds on validation.
Use final_evaluation for the frozen test results.

### Minutiae visualization

Call `src.matching.minutiae_view.render_minutiae(probe, reference, matcher)`
with two independent RestorationResult objects. It returns an RGB uint8 array
for display only. Omit matcher for classical scoring or pass a fitted MLMatcher.
Both scores use the same geometric correspondences. A ring indicates a paired
point, not an identity decision. Lines show at most eight pairs for clarity.
Gray areas are excluded on the final canvas, including any overlapping links.
Skipped comparisons display their reason instead of a zero score.

For a controlled local demonstration with the ordered prepared manifest,
run from the repository root with a new output filename.

```sh
python -m src.matching.minutiae_view 000001-10__M_Left_little_finger__low_contrast__severe.png demo.png
```

Use a different output filename and append `--model models/logistic.json`
for learned scoring. The demo uses dataset masks and the clean source of the
synthetic sample. It does not measure performance on independent captures.
Keep exported fingerprint images local and out of version control.

### Matching improvement dashboard

From the repository root, with the ordered prepared dataset and saved logistic
model installed, choose a new local output path and open the HTML in a browser.

```sh
python -m src.matching.dashboard ~/Desktop/ridge-matching.html
```

The offline report replays the test split with verified masks and fixed
thresholds. It never retrains the model. Expand the scored count to inspect
skipped trials. A newly accepted different finger is a new error. A newly
accepted genuine pair is a correction. Neither count includes skipped trials.

To summarize existing labeled MatchingComparison objects for another UI, use
`summarize(((same, c.before.match, c.after.match) for same, c in comparisons), threshold=t)`
from `src.matching.dashboard`. Supply boolean same-finger labels and the exact
threshold for that matcher. Never infer a label from a score.

### Quality and matching changes

Run from the project root with the prepared manifest, saved logistic model and
a new output directory. No training or threshold selection takes place.

```sh
python -m src.matching.quality_relationship ~/Desktop/ridge-quality-report
```

The PNG plots after-minus-before changes. trials.csv records scores, skip
reasons and a trial number shared across models and reference types.
summary.csv separates same and different fingers, overall and by damage.
Each model uses its own jointly scored trials. The quality score covers all
verified probe pixels on the same matching mask at both stages. Each reference
has its own verified extraction. No excluded pixels are filled for matching.
Counts use unrounded changes including exact ties. Blank Pearson values mean
insufficient variation or data. A higher different-finger similarity is not
a gain. Trials reuse clean sources and synthetic variants, so correlations
are descriptive and should not be interpreted as independent causal effects.

### Damage type and severity performance

With the same ordered manifest and saved model, choose a new directory.

```sh
python -m src.matching.damage_performance ~/Desktop/ridge-damage-report
```

The matching analysis reuses verified test extractions and fixed thresholds.
performance.png shows genuine false rejection rates and combined pair coverage.
performance.csv includes each model, damage and severity combination plus
pooled totals marked all. Filter to one aggregation level before summing counts.
Rates are fractions. Empty rates lack a denominator. Mean score changes are
after minus before in points. Quality availability does not gate matching.
A missing match at either stage excludes the pair from both stages. Low coverage
can make even a zero observed error rate unrepresentative of all attempts.
