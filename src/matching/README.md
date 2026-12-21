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
