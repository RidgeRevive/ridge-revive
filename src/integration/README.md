# Integration core

This package orchestrates the existing shared contracts, Person 2's
`TorchDamageClassifier`, `AdaptiveRestorer`, quality comparison, and optional
heatmaps. It contains no widgets, model, matcher, automatic export, or new
processing algorithms: classification, restoration policy selection and
matching stay in their owners' modules.

## Automatic classification

```python
from src.integration import (
    ClassificationSource, DamageClassifierService, IntegrationPipeline, request_from_prediction,
)

service = DamageClassifierService()          # models/damage_classifier.pt, CPU
outcome = service.classify(image)            # loads the model once, lazily
if outcome.available:
    request = request_from_prediction(image, outcome.prediction,
                                      verification_exclusion=user_exclusion_mask)
    result = IntegrationPipeline().run(
        request, classification_source=ClassificationSource.AUTOMATIC,
        prediction=outcome.prediction, matching=True)
else:
    show(outcome.status.message)             # no placeholder labels are produced
```

- `DamageClassifierService.preflight()` checks the checkpoint file and the
  PyTorch install without importing PyTorch or reading weights. `classify()`
  returns a `ClassificationOutcome(status, reason, prediction, detail)`; reasons
  are `ready`, `model_missing`, `torch_missing`, `model_invalid`,
  `inference_failed` and `invalid_output`. The prediction is None unless the
  status is AVAILABLE. Messages name exception types only, never paths.
- The optional localizer checkpoint `models/damage_localizer.pt` is loaded as
  `TorchDamageLocalizer(path, device="cpu")` from `src.classification` and
  passed as `TorchDamageClassifier(..., localizer=...)`. It is attached only
  when the file exists, the class is available and loads, and the classifier
  accepts `localizer=`; otherwise the classifier loads alone and predictions
  stay unlocalized. A broken localizer never blocks classification.
  `service.localizer_state` reports `connected`, `missing`, `unsupported`,
  `failed` or `not_loaded`. Localized masks arrive through the prediction's
  `damage_mask`/`exclusion_mask` and are not re-thresholded here.
  Checkpoints stay local (`/models/*` and `*.pt` are git-ignored).
- A prediction with `needs_review=True` (Person 2's confidence gate) keeps the
  whole image excluded; an automatic run reports matching as blocked until the
  user reviews it, and the app shows a "Needs review" warning. Labels chosen
  in Manual Selection run as a normal manual request.
- The model is constructed on first use and cached; a load failure is cached
  too (`reload()` retries). Calls are serialized with a lock, so one service
  can be shared by sequential workers. Construct it on the GUI thread and call
  `classify` from a worker.
- `request_from_prediction` keeps the prediction's labels and `damage_mask`
  unchanged and uses the union of the prediction's exclusions and the user's
  verification exclusions. The baseline CNN has no localization head; its
  all-False exclusions for global damage are not treated as verification, so
  an unverified image stays fully excluded. Unlocalized scratch/partial-missing
  predictions exclude the whole image and block matching.
- `describe_restoration(request)` asks Person 3's `select_strategy` which
  policy applies and returns a `RestorationPlan(method, parameters, edits_pixels)`.
- `render_damage_heatmap(image, damage_mask, exclusion_mask)` calls Person 5's
  expected `src.visualization.damage_heatmap.damage_heatmap` when it exists and
  a localized damage mask is available; otherwise it returns UNAVAILABLE with a
  reason. Quality heatmaps are never substituted for damage detection.

## Public use

```python
from pathlib import Path
import numpy as np

from src.common.contracts import DamageType, Severity
from src.integration import (
    Availability, HeatmapOptions, IntegrationPipeline, create_request,
    load_grayscale, save_png,
)


def analyze(source: Path, exclusion_mask: np.ndarray):
    # The caller supplies verified masks and explicitly selected labels.
    image = load_grayscale(source)
    request = create_request(
        image, DamageType.NOISE, Severity.MILD,
        exclusion_mask=exclusion_mask,
    )
    return IntegrationPipeline().run(request, heatmaps=HeatmapOptions())


# result = analyze(source_path, verified_exclusion_mask)
# if result.quality_status.state == Availability.AVAILABLE:
#     display_score(result.quality.after.score)
# Export is a separate, explicit operation with a new destination:
# save_png(output_path, result.restoration.restored)
```

`exclusion_mask` is an aligned boolean array: True means unverified or unusable.
It is mandatory. If verification is unavailable everywhere, supply all True.
`damage_mask=None` means unknown localization, not a verified all-clear region.
Shared contracts automatically block unknown/empty scratch and partial-missing
localization. `create_request` requires existing `DamageType`/`Severity` members;
it does not infer labels or confidence values. Use
`classification_source=ClassificationSource.EXTERNAL` for externally supplied
labels; this records provenance without invoking or claiming an AI classifier.

## Outcomes and failures

`IntegrationResult.restoration` is the original returned `RestorationResult`,
whose `request` must be the exact input object. Shared snapshots, prior exclusions,
excluded pixel values, clean preservation, and explicit damage write boundaries
are checked before analysis. Derived masks and heatmap arrays are immutable.

Stage statuses distinguish AVAILABLE, UNAVAILABLE, and NOT_REQUESTED.
`automatic_classification_status` is AVAILABLE only for AUTOMATIC provenance
with the exact prediction the request was built from (labels, damage mask and
exclusions are checked); a MANUAL request with a prediction records a user
override. `matching_status` is UNAVAILABLE ("not requested") unless the caller
passes `matching=True`; it then reports readiness, or why matching is blocked
(no verified pixels, or unlocalized scratch/missing damage). `localization_status`
reports whether `damage_mask` localizes the damage. No score is invented: an unscored `Comparison` retains its None scores; a genuine 0.0 remains
available. All-unverified results have no eligibility mask, quality comparison,
or heatmaps. Small verified regions can have an unscored Comparison and NaN
heatmaps; their statuses explain the unavailable scores.
When the complete quality footprint cannot fit, the pipeline skips the metric
backend and returns shared `Comparison`/`QualityReport` objects with coverage and
None scores. It does not rely on a backend exception to discover missing support.
Reference PSNR/SSIM values are always None because this API accepts no reference
image; unexpected reference values from a dependency are rejected.

Unexpected dependency errors raise `IntegrationError` with the failing `stage`,
FAILED `status`, and a chained original exception. Display `error.status.message`;
do not automatically log the chained exception or image arrays. Invalid caller
inputs raise TypeError/ValueError before restoration. Result representations omit
array-bearing fields, but explicitly accessing an image's repr can still expose
pixels. No data is logged by this package.

## Two coverage values

`eligibility_mask` is exactly the inverse of the final restoration exclusions;
`coverage` is its image fraction. These describe matching eligibility, without
claiming a matcher exists. A future matcher must additionally restrict its own
detector/descriptor footprints as specified in the repository README.

`analysis_mask` is a conservative subset used unchanged for both before/after
quality measurements and both heatmaps. `analysis_coverage` is its image fraction,
and both QualityReports report this coverage. Both masks preserve the full image
shape and coordinates; no image is cropped, zero-filled, or otherwise sanitized.

At base commit `8c88d8b`, Person 5 declares clarity radius 7, while its float64
automatic Gaussian kernel at sigma 2 reads radius 8 plus Sobel radius 1. An
excluded-intensity regression exposed leakage through the two-pixel difference.
Integration applies the existing `footprint_mask(eligibility_mask, 2)` before
calling Person 5, so its internal radius-7 footprint has full radius-9 clearance.
This also conservatively reduces contrast/sharpness coverage and image borders.
Review this compensation if the underlying metric implementation changes; the
strict invariance regressions must continue to pass. No team-owned file is patched.
The extra erosion is sufficient for all current paths: contrast has radius 0,
sharpness and noise radius 1, and clarity radius 9 in the original image.
It is intentionally conservative for contrast and sharpness, including sharpness
heatmaps. Analysis coverage is the analysis-mask fraction, not the fraction of
centers left after each metric's additional footprint erosion. Heatmap coverage
reports that latter fraction per block and is checked against the actual mask.

## Image I/O

`load_grayscale(path)` uses byte-based Unicode-safe decoding and ignores EXIF
orientation, preserving stored dimensions and coordinates. It returns a nonempty
2D uint8 array and rejects missing, empty, corrupt, or invalid image data.

`save_png(path, image)` validates the image and PNG encoder result, exclusively
creates a `.png` destination, and refuses every existing path. It creates no
directories and never overwrites inputs or their existing aliases. Failed writes
attempt to remove only the newly created output, with file identity checks to
preserve replacements; cleanup failures are attached to the raised exception.
If output identity lookup itself fails, an empty output may remain: the exception
explicitly reports that possibility. It is unsafe to unlink an unverified name.

Importing integration does not import Matplotlib or GUI packages. Visualization
is imported only when heatmaps are requested. Heatmaps return block scores,
coverage, and RGB uint8 overlays on one common scale, retaining NaN for unscored
blocks. No figures, GUI windows, or biometric files are created by the pipeline.

## Person 5 technical finding

At the verified base, `src/quality/metrics.py:87-88` declares clarity radius 7.
Lines 97-101 convert to float64, apply radius-1 Sobel, and use automatic
`GaussianBlur(..., (0, 0), 2.0)`. A 65x65 float64 impulse demonstrates a nonzero
Gaussian radius of 8; perturbing one pixel changes `coherence_map` at distance 9.
`ridge_clarity` at lines 114-116 and `src/visualization/heatmap.py:25-27` erode by
only 7. `score.assess`/`compare` inherit the clarity leakage.

Reproduce with synthetic data only:

```python
import cv2
import numpy as np
from src.quality.metrics import footprint_mask, ridge_clarity

y, x = np.mgrid[:64, :80]
image = ((3*x + 5*y + 60*((x//8 + y//8) % 2)) % 256).astype(np.uint8)
eligible = x < 40
altered = image.copy()
altered[~eligible] = 255 - altered[~eligible]
print(ridge_clarity(image, eligible), ridge_clarity(altered, eligible))
# 0.35535601821512264 versus 0.355367299939321 on the audited environment.
safe = footprint_mask(eligible, 2)
assert ridge_clarity(image, safe) == ridge_clarity(altered, safe)
```

Impact: unverified intensities can influence supposedly verified clarity scores,
overall scores, and heatmap blocks when calling Person 5 directly. Recommended
upstream correction: make the 17x17 Gaussian support explicit and derive the
clarity radius as 8+1=9 from that kernel, then add excluded-intensity, corner,
disconnected-mask, and minimum-image-size regressions. Review this integration
guard when that correction lands so it does not unnecessarily add two more pixels.
No Person 5 implementation is modified here.

## UI handoff

The package exports these call signatures (shared types remain in
`src.common.contracts`):

```python
load_grayscale(path: str | Path) -> Gray
save_png(path: str | Path, image: Gray) -> Path
create_request(image: Gray, damage_type: DamageType, severity: Severity,
               *, exclusion_mask: Mask, damage_mask: Mask | None = None) -> RestorationRequest
IntegrationPipeline(restorer: Restorer | None = None)
IntegrationPipeline.run(request: RestorationRequest,
                        *, classification_source: ClassificationSource = ClassificationSource.MANUAL,
                        heatmaps: HeatmapOptions | None = None,
                        prediction: DamagePrediction | None = None,
                        matching: bool = False) -> IntegrationResult
DamageClassifierService(model_path=DEFAULT_CLASSIFIER_PATH, *, device="cpu", factory=None)
request_from_prediction(image: Gray, prediction: DamagePrediction,
                        *, verification_exclusion: Mask) -> RestorationRequest
HeatmapOptions(block_size: int = 16, metric: Literal["clarity", "sharpness"] = "clarity",
               min_coverage: float = 0.5, alpha: float = 0.45)
StageStatus(state: Availability, message: str | None = None)
IntegrationError(stage: str, message: str)
```

`Availability` members are AVAILABLE, UNAVAILABLE, NOT_REQUESTED, FAILED, with
matching lowercase string values. `ClassificationSource` is MANUAL, EXTERNAL or AUTOMATIC.

| IntegrationResult field | Type |
| --- | --- |
| restoration | RestorationResult |
| eligibility_mask, analysis_mask | Mask or None; immutable bool (H, W) |
| coverage, analysis_coverage | float in [0, 1] |
| quality | Comparison or None |
| heatmaps | HeatmapResult or None |
| eligibility_status, quality_status, heatmap_status | StageStatus |
| automatic_classification_status, matching_status | StageStatus |
| classification_source | ClassificationSource |
| warnings | tuple[str, ...] |
| localization_status | StageStatus |
| prediction | DamagePrediction or None |

`Comparison` contains `before`/`after: QualityReport` and four optional float
fields: `psnr_before`, `psnr_after`, `ssim_before`, `ssim_after`. Its `score_delta`
property returns float or None. `QualityReport` contains `coverage: float` and
`sharpness`, `contrast`, `noise_sigma`, `ridge_clarity`, `score: float | None`;
its `scored` property is bool. The 0-100 score is a heuristic, not a matching
confidence, probability, or classifier output.

`HeatmapResult` contains immutable float64 block-grid arrays `before_scores`,
`after_scores`, `before_coverage`, `after_coverage`, immutable RGB uint8 (H, W, 3)
arrays `before_overlay`/`after_overlay`, `block_size: int`,
`metric: Literal["clarity", "sharpness"]`, and `vmin`/`vmax: float`.
Block-grid dimensions are ceil(H/block_size) by ceil(W/block_size); NaN means
unscored, never zero. Partially covered blocks summarize only supported pixels;
their rectangular color overlay is not a claim that every pixel is verified.
The UI should draw exclusion masks separately, for example as hatching.

I/O errors retain FileNotFoundError, FileExistsError, PermissionError and other
OSError types. Invalid images, masks, labels or options raise TypeError/ValueError.
Unexpected run-time stage failures raise IntegrationError; `.stage` identifies
restoration, eligibility, quality or heatmap, and `.status.state` is FAILED.
Default pipeline construction also requires the existing restoration dependencies;
import/initialization exceptions can propagate before `run` begins.

Use a QObject worker in a QThread (or a QRunnable) and construct its pipeline in
the worker. Send immutable requests and emit result/error objects through queued
signals. Only the main thread may touch widgets. Keep a job token and discard
stale results when a different image is selected. There is no mid-stage cancellation
API; avoid forcibly terminating a worker inside NumPy/OpenCV. Injected restorers
are not assumed thread-safe: avoid sharing one instance across workers.

Manual input should select actual DamageType/Severity enum members, present labels
as manual, and require explicit verification/exclusion input. Start unknown image
verification with an all-True exclusion mask; changing a label never clears it.
Keep classifier/matcher controls visibly unavailable when their adapters or models are missing.
Display verified eligibility coverage and conservative analysis coverage under
separate labels. Retain array ownership or copy when creating display images.
Bound image sizes and block controls in the UI: the core does not impose file-size
or memory budgets, and the existing overlay implementation expands whole blocks.
In particular, do not expose arbitrarily large block sizes.

The frozen result models are output containers, not validators for callers to
construct arbitrary results. Pipeline-produced masks/heatmap arrays and shared
request/result snapshots are read-only. Quality types are forward annotations to
keep imports light; runtime annotation introspection needs the Comparison namespace.
