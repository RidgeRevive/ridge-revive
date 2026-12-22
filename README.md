# ridge-revive
An AI-powered fingerprint damage detection and adaptive restoration system integrating classical digital image processing, machine learning, quality assessment, and fingerprint matching.

## Phase 1 · Shared contracts

Use Python 3.11 from the repository root. Install with
`python -m pip install -r requirements.txt`. Run contract tests with
`python -m unittest discover -s tests -v` (only NumPy is required for these).
Use headless OpenCV for processing and PySide6 for windows. Training dependencies
will be managed separately. Keep datasets and weights local in data/ and models/.

Launch the desktop application from the repository root with:

```bash
python -m src.app
```

The application currently supports manual damage labels. Automatic damage
classification requires the optional PyTorch dependencies and a locally trained
`models/damage_classifier.pt` checkpoint. Follow the dataset, training and
inference workflow in [docs/classification.md](docs/classification.md); datasets
and model weights must not be committed to the repository.

| Owner | Packages under src/ |
| --- | --- |
| 1 | app, integration |
| 2 | classification |
| 3 | preprocessing, restoration |
| 4 | features, matching |
| 5 | quality, visualization |

Import shared types from `src.common.contracts`. The desktop entry point is
`python -m src.app`, and the integration pipeline connects restoration, quality,
feature extraction and matching while preserving the shared mask contracts.

- Pass nonempty grayscale uint8 (H, W), 0–255. Convert color before calling.
  Keep coordinates unchanged. Copy read-only inputs before in-place operations.
- One primary label per request. Use clean with none, or blur, noise, scratch,
  partial_missing, low_contrast with mild, moderate or severe.
- All masks are aligned bool (H, W). Convert OpenCV masks with mask != 0.
  damage_mask marks affected pixels, or None if localization is unavailable.
  exclusion_mask is mandatory. True marks unverified or unusable pixels.
  If verification is unavailable everywhere, supply all True.
- Mark all missing areas in exclusion_mask even with mixed damage. For
  partial_missing and scratch the contract also excludes the damage mask automatically.
  Unknown or empty localization in that case blocks matching entirely.
- Return RestorationResult(request, processed_image, additional_exclusions).
  Never synthesize missing ridges. Exclusions accumulate and retain original
  values. Exclude affected filter neighborhoods when their output is uncertain.
- Owner 4 must call result.matching_mask() before feature extraction on both
  original and restored images. True means eligible. Skip matching on ValueError.
  Reject descriptors whose support crosses excluded pixels. Do not zero-fill
  excluded regions and pass the resulting image to an unmasked matcher.

### Handoff rules

1. Owner 2 returns the primary DamageType, Severity, optional bool damage_mask
   and mandatory bool exclusion_mask covering all known unreliable regions,
   including secondary scratches and missing areas. If any such damage cannot
   be localized, exclude the entire image. Never infer an all-clear mask from
   a missing prediction.
2. Owner 1 builds RestorationRequest and checks result.request is the same
   object before displaying or forwarding results. Keep the same coordinates.
3. Owner 3 must never invent ridges. Propagate exclusions through every filter
   that reads unverified pixels. Mark every output whose input footprint
   intersects the current exclusions. For a centered 5x5 square filter dilate
   by 2 pixels in both axes. Repeat per pass. For global statistics compute
   them using verified pixels only. Return the accumulated exclusions.
4. Owner 4 requires the full detector and descriptor footprint inside the
   eligible region and image bounds. For a square radius r erode eligibility
   by r with an invalid border. Apply to both images before comparison.
5. Owner 5 uses the same eligible pixels for before/after quality comparisons.
   Report coverage and skip scoring if there are no eligible pixels.

### Windows paths

For Unicode paths use pathlib.Path.read_bytes(), np.frombuffer(data, np.uint8)
and cv2.imdecode(buffer, cv2.IMREAD_GRAYSCALE). Reject empty or failed decodes.
For export check the success flag from cv2.imencode(".png", image) before
writing encoded.tobytes() via Path.write_bytes(). Keep raw data and derived
biometric outputs in ignored directories. Review staged files before pushing.
