# ridge-revive
An AI-powered fingerprint damage detection and adaptive restoration system integrating classical digital image processing, machine learning, quality assessment, and fingerprint matching.

## Phase 1 · Shared contracts

Use Python 3.11 from the repository root. Install with
`python -m pip install -r requirements.txt`. Run contract tests with
`python -m unittest discover -s tests -v` (only NumPy is required for these).
Use headless OpenCV for processing and PySide6 for windows. Training dependencies
will be managed separately. Keep datasets and weights local in data/ and models/.

| Owner | Packages under src/ |
| --- | --- |
| 1 | app, integration |
| 2 | classification |
| 3 | preprocessing, restoration |
| 4 | features, matching |
| 5 | quality, visualization |

Import shared types from `src.common.contracts`. The UI entry point and algorithms
are pending. Implement Restorer.restore(request) in src/restoration.

- Pass nonempty grayscale uint8 (H, W), 0–255. Convert color before calling.
  Keep coordinates unchanged. Copy read-only inputs before in-place operations.
- One primary label per request. Use clean with none, or blur, noise, scratch,
  partial_missing, low_contrast with mild, moderate or severe.
- All masks are aligned bool (H, W). Convert OpenCV masks with mask != 0.
  damage_mask marks affected pixels, or None if localization is unavailable.
  exclusion_mask is mandatory. True marks unverified or unusable pixels.
  If verification is unavailable everywhere, supply all True.
- Mark all missing areas in exclusion_mask even with mixed damage. For
  partial_missing the contract also excludes the damage mask automatically.
  Unknown or empty localization in that case blocks matching entirely.
- Return RestorationResult(request, processed_image, additional_exclusions).
  Never synthesize missing ridges. Exclusions accumulate and retain original
  values. Exclude affected filter neighborhoods when their output is uncertain.
- Owner 4 must call result.matching_mask() before feature extraction on both
  original and restored images. True means eligible. Skip matching on ValueError.
  Reject descriptors whose support crosses excluded pixels. Do not zero-fill
  excluded regions and pass the resulting image to an unmasked matcher.
