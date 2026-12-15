"""Overall quality score (0-100) and before/after comparison.

The score is a weighted mix of normalized metrics. The weights and scales
below are starting values: calibrate them on the project's dataset in the
experiments phase and report the final values in the paper.
"""
from dataclasses import dataclass

import numpy as np

from src.common.contracts import Gray, Mask
from src.quality import metrics

# (weight, normalizer) -- each normalizer maps a raw metric to 0-1, higher = better.
WEIGHTS = {
    "ridge_clarity": 0.50,
    "contrast": 0.20,
    "sharpness": 0.15,
    "noise": 0.15,
}
CONTRAST_FULL = 0.25    # RMS contrast at or above this counts as 1.0
SHARPNESS_HALF = 500.0  # Laplacian variance that maps to 0.5
NOISE_ZERO = 25.0       # noise sigma (gray levels) at or above this counts as 0.0


@dataclass(frozen=True)
class QualityReport:
    """Quality of one image over the eligible pixels.

    Every value except ``coverage`` is None when nothing could be scored.
    """
    coverage: float
    sharpness: float | None = None
    contrast: float | None = None
    noise_sigma: float | None = None
    ridge_clarity: float | None = None
    score: float | None = None

    @property
    def scored(self) -> bool:
        return self.score is not None


@dataclass(frozen=True)
class Comparison:
    """Before/after quality on the same eligible pixels.

    PSNR/SSIM are filled only when a clean reference image was given.
    """
    before: QualityReport
    after: QualityReport
    psnr_before: float | None = None
    psnr_after: float | None = None
    ssim_before: float | None = None
    ssim_after: float | None = None

    @property
    def score_delta(self) -> float | None:
        if not (self.before.scored and self.after.scored):
            return None
        return self.after.score - self.before.score


def combine(sharpness: float, contrast: float, noise_sigma: float, ridge_clarity: float) -> float:
    """Weighted 0-100 score from raw metric values."""
    parts = {
        "ridge_clarity": min(max(ridge_clarity, 0.0), 1.0),
        "contrast": min(contrast / CONTRAST_FULL, 1.0),
        "sharpness": sharpness / (sharpness + SHARPNESS_HALF),
        "noise": max(1.0 - noise_sigma / NOISE_ZERO, 0.0),
    }
    return 100.0 * sum(WEIGHTS[k] * v for k, v in parts.items())


def assess(image: Gray, eligible: Mask) -> QualityReport:
    """Compute all metrics and the overall score for one image."""
    metrics._validate(image, eligible)
    cov = metrics.coverage(eligible)
    try:
        values = {
            "sharpness": metrics.sharpness(image, eligible),
            "contrast": metrics.contrast(image, eligible),
            "noise_sigma": metrics.noise_sigma(image, eligible),
            "ridge_clarity": metrics.ridge_clarity(image, eligible),
        }
    except ValueError:
        # Eligible area too small for some filter footprint: skip scoring.
        return QualityReport(coverage=cov)
    return QualityReport(coverage=cov, score=combine(**values), **values)


def compare(before: Gray, after: Gray, eligible: Mask, reference: Gray | None = None) -> Comparison:
    """Assess both images on the same mask; add PSNR/SSIM if a reference exists."""
    rep_before, rep_after = assess(before, eligible), assess(after, eligible)
    if reference is None or not rep_before.scored:
        return Comparison(rep_before, rep_after)
    try:
        return Comparison(
            rep_before, rep_after,
            psnr_before=metrics.psnr(reference, before, eligible),
            psnr_after=metrics.psnr(reference, after, eligible),
            ssim_before=metrics.ssim(reference, before, eligible),
            ssim_after=metrics.ssim(reference, after, eligible),
        )
    except ValueError:
        return Comparison(rep_before, rep_after)


def eligible_from(result) -> Mask:
    """Eligible mask from a RestorationResult; all False if nothing is verified."""
    try:
        return result.matching_mask()
    except ValueError:
        return np.zeros(result.exclusion_mask.shape, bool)
