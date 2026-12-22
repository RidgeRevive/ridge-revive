"""Overall quality score (0-100) and before/after comparison.

The score estimates how close an image is to an undamaged print: roughly
100 x SSIM against the clean source. Each metric is compared with its typical
value on clean prints (``CLEAN_REFERENCE``) and only the harmful direction is
penalised (less sharpness, contrast or ridge clarity; more noise), as a log
ratio. The penalties are combined with ``WEIGHTS`` and the result is clipped
to 0-100.

``CLEAN_REFERENCE`` and ``WEIGHTS`` were fitted by non-negative least squares
(``src.quality.calibration``) on Person 2's SOCOFing-based dataset: clean and
damaged images of the team's train and validation subjects, plus full-image
noise, blur and low-contrast versions of their clean prints. On the held-out
test subjects (7, 10, 17, 21) the score falls with severity for blur, noise
and low contrast, and its Spearman correlation with SSIM is 0.34 (the old
hand-set score: -0.10, rising with blur). The dataset's mild and moderate
noise moves the score little because SOCOFing prints already carry speckle
texture of a similar level.

The constants describe 500 dpi SOCOFing prints (ridges ~3 px apart). Images
from another source are judged by those norms: re-run the calibration when
the resolution or sensor changes.
"""
from dataclasses import dataclass
import math

import numpy as np

from src.common.contracts import Gray, Mask
from src.quality import metrics

# Median metric values of clean prints (calibration subjects).
CLEAN_REFERENCE = {
    "sharpness": 62000.0,   # Laplacian variance
    "contrast": 0.415,      # RMS contrast
    "noise_sigma": 28.1,    # SOCOFing prints carry speckle texture of their own
    "ridge_clarity": 0.697,  # mean orientation coherence
}
# Penalty weights (non-negative least squares, see src.quality.calibration).
WEIGHTS = {
    "sharpness": 0.087,
    "contrast": 0.161,
    "noise_sigma": 0.208,
    "ridge_clarity": 0.297,
}
_EPS = 1e-9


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


def penalties(sharpness: float, contrast: float, noise_sigma: float,
              ridge_clarity: float) -> dict[str, float]:
    """One-sided penalty per metric (0 = at least as good as a clean print)."""
    ref = {k: max(v, _EPS) for k, v in CLEAN_REFERENCE.items()}
    return {
        "sharpness": max(0.0, math.log(ref["sharpness"] / max(sharpness, _EPS))),
        "contrast": max(0.0, math.log(ref["contrast"] / max(contrast, _EPS))),
        "noise_sigma": max(0.0, math.log(max(noise_sigma, _EPS) / ref["noise_sigma"])),
        "ridge_clarity": max(0.0, (ref["ridge_clarity"] - ridge_clarity) / ref["ridge_clarity"]),
    }


def combine(sharpness: float, contrast: float, noise_sigma: float, ridge_clarity: float) -> float:
    """0-100 score from raw metric values (about 100 x expected SSIM)."""
    p = penalties(sharpness, contrast, noise_sigma, ridge_clarity)
    loss = sum(WEIGHTS[k] * v for k, v in p.items())
    return 100.0 * min(max(1.0 - loss, 0.0), 1.0)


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
