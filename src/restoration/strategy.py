"""Deterministic restoration policies for the shared request contract."""
from collections.abc import Callable
from functools import partial

import cv2
import numpy as np

from src.common.contracts import DamageType, Gray, Mask, RestorationRequest, Severity
from src.restoration.gabor import gabor_band
from src.restoration.noise import _no_new_saturation, restore_noise


_MARGIN = 16  # gray levels kept free at both ends by contrast correction
_USABLE = 255 - 2 * _MARGIN
# Robust range: verified percentiles, so a few outlier pixels cannot pin it.
_RANGE_PERCENTILE = 1.0
_MIN_PIXELS = 64  # fewer verified pixels: no statistics, no change
# Contrast already using 3/4 of the usable range is normal and kept; at
# half or less the severity strength applies in full. Normal prints span
# 150-215 gray levels (1st-99th percentile), low-contrast ones 20-120.
_NORMAL_CONTRAST, _LOW_CONTRAST = 0.75 * _USABLE, 0.5 * _USABLE
# Ink and paper levels for blur: 0.5% percentiles of supported pixels.
_INK_PERCENTILE = 0.5
# Ridge amplitude of the weakest normal print: half its 150-level span.
_RIDGE_AMPLITUDE = 75.0
# Extra ridge-band gain per severity. Blur cannot be measured on a pure
# ridge wave, so severity sets it. A Gaussian blur of sigma s scales a
# period-9 ridge by exp(-2 pi^2 s^2 / 81). The gains partly undo sigma
# about 1.0, 1.6 and 2.2 without overshooting at -20% sigma, and still
# reduce the mean error when the severity overstates the blur by one level.
_BLUR_GAINS = (0.25, 0.55, 1.0)
# Excess detail ratios: blurred ridges score 0.8-1.4, noisy or sharp
# ridges 1.7 and above. Sharpening fades out between these limits.
_DETAIL_LOW, _DETAIL_HIGH = 1.4, 2.0
_EPSILON = 1e-6

# Each policy receives a request, verified foreground and intended write area.
Policy = Callable[[RestorationRequest, Mask, Mask], tuple[Gray, Mask]]


def _noise(request: RestorationRequest, foreground: Mask, target: Mask,
           *, level: int, control: Mask | None = None,
           outside: Mask | None = None) -> tuple[Gray, Mask]:
    # Background blocks filtering but does not become a matching exclusion.
    # ``control``: undamaged pixels selected like the target, read only.
    return restore_noise(request.image, request.exclusion_mask, foreground, target, level,
                         control, outside)


def _robust_range(values: np.ndarray, percentile: float) -> tuple[float, float]:
    return float(np.percentile(values, percentile)), float(np.percentile(values, 100 - percentile))


def _contrast(request: RestorationRequest, foreground: Mask, target: Mask,
              *, strength: float) -> tuple[Gray, Mask]:
    # One tone curve for the whole write area, so no tonal edge appears
    # inside the print. Its statistics are robust percentiles of the
    # verified pixels it writes; flat gaps are excluded from the target.
    if np.count_nonzero(target) < _MIN_PIXELS:
        return request.image, request.exclusion_mask
    image = request.image.astype(np.float64)
    low, high = _robust_range(image[target], _RANGE_PERCENTILE)
    spread = high - low
    if spread < 1:
        return request.image, request.exclusion_mask
    # Adapt to the existing contrast: severity sets the strength for a
    # clearly faint print, which fades to no change as the spread nears
    # normal. Contrast is never reduced.
    deficit = float(np.clip((_NORMAL_CONTRAST - spread) / (_NORMAL_CONTRAST - _LOW_CONTRAST), 0, 1))
    weight = strength * deficit
    if weight == 0:
        return request.image, request.exclusion_mask
    # Map the robust range onto [16, 239], never to 0 or 255: a full-range
    # stretch clips every ridge extremum to pure black or white.
    centre = (low + high) / 2
    scale = 1 + weight * (max(_USABLE / spread, 1.0) - 1)
    shifted = centre + weight * (127.5 - centre)
    values = shifted + scale * (image - centre)
    # Flat patches are fixed points of the tone curve. Without these
    # bounds a neighbouring gray level could cross a protected plateau,
    # splitting one ridge into two. Preserve order on both sides.
    scope = foreground & ~request.exclusion_mask
    if request.damage_mask is not None:
        scope &= request.damage_mask
    fixed = np.zeros(256, bool)
    fixed[request.image[scope & ~target]] = True
    if fixed.any():
        levels = np.arange(256, dtype=np.uint8)
        lower = np.maximum.accumulate(np.where(fixed, levels, 0))
        upper = np.minimum.accumulate(np.where(fixed, levels, 255)[::-1])[::-1]
        values = np.clip(values, lower[request.image], upper[request.image])
    values = np.where(target, values, image)
    return _no_new_saturation(request.image, values), request.exclusion_mask


def _excess_detail(image: Gray) -> np.ndarray:
    """High-frequency energy relative to a pure ridge wave of the same period.

    Blur leaves a band-limited ridge wave; noise and sharp edges add
    detail above the ridge frequency. The fraction of local variance above
    a sigma-1 Gaussian is compared with that of a sinusoid whose
    frequency is estimated from smoothed gradients: about 1 for blurred
    ridges at any period, 1.7-6 for noisy ridges. Radius 23 at most, inside
    the 26-pixel Gabor footprint, so supported pixels read verified data only.
    """
    work = image.astype(np.float64)

    def box(values: np.ndarray) -> np.ndarray:
        return cv2.boxFilter(values, cv2.CV_64F, (33, 33), borderType=cv2.BORDER_REPLICATE)

    def variance(values: np.ndarray) -> np.ndarray:
        return np.maximum(box(values * values) - box(values) ** 2, _EPSILON)

    detail = work - cv2.GaussianBlur(work, (7, 7), 1.0, borderType=cv2.BORDER_REPLICATE)
    fraction = box(detail * detail) / variance(work)
    smooth = cv2.GaussianBlur(work, (13, 13), 1.5, borderType=cv2.BORDER_REPLICATE)
    gx = cv2.Sobel(smooth, cv2.CV_64F, 1, 0, ksize=1, borderType=cv2.BORDER_REPLICATE) / 2
    gy = cv2.Sobel(smooth, cv2.CV_64F, 0, 1, ksize=1, borderType=cv2.BORDER_REPLICATE) / 2
    # Central differences of a sinusoid: var(gradient) / var = sin(k)^2.
    ratio = (variance(gx) + variance(gy)) / variance(smooth)
    k = np.arcsin(np.sqrt(np.clip(ratio, 0.0, 1.0)))
    expected = (1.0 - np.exp(-k * k / 2)) ** 2
    return fraction / np.maximum(expected, _EPSILON)


def _period_mean(values: np.ndarray, supported: Mask) -> np.ndarray:
    """Mean of ``values`` over supported pixels in a one-period (9 px) window.

    Unsupported pixels hold no band (0) and are left out of the count.
    """
    def box(a: np.ndarray) -> np.ndarray:
        return cv2.boxFilter(a, cv2.CV_64F, (9, 9), borderType=cv2.BORDER_REPLICATE)

    return np.maximum(box(values), 0.0) / np.maximum(box(supported.astype(np.float64)), _EPSILON)


def _blur(request: RestorationRequest, foreground: Mask, target: Mask,
          *, strength: float, gain: float) -> tuple[Gray, Mask]:
    # Blur attenuates the ridge oscillation but keeps its phase. Where the
    # pattern is band-limited, amplify only the matched ridge band (Phase 6
    # evidence tests and 26-pixel footprint); the local mean and off-band
    # detail are kept, so harmonics of non-sinusoidal ridges are not lost.
    # Where noise or sharp detail remains, sharpening would overshoot, so
    # fall back to Gabor smoothing, increasing with severity.
    band, supported, enhanced, excluded = gabor_band(
        request.image, request.exclusion_mask, foreground)
    image = request.image.astype(np.float64)
    blurred = np.zeros(image.shape)
    blurred[supported] = np.clip(
        (_DETAIL_HIGH - _excess_detail(request.image)[supported]) / (_DETAIL_HIGH - _DETAIL_LOW),
        0.0, 1.0)
    # Evidence-based gain: blur keeps the local mean and only shrinks the
    # ridge amplitude. A restored ridge needs no more than the larger of
    # the print's own ink-paper half range (robust percentiles of supported
    # pixels: sharp areas beside a local blur reveal it) and a normal
    # print's ridge amplitude (a global blur compresses the measured range,
    # so that alone would block genuine restoration). Where the local band
    # amplitude already reaches this headroom (a sharp or mildly blurred
    # print with an overstated severity) the gain shrinks to 0.
    if supported.any():
        ink, paper = _robust_range(image[supported], _INK_PERCENTILE)
        headroom = max((paper - ink) / 2, _RIDGE_AMPLITUDE)
        amplitude = np.sqrt(2.0 * _period_mean(band * band, supported))
        gain = np.clip(headroom / np.maximum(amplitude, _EPSILON) - 1, 0.0, gain)
    values = (image + (1 - blurred) * strength * (enhanced - image)
              + blurred * gain * band)
    if supported.any():
        # No new extrema beyond the headroom around the print's mid level:
        # exactly the ink and paper levels when the print already spans a
        # normal range, widened to a normal amplitude when it is compressed.
        middle = (ink + paper) / 2
        values = np.clip(values, np.minimum(image, middle - headroom),
                         np.maximum(image, middle + headroom))
    corrected = _no_new_saturation(request.image, values)
    return np.where(target, corrected, request.image), excluded


def select_strategy(request: RestorationRequest) -> Policy | None:
    """Select one pass. Clean, scratched and missing regions need no edits.

    Noise first removes detected impulses, then smooths only where the
    estimated risk clearly drops; severity caps the strongest smoother.
    Contrast and blur increase the correction from one third to full
    strength without relaxing evidence requirements: contrast fades out as
    the measured spread nears normal, and blur amplifies the supported
    ridge band only up to its ink-paper range or a normal ridge amplitude.
    """
    kind = request.damage_type
    if kind in (DamageType.CLEAN, DamageType.SCRATCH, DamageType.PARTIAL_MISSING):
        return None
    level = (Severity.MILD, Severity.MODERATE, Severity.SEVERE).index(request.severity)
    if kind == DamageType.NOISE:
        return partial(_noise, level=level)
    strength = (level + 1) / 3
    if kind == DamageType.LOW_CONTRAST:
        return partial(_contrast, strength=strength)
    if kind == DamageType.BLUR:
        return partial(_blur, strength=strength, gain=_BLUR_GAINS[level])
    return None
