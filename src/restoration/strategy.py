"""Deterministic restoration policies for the shared request contract."""
from collections.abc import Callable
from functools import partial

import cv2
import numpy as np

from src.common.contracts import DamageType, Gray, Mask, RestorationRequest, Severity
from src.preprocessing.normalization import normalize_image
from src.restoration.filters import gaussian_filter, median_filter
from src.restoration.gabor import estimate_orientation, gabor_band
from src.restoration.morphology import erode_mask


_MARGIN = 16  # gray levels kept free at both ends by contrast correction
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


def _no_new_saturation(image: Gray, values: np.ndarray) -> Gray:
    """Round and clip, keeping 0 and 255 only where the input had them."""
    low = (image != 0).astype(np.float64)
    high = np.where(image == 255, 255.0, 254.0)
    return np.clip(np.rint(values), low, high).astype(np.uint8)


def _noise(request: RestorationRequest, foreground: Mask, target: Mask,
           *, sigma: float | None) -> tuple[Gray, Mask]:
    # Background blocks filtering but does not become a matching exclusion.
    if sigma is None:
        filtered, excluded = median_filter(request.image, request.exclusion_mask, 3)
    else:
        filtered, excluded = gaussian_filter(request.image, request.exclusion_mask, 3, sigma)
    supported = target & erode_mask(foreground, 3)
    return np.where(supported, filtered, request.image), excluded


def _contrast(request: RestorationRequest, foreground: Mask, target: Mask,
              *, strength: float) -> tuple[Gray, Mask]:
    # Restrict statistics to affected pixels with coherent gradients. Invalid
    # orientation estimates are discarded, never used as image output.
    _, coherence, _ = estimate_orientation(request.image, request.exclusion_mask, foreground)
    region = foreground & (coherence >= 0.5)
    if request.damage_mask is not None:
        region &= request.damage_mask
    supported = target & region
    if np.count_nonzero(supported) < 2:
        return request.image, request.exclusion_mask
    # Stretch the verified ridge range into [16, 239], never to 0 or 255:
    # a full-range stretch clips every ridge extremum to pure black or white.
    stretched = normalize_image(request.image, ~region).astype(np.float64)
    normalized = np.where(region, _MARGIN + stretched * (255 - 2 * _MARGIN) / 255,
                          request.image)
    # Flat patches are fixed points of the tone curve. Without these
    # bounds a neighbouring gray level could cross a protected plateau,
    # splitting one ridge into two. Preserve order on both sides.
    fixed = np.zeros(256, bool)
    fixed[request.image[region & ~target]] = True
    if fixed.any():
        levels = np.arange(256, dtype=np.uint8)
        lower = np.maximum.accumulate(np.where(fixed, levels, 0))
        upper = np.minimum.accumulate(np.where(fixed, levels, 255)[::-1])[::-1]
        normalized = np.clip(normalized, lower[request.image], upper[request.image])
    blended = request.image + strength * (normalized - request.image)
    return _no_new_saturation(request.image, blended), request.exclusion_mask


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
    values = (image + (1 - blurred) * strength * (enhanced - image)
              + blurred * gain * band)
    corrected = _no_new_saturation(request.image, values)
    return np.where(target, corrected, request.image), excluded


def select_strategy(request: RestorationRequest) -> Policy | None:
    """Select one pass. Clean, scratched and missing regions need no edits.

    Noise uses increasingly strong 3x3 smoothing, switching to a median
    for severe outliers. Contrast and blur increase the correction from
    one third to full strength without relaxing evidence requirements;
    blur amplifies the supported ridge band where the pattern is band-limited.
    """
    kind = request.damage_type
    if kind in (DamageType.CLEAN, DamageType.SCRATCH, DamageType.PARTIAL_MISSING):
        return None
    level = (Severity.MILD, Severity.MODERATE, Severity.SEVERE).index(request.severity)
    if kind == DamageType.NOISE:
        return partial(_noise, sigma=(0.55, 0.8, None)[level])
    strength = (level + 1) / 3
    if kind == DamageType.LOW_CONTRAST:
        return partial(_contrast, strength=strength)
    if kind == DamageType.BLUR:
        return partial(_blur, strength=strength, gain=_BLUR_GAINS[level])
    return None
