"""Mask-aware image quality metrics for before/after restoration comparison.

Every metric takes an ``eligible`` bool (H, W) mask where True marks pixels
that may be scored (use ``RestorationResult.matching_mask()``). Filters that
read a neighbourhood only count pixels whose whole footprint lies inside the
eligible region and the image, so excluded or unverified pixels never leak
into a score. Use the same mask for the before and after images.

All functions raise ``ValueError`` when no pixel is left to score; callers
report coverage and skip scoring in that case.
"""
import math

import cv2
import numpy as np
from skimage.metrics import structural_similarity

from src.common.contracts import Gray, Mask

_SSIM_WIN = 7
_CLARITY_SIGMA = 2.0
# Explicit 3-sigma window. With ksize (0, 0) OpenCV picks a 4-sigma window for
# float images (radius 8 here), wider than CLARITY_RADIUS allows: pixels just
# outside the verified footprint then leaked into clarity and noise.
_BLUR_RADIUS = int(math.ceil(3 * _CLARITY_SIGMA))
_BLUR_KSIZE = (2 * _BLUR_RADIUS + 1, 2 * _BLUR_RADIUS + 1)


def _structure_blur(a: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(a, _BLUR_KSIZE, _CLARITY_SIGMA)


def _validate(image: np.ndarray, eligible: np.ndarray) -> None:
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
        raise TypeError("Expected image as a uint8 NumPy array")
    if image.ndim != 2 or image.size == 0:
        raise ValueError(f"Expected a nonempty 2D (H, W) image, got shape {image.shape}")
    if not isinstance(eligible, np.ndarray) or eligible.dtype != np.bool_:
        raise TypeError("Expected eligible mask as a bool NumPy array (use mask != 0)")
    if eligible.shape != image.shape:
        raise ValueError(
            f"eligible shape {eligible.shape} does not match image shape {image.shape}"
        )


def footprint_mask(eligible: Mask, radius: int) -> Mask:
    """Pixels whose (2r+1) x (2r+1) neighbourhood is fully eligible and in bounds."""
    if radius <= 0:
        return eligible.copy()
    kernel = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    eroded = cv2.erode(
        eligible.astype(np.uint8), kernel,
        borderType=cv2.BORDER_CONSTANT, borderValue=0,
    )
    return eroded.astype(bool)


def _scored(values: np.ndarray, region: Mask, name: str) -> np.ndarray:
    if not region.any():
        raise ValueError(f"No eligible pixels left to compute {name}")
    return values[region]


def coverage(eligible: Mask) -> float:
    """Fraction of the image that is eligible for scoring (0-1)."""
    return float(eligible.mean())


def sharpness(image: Gray, eligible: Mask) -> float:
    """Variance of the 3x3 Laplacian over eligible pixels. Higher is sharper."""
    _validate(image, eligible)
    lap = cv2.Laplacian(image.astype(np.float64), cv2.CV_64F, ksize=1)
    return float(np.var(_scored(lap, footprint_mask(eligible, 1), "sharpness")))


def contrast(image: Gray, eligible: Mask) -> float:
    """RMS contrast: standard deviation of eligible intensities / 255 (0-~0.5)."""
    _validate(image, eligible)
    values = _scored(image, eligible, "contrast").astype(np.float64)
    return float(values.std() / 255.0)


# Along-ridge sample offsets. The ridge direction uses the same structure
# tensor as ridge_clarity, so noise needs the same footprint (CLARITY_RADIUS);
# the samples (2 px plus 1 for interpolation) stay well inside it.
_NOISE_STEPS = (1, 2)


def noise_sigma(image: Gray, eligible: Mask) -> float:
    """Estimated noise standard deviation in gray levels (ridge-aware).

    Each pixel is compared with the mean of its neighbours 1 and 2 px away
    *along the local ridge direction* (from the structure tensor). Ridges are
    nearly constant along their own direction, so the residual is mostly noise
    even when ridges are only ~3 px apart, where a plain Laplacian estimator
    (Immerkaer 1996) mistakes ridges for noise. Robust (MAD) estimate. Lower
    is cleaner.
    """
    _validate(image, eligible)
    img = image.astype(np.float64)
    gx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
    blur = _structure_blur
    gxx, gyy, gxy = blur(gx * gx), blur(gy * gy), blur(gx * gy)
    theta = 0.5 * np.arctan2(2.0 * gxy, gxx - gyy)  # gradient direction
    dx, dy = -np.sin(theta), np.cos(theta)           # along-ridge direction
    h, w = img.shape
    yy, xx = np.mgrid[:h, :w].astype(np.float64)
    neighbours, n = np.zeros_like(img), 0
    for step in _NOISE_STEPS:
        for sign in (1.0, -1.0):
            neighbours += cv2.remap(
                img, (xx + sign * step * dx).astype(np.float32),
                (yy + sign * step * dy).astype(np.float32),
                cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT,
            )
            n += 1
    residual = img - neighbours / n
    values = _scored(residual, footprint_mask(eligible, CLARITY_RADIUS), "noise")
    mad = float(np.median(np.abs(values - np.median(values))))
    return 1.4826 * mad / math.sqrt(1.0 + 1.0 / n)


# Sobel (1) plus the Gaussian window (~3 sigma) must stay inside the region.
CLARITY_RADIUS = 1 + _BLUR_RADIUS


def coherence_map(image: Gray) -> np.ndarray:
    """Per-pixel orientation coherence of the structure tensor (0-1).

    Only values whose ``CLARITY_RADIUS`` footprint is fully eligible are
    trustworthy; mask with ``footprint_mask(eligible, CLARITY_RADIUS)``.
    """
    img = image.astype(np.float64)
    gx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
    blur = _structure_blur
    gxx, gyy, gxy = blur(gx * gx), blur(gy * gy), blur(gx * gy)
    energy = gxx + gyy
    with np.errstate(divide="ignore", invalid="ignore"):
        coherence = np.sqrt((gxx - gyy) ** 2 + 4.0 * gxy ** 2) / energy
    return np.where(energy > 1e-9, coherence, 0.0)


def ridge_clarity(image: Gray, eligible: Mask) -> float:
    """Mean orientation coherence of the structure tensor (0-1).

    Clear, parallel ridges give values near 1; noise, blur or smudges push it
    towards 0. Flat areas with no gradient count as 0.
    """
    _validate(image, eligible)
    region = footprint_mask(eligible, CLARITY_RADIUS)
    return float(_scored(coherence_map(image), region, "ridge clarity").mean())


def _check_pair(reference: Gray, image: Gray, eligible: Mask) -> None:
    _validate(reference, eligible)
    _validate(image, eligible)


def psnr(reference: Gray, image: Gray, eligible: Mask) -> float:
    """Peak signal-to-noise ratio in dB against a clean reference. inf if identical."""
    _check_pair(reference, image, eligible)
    diff = reference.astype(np.float64) - image.astype(np.float64)
    mse = float(np.mean(_scored(diff, eligible, "PSNR") ** 2))
    return math.inf if mse == 0.0 else 10.0 * math.log10(255.0 ** 2 / mse)


def ssim(reference: Gray, image: Gray, eligible: Mask) -> float:
    """Mean SSIM (-1 to 1) over pixels whose 7x7 window is fully eligible."""
    _check_pair(reference, image, eligible)
    if min(image.shape) < _SSIM_WIN:
        raise ValueError(f"SSIM needs an image of at least {_SSIM_WIN}x{_SSIM_WIN}")
    _, ssim_map = structural_similarity(
        reference, image, win_size=_SSIM_WIN, data_range=255, full=True,
    )
    region = footprint_mask(eligible, _SSIM_WIN // 2)
    return float(_scored(ssim_map, region, "SSIM").mean())
