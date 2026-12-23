"""Localized deconvolution for the Gaussian blur used by augmentation.

Keep the measured surroundings fixed. Never extend a periodic ridge pattern
into a gap. The estimate is a visualization, not recovered ground truth.
"""
import cv2
import numpy as np

from src.common.contracts import DamageType, RestorationRequest, Severity

_SIGMA = {Severity.MODERATE: 1.5, Severity.SEVERE: 2.5}


def can_deblur(request: RestorationRequest) -> bool:
    mask = request.damage_mask
    localized = (request.damage_type == DamageType.BLUR and request.severity in _SIGMA
            and mask is not None and mask.any() and not mask.all()
            and not request.exclusion_mask.any())
    if not localized:
        return False
    # Sharp or noisy content in a hand-painted mask violates the Gaussian
    # model. Prefer the conservative sharpening path in that case.
    laplacian = cv2.Laplacian(request.image, cv2.CV_16S)
    return bool(np.median(np.abs(laplacian[mask])) <= 30)


def deblur(request: RestorationRequest) -> np.ndarray:
    """Bounded accelerated gradient descent on masked re-blur error."""
    mask = request.damage_mask
    assert mask is not None
    sigma = 0.8 if request.severity == Severity.MILD else _SIGMA[request.severity]
    # Match the default kernel size used by OpenCV for uint8 sources.
    radius = int(3 * sigma + 0.5)
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
    halo = 2 * radius
    roi = np.s_[max(0, y-halo):y+h+halo, max(0, x-halo):x+w+halo]
    active = mask[roi]
    observed = request.image[roi].astype(np.float32)
    if np.ptp(observed[active]) < 3:
        return request.image

    # Recover the actual quantized uint8 kernel used by the dataset generator.
    # Small coefficient differences matter when inverting strong attenuation.
    impulse = np.zeros((1, 2 * radius + 3), np.uint8)
    impulse[0, radius + 1] = 255
    kernel = cv2.GaussianBlur(impulse, (0, 0), sigma)[0].astype(np.float32)
    kernel /= kernel.sum()

    def blur(a):
        return cv2.sepFilter2D(a, -1, kernel, kernel)

    estimate = observed.copy()
    trial = estimate.copy()
    # Early stopping limits amplification of quantization and mask errors.
    steps = 600 if request.severity == Severity.MODERATE else 650
    if request.severity == Severity.MILD:
        steps = 100
    if active.size > 65536:
        steps = 64
    for i in range(steps):
        residual = observed - blur(trial)
        residual[~active] = 0
        # Do not amplify misaligned mask boundaries or mismatched blur.
        if i == 64 and np.mean(np.abs(residual[active])) > 1.0:
            break
        updated = np.clip(trial + blur(residual), 0, 255)
        updated[~active] = observed[~active]
        trial = updated + (i / (i + 3)) * (updated - estimate)
        estimate = updated
    result = request.image.copy()
    result[roi] = np.rint(estimate).astype(np.uint8)
    return result


def likely_missing(request: RestorationRequest) -> bool:
    """Catch a constant cutout even if a hand-drawn mask overlaps its edge."""
    mask = request.damage_mask
    if (request.damage_type != DamageType.BLUR or mask is None or mask.all()
            or request.exclusion_mask.any() or mask.sum() < 64):
        return False
    # A blur usually retains tonal variation. Count only exact plateaus
    # inside the mask, not isolated black/white pixels on a sharp ridge.
    image = request.image
    kernel = np.ones((5, 5), np.uint8)
    flat = cv2.erode(image, kernel) == cv2.dilate(image, kernel)
    counts = np.bincount(image[mask & flat], minlength=256)
    return bool(counts.max() >= 0.55 * mask.sum())
