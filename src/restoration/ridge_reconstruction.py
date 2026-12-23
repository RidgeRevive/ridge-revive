"""Local Gaussian deblur and separate illustrative severe blur reconstruction.
Both are estimates, not recovered evidence.
"""
import cv2
import numpy as np

from src.common.contracts import DamageType, Gray, Mask, RestorationRequest, Severity
from src.restoration.masking import expand_exclusion_mask
from src.restoration.noise import _ridge_period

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


_BINS = 16
_ITERATIONS = 40
_MIN_CONTEXT = 200  # Verified sharp pixels needed to estimate the context.
MARK_RADIUS = 26  # README rule 3 footprint, shared with the Gabor blur path.


def reconstruction_region(foreground: Mask, request: RestorationRequest) -> Mask:
    """The print area: convex hull of the verified foreground outside the damage.

    Heavy blur flattens the variance the segmenter relies on, so the damaged
    part of the print is missing from ``foreground``; the hull restores it.
    """
    context = foreground & ~request.exclusion_mask
    if request.damage_mask is not None:
        context &= ~request.damage_mask
    region = np.zeros(foreground.shape, np.uint8)
    points = cv2.findNonZero(context.astype(np.uint8))
    if points is None or len(points) < 3:
        return foreground.copy()
    cv2.fillConvexPoly(region, cv2.convexHull(points), 1)
    return region.astype(bool) | foreground


def _orientation(signal: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Gradient angle, interpolated from weighted context by normalized convolution."""
    gx = cv2.Sobel(signal, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(signal, cv2.CV_64F, 0, 1, ksize=3)
    a = cv2.GaussianBlur(gx * gx - gy * gy, (0, 0), 2.0)
    b = cv2.GaussianBlur(2 * gx * gy, (0, 0), 2.0)
    a, b, w = a * weight, b * weight, weight.astype(np.float64)
    # Normalized convolution summed over scales: near the context the fine
    # scales dominate, deep inside only the wide ones reach, and the blend
    # between them is smooth, so the field has no seams at scale borders.
    num_a, num_b, den = np.zeros_like(a), np.zeros_like(a), np.zeros_like(a)
    for sigma in (3.0, 6.0, 12.0, 24.0, 48.0):
        num_a += cv2.GaussianBlur(a, (0, 0), sigma)
        num_b += cv2.GaussianBlur(b, (0, 0), sigma)
        den += cv2.GaussianBlur(w, (0, 0), sigma)
    sin2, cos2 = num_b / np.maximum(den, 1e-9), num_a / np.maximum(den, 1e-9)
    return 0.5 * np.arctan2(sin2, cos2)


def _kernels(period: float) -> list[np.ndarray]:
    across, along = 0.45 * period, 0.9 * period
    radius = int(np.ceil(3 * along))
    y, x = np.mgrid[-radius:radius + 1, -radius:radius + 1].astype(np.float64)
    kernels = []
    for k in range(_BINS):
        theta = np.pi * k / _BINS
        normal = x * np.cos(theta) + y * np.sin(theta)
        tangent = -x * np.sin(theta) + y * np.cos(theta)
        envelope = np.exp(-0.5 * (normal ** 2 / across ** 2 + tangent ** 2 / along ** 2))
        kernel = envelope * np.cos(2 * np.pi * normal / period)
        kernel -= envelope * kernel.sum() / envelope.sum()  # No response to the mean.
        kernels.append(kernel / np.abs(kernel).sum())
    return kernels


def reconstruct_blurred_ridges(request: RestorationRequest, foreground: Mask,
                               target: Mask) -> tuple[Gray, Mask]:
    """Regrow ridges inside ``target`` from the verified context; never read exclusions."""
    image, excluded = request.image, request.exclusion_mask
    mask = request.damage_mask
    if mask is None or not target.any():
        return image, excluded
    context = foreground & ~excluded & ~mask
    if context.sum() < _MIN_CONTEXT:
        return image, excluded
    period = _ridge_period(image, context)
    if period is None:
        return image, excluded
    period = float(np.clip(period, 4.0, 12.0))

    work = image.astype(np.float64)
    # Excluded values are never read: they enter as the context mean.
    work[excluded] = work[context].mean()
    mean = cv2.GaussianBlur(work, (0, 0), period)
    signal = work - mean
    amplitude = float(signal[context].std())
    ink, paper = np.percentile(work[context], (2, 98))

    theta = _orientation(signal, context.astype(np.float64))
    position = (theta % np.pi) / np.pi * _BINS
    low = np.floor(position).astype(int) % _BINS
    high = (low + 1) % _BINS
    blend = position - np.floor(position)
    kernels = _kernels(period)

    free = target.copy()
    fixed = ~free
    # Start from the surviving (weak) oscillation; it carries a hint of phase.
    state = np.where(excluded, 0.0, signal)
    for _ in range(_ITERATIONS):
        responses = np.stack([cv2.filter2D(state, -1, k, borderType=cv2.BORDER_REFLECT)
                              for k in kernels])
        rows, cols = np.indices(state.shape)
        response = ((1 - blend) * responses[low, rows, cols] + blend * responses[high, rows, cols])
        rms = np.sqrt(cv2.GaussianBlur(response * response, (0, 0), period))
        grown = amplitude * response / np.maximum(rms, 1e-6)
        state = np.where(fixed, np.where(excluded, 0.0, signal), grown)

    values = np.clip(mean + state, ink, paper)
    restored = np.where(free, np.rint(values), image).astype(np.uint8)
    # Excluded values never enter (they are replaced by the context mean), so
    # the output does not depend on them. Written pixels near an exclusion are
    # still marked, with the blur pipeline's documented 26-pixel footprint.
    return restored, expand_exclusion_mask(excluded, 2 * MARK_RADIUS + 1)
