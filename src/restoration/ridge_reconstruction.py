"""Context-guided ridge reconstruction for heavily blurred, localized regions.

Strong blur leaves almost no ridge oscillation to amplify, so sharpening
cannot help. Instead the ridges are regrown from the verified surroundings:
the ridge orientation is interpolated inward from the sharp context, the
ridge period comes from that context, and an oriented Gabor filter is
applied repeatedly while the verified pixels stay fixed. Ridges therefore
continue from the damage border with the surrounding direction and spacing.
The result is a plausible reconstruction, not recovered evidence.
"""
import cv2
import numpy as np

from src.common.contracts import Gray, Mask, RestorationRequest
from src.restoration.masking import expand_exclusion_mask
from src.restoration.noise import _ridge_period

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
