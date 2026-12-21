"""Conservative sharpening for closely spaced, localized blurred ridges.

Unsharp masking can amplify surviving detail but cannot recover lost cycles.
A sharp outside region is only a proxy for the original detail: different
textures or heavy blur can confound the comparison. Severe fine-ridge blur
is left alone because even residual contrast may come from unrelated edges.
"""
import cv2
import numpy as np

from src.common.contracts import Gray, Mask, RestorationRequest, Severity
from src.restoration.masking import expand_exclusion_mask
from src.restoration.morphology import erode_mask
from src.restoration.noise import _ridge_period


def use_fine_blur(request: RestorationRequest, foreground: Mask) -> bool:
    """Prefer outside wavelengths since blur can hide the finer peaks."""
    mask = request.damage_mask
    if mask is not None:
        period = _ridge_period(request.image, foreground & ~mask)
        if period is not None:
            return period <= 6
    period = _ridge_period(request.image, foreground)
    return period is not None and period <= 6


def _ordered_step(image: np.ndarray, step: np.ndarray) -> np.ndarray:
    """Keep strict order and ties along every 8-connected edge.

    Each endpoint may close less than half the gap. A tie locks both
    endpoints. Replicated borders conservatively lock the outermost pixels.
    """
    padded = np.pad(image, 1, mode="edge")
    height, width = image.shape
    for dy, dx in np.ndindex(3, 3):
        if (dy, dx) == (1, 1):
            continue
        gap = padded[dy:dy + height, dx:dx + width] - image
        limit = np.maximum(0, (np.abs(gap) - 1) // 2)
        step = np.where(gap >= 0, np.minimum(step, limit), step)
        step = np.where(gap <= 0, np.maximum(step, -limit), step)
    return step


def _dotted_gaps(image: Gray, excluded: Mask) -> Mask:
    """Protect five or more equal, verified dots with one-pixel gaps.

    Require a constant direction and stride so scattered equal tones do
    not disable sharpening. Mark only the dots, including both endpoints.
    Like flat runs this is a write veto, never an intensity filter.
    """
    protected = np.zeros_like(excluded)
    height, width = image.shape
    # One orientation from each opposite pair at Chebyshev distance two.
    for dy, dx in ((0, 2), (1, -2), (1, 2), (2, -2), (2, -1), (2, 0), (2, 1), (2, 2)):
        rows, cols = height - 4 * dy, width - 4 * abs(dx)
        if min(rows, cols) <= 0:
            continue
        windows = []
        for i in range(5):
            y, x = i * dy, i * dx + max(0, -4 * dx)
            windows.append(np.s_[y:y + rows, x:x + cols])
        first = image[windows[0]]
        matches = ~excluded[windows[0]]
        for view in windows[1:]:
            matches &= (image[view] == first) & ~excluded[view]
        for view in windows:
            protected[view] |= matches
    return protected


def sharpen_fine_blur(request: RestorationRequest, foreground: Mask,
                      target: Mask) -> tuple[Gray, Mask]:
    """Use disjoint verified 5x5 footprints for both detail estimates."""
    image, excluded = request.image, request.exclusion_mask
    mask = request.damage_mask
    if mask is None or request.severity == Severity.SEVERE:
        return image, excluded

    verified = foreground & ~excluded
    inside = erode_mask(verified & mask, 5)
    outside = erode_mask(verified & ~mask, 5)
    if min(inside.sum(), outside.sum()) < 64:
        return image, excluded

    work = image.astype(np.float64)
    detail = work - cv2.GaussianBlur(work, (5, 5), 0.85)
    reference = np.mean(np.abs(detail[outside]))
    # Reject near-flat controls and require at least 20% detail loss.
    # Only fully verified pixels contribute to this global decision.
    if reference < 2 or np.mean(np.abs(detail[inside])) > 0.8 * reference:
        return image, excluded

    footprint = np.ones((5, 5), np.uint8)
    span = cv2.dilate(work, footprint) - cv2.erode(work, footprint)
    use = (target & inside & (span >= 8) & (np.abs(detail) < reference)
           & (image != 0) & (image != 255))
    use &= ~_dotted_gaps(image, excluded)
    cap = np.minimum(16.0, 0.18 * span)
    step = np.rint(np.clip(1.2 * detail, -cap, cap))
    corrected = np.clip(work + _ordered_step(work, step), 1, 254)
    # Range, order and Gaussian terms read the original in parallel.
    # Their combined footprint has radius two, not the sum of radii.
    return np.where(use, corrected, image).astype(np.uint8), expand_exclusion_mask(excluded, 5)
