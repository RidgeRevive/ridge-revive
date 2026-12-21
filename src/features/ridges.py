"""Ridge support and local tangent estimates for verified fingerprints."""
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from src.common.contracts import Gray, Mask, RestorationResult
from src.features.binarization import BinaryImage, binarize_pair
from src.features.masking import valid_centers

# A 5x5 tensor window reads 3x3 Sobel gradients, requiring 7x7 input.
_WINDOW = 5
_SUPPORT_RADIUS = _WINDOW // 2 + 1


@dataclass(frozen=True, eq=False)
class RidgeMap:
    """Only eligible centers are classified. Undefined tangents are NaN.

    Orientation is clockwise from +x in [0, pi). Coherence measures local
    alignment in [0, 1]. Low alignment can also indicate a true junction.
    """

    eligible: Mask
    ridges: Mask
    orientation: NDArray[np.float64]
    coherence: NDArray[np.float64]
    skip_reason: str | None


def _supported_pixels(binary: Mask) -> Mask:
    """Remove isolated 8-connected singles and pairs without shortening tips."""
    pixels = binary.astype(np.uint8)
    # A component of size >= 3 has a pixel with two neighbors at most
    # one step from each tip. Intersect with the input to never fill gaps.
    count = cv2.boxFilter(pixels, -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
    core = binary & (count >= 3)
    nearby = cv2.dilate(core.astype(np.uint8), np.ones((3, 3), np.uint8))
    return binary & (nearby != 0)


def _detect(image: Gray, binary: BinaryImage, centers: Mask) -> RidgeMap:
    ridges = np.zeros_like(centers)
    orientation = np.full(image.shape, np.nan)
    coherence = np.zeros(image.shape, dtype=np.float64)
    reason = binary.skip_reason
    if reason is None and not centers.any():
        reason = "No verified 7x7 ridge neighborhood"
    if reason is None:
        ridges = centers & _supported_pixels(binary.ridges)
        if not ridges.any():
            reason = "No supported ridge pixels"
        else:
            # Discard every output whose complete filter support is unverified.
            gx = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
            gy = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
            window = (_WINDOW, _WINDOW)
            xx = cv2.boxFilter(gx * gx, -1, window, normalize=False)
            yy = cv2.boxFilter(gy * gy, -1, window, normalize=False)
            xy = cv2.boxFilter(gx * gy, -1, window, normalize=False)
            # The ridge tangent is perpendicular to the dominant gradient.
            a, b = yy - xx, -2 * xy
            strength = np.hypot(a, b)
            directed = ridges & (strength > 0)
            orientation[directed] = (0.5 * np.arctan2(b[directed], a[directed])) % np.pi
            energy = xx + yy
            coherence[directed] = np.minimum(1, strength[directed] / energy[directed])

    for array in (ridges, orientation, coherence):
        array.setflags(write=False)
    return RidgeMap(centers, ridges, orientation, coherence, reason)


def detect_ridges_pair(result: RestorationResult) -> tuple[RidgeMap, RidgeMap]:
    """Return before/after maps. Propagate their reduced eligibility downstream."""
    before, after = binarize_pair(result)
    centers = valid_centers(before.eligible, _SUPPORT_RADIUS)
    centers.setflags(write=False)
    return _detect(result.request.image, before, centers), _detect(result.restored, after, centers)
