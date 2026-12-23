"""Shared eligibility for original and restored fingerprint extraction."""
from dataclasses import dataclass

import cv2
import numpy as np

from src.common.contracts import DamageType, Mask, RestorationResult, Severity


@dataclass(frozen=True, eq=False)
class ExtractionMasks:
    """Only eligible pixels may supply input. Only centers may emit features."""

    eligible: Mask
    centers: Mask

    @property
    def skip_reason(self) -> str | None:
        if not self.eligible.any():
            return "No verified region available for matching"
        if not self.centers.any():
            return "No complete feature footprint fits the verified region"
        return None


def _radius(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError("Radius must be an integer")
    if value < 0:
        raise ValueError("Radius must be nonnegative")
    return int(value)


def valid_centers(eligible: Mask, radius: int) -> Mask:
    """Require every pixel in a square neighborhood, including its corners."""
    if not isinstance(eligible, np.ndarray) or eligible.dtype != np.bool_:
        raise TypeError("Expected a boolean eligibility mask")
    if eligible.ndim != 2 or not eligible.size:
        raise ValueError("Expected a nonempty H x W mask")
    size = 2 * _radius(radius) + 1
    if size > min(eligible.shape):
        return np.zeros_like(eligible)
    if size == 1:
        return eligible.copy()
    kernel = np.ones((size, size), np.uint8)
    return cv2.erode(
        eligible.astype(np.uint8), kernel,
        borderType=cv2.BORDER_CONSTANT, borderValue=0,
    ) != 0


def prepare_masks(
    result: RestorationResult, *, detector_radius: int, descriptor_radius: int
) -> ExtractionMasks:
    """Prepare one mask pair for both images before any feature extraction.

    Both radii describe total support in input pixels. For sequential filters
    include all preceding radii, or propagate valid_centers at each pass.
    """
    if not isinstance(result, RestorationResult):
        raise TypeError("Expected a RestorationResult")
    radius = max(_radius(detector_radius), _radius(descriptor_radius))
    try:
        eligible = result.matching_mask()
    except ValueError:
        eligible = np.zeros(result.request.image.shape, dtype=bool)
    # Keep localized deblur estimates out of both feature sets. Quality
    # scoring can still measure changes inside the restored region.
    request = result.request
    if (request.damage_type == DamageType.BLUR and request.damage_mask is not None
            and request.severity in (Severity.MODERATE, Severity.SEVERE)):
        eligible = eligible & ~request.damage_mask
    centers = eligible if radius == 0 else valid_centers(eligible, radius)
    eligible.setflags(write=False)
    centers.setflags(write=False)
    return ExtractionMasks(eligible, centers)
