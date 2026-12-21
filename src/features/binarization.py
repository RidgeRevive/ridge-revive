"""Otsu binarization on verified fingerprint pixels only."""
from dataclasses import dataclass

import cv2
import numpy as np

from src.common.contracts import Gray, Mask, RestorationResult
from src.features.masking import prepare_masks


@dataclass(frozen=True, eq=False)
class BinaryImage:
    """Read ridges only where eligible is True. Elsewhere neither class applies."""

    eligible: Mask
    ridges: Mask | None
    threshold: int | None
    skip_reason: str | None


def _binarize(image: Gray, eligible: Mask) -> BinaryImage:
    """Use a separate intensity threshold for each image on the same support."""
    samples = image[eligible]
    if samples.min() == samples.max():
        return BinaryImage(eligible, None, None, "No contrast in verified pixels")

    threshold, binary = cv2.threshold(
        samples.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
    )
    # Dark ridges include pixels equal to the selected threshold.
    ridges = np.zeros_like(eligible)
    ridges[eligible] = binary.ravel() != 0
    ridges.setflags(write=False)
    return BinaryImage(eligible, ridges, int(threshold), None)


def binarize_pair(result: RestorationResult) -> tuple[BinaryImage, BinaryImage]:
    """Return original and restored results in order. Skip comparison if either fails."""
    # Classification is pointwise after the verified-only histogram calculation.
    masks = prepare_masks(result, detector_radius=0, descriptor_radius=0)
    eligible = masks.eligible
    reason = masks.skip_reason
    if reason is not None:
        skipped = BinaryImage(eligible, None, None, reason)
        return skipped, skipped
    return _binarize(result.request.image, eligible), _binarize(result.restored, eligible)
