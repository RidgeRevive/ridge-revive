"""Grayscale conversion for fingerprint images loaded with OpenCV."""
import cv2
import numpy as np

from src.common.contracts import Gray

_COLOR_CONVERSIONS = {
    3: cv2.COLOR_BGR2GRAY,
    4: cv2.COLOR_BGRA2GRAY,
}


def to_grayscale(image: np.ndarray) -> Gray:
    """Return a new uint8 (H, W) grayscale copy of ``image``.

    Accepted inputs (all uint8 and nonempty):

    - (H, W): already grayscale; an independent copy is returned.
    - (H, W, 3): BGR channel order, as produced by ``cv2.imdecode``.
    - (H, W, 4): BGRA channel order. The alpha channel is ignored and is
      NOT interpreted as a reliability or exclusion mask; reliability must
      be supplied separately through ``exclusion_mask``.

    Color images use OpenCV's luminance weights
    (0.299 R + 0.587 G + 0.114 B). Spatial size and pixel coordinates are
    preserved, no resizing is done and the input is never modified.

    Raises:
        TypeError: if ``image`` is not a NumPy array or its dtype is not uint8.
        ValueError: if it is empty, not 2D/3D, or has a channel count other
            than 3 or 4.
    """
    if not isinstance(image, np.ndarray):
        raise TypeError(f"Expected a NumPy ndarray, got {type(image).__name__}")
    if image.dtype != np.uint8:
        raise TypeError(f"Expected dtype uint8, got {image.dtype}")
    if image.ndim not in (2, 3):
        raise ValueError(
            f"Expected shape (H, W), (H, W, 3) or (H, W, 4), got {image.shape}"
        )
    if image.size == 0:
        raise ValueError(f"Expected a nonempty image, got shape {image.shape}")

    if image.ndim == 2:
        return image.copy()

    channels = image.shape[2]
    if channels not in _COLOR_CONVERSIONS:
        raise ValueError(
            f"Expected 3 (BGR) or 4 (BGRA) channels, got {channels}"
        )
    # cvtColor reads the input and allocates a fresh output array.
    gray = cv2.cvtColor(np.ascontiguousarray(image), _COLOR_CONVERSIONS[channels])
    return np.array(gray, dtype=np.uint8, copy=True)
