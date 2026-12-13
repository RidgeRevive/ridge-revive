"""Mask-safe Gaussian and median filtering.

Each call is one filter pass over a centered ``kernel_size`` square. Any
output whose footprint touches an excluded pixel is uncertain, so the
exclusion mask is grown with ``expand_exclusion_mask`` and the original
input value is restored at every excluded pixel. Outputs that stay
eligible were computed from verified pixels only, so nothing is
synthesized and excluded values can never leak into them.

Borders use BORDER_REPLICATE (``cv2.medianBlur`` always does); replicated
pixels are copies of in-image pixels inside the same footprint, so the
zero-border mask expansion still covers them. Chain passes by feeding the
returned mask into the next call.
"""
import math

import cv2
import numpy as np

from src.common.contracts import Gray, Mask
from src.preprocessing.normalization import _validate
from src.restoration.masking import expand_exclusion_mask


def _finish(image: np.ndarray, filtered: np.ndarray, excluded: np.ndarray) -> tuple[Gray, Mask]:
    """Restore original values wherever the filter output is uncertain."""
    return np.where(excluded, image, filtered).astype(np.uint8, copy=False), excluded


def gaussian_filter(
    image: Gray,
    exclusion_mask: Mask,
    kernel_size: int = 3,
    sigma: float = 0.0,
) -> tuple[Gray, Mask]:
    """Apply one ``cv2.GaussianBlur`` pass and propagate exclusions.

    ``sigma`` is used for both axes; 0 lets OpenCV derive it from
    ``kernel_size``. Returns ``(processed_image, accumulated_exclusion_mask)``
    as new arrays; the accumulated mask contains every input exclusion.

    Raises:
        TypeError: for an invalid image, mask, kernel size or sigma type.
        ValueError: for misaligned or empty inputs, a kernel size that is not
            a positive odd integer, or a negative or non-finite sigma.
    """
    _validate(image, exclusion_mask)
    if isinstance(sigma, (bool, np.bool_)) or not isinstance(
        sigma, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"Expected a numeric sigma, got {type(sigma).__name__}")
    try:
        sigma_value = float(sigma)
    except OverflowError:
        # Huge Python ints cannot become floats; avoid echoing their digits.
        raise ValueError("sigma is too large to be represented as a float") from None
    if not math.isfinite(sigma_value) or sigma_value < 0:
        raise ValueError(f"sigma must be finite and nonnegative, got {sigma_value}")
    excluded = expand_exclusion_mask(exclusion_mask, kernel_size)

    size = int(kernel_size)
    filtered = cv2.GaussianBlur(
        np.ascontiguousarray(image),
        (size, size),
        sigmaX=sigma_value,
        sigmaY=sigma_value,
        borderType=cv2.BORDER_REPLICATE,
    )
    return _finish(image, filtered, excluded)


def median_filter(
    image: Gray,
    exclusion_mask: Mask,
    kernel_size: int = 3,
) -> tuple[Gray, Mask]:
    """Apply one ``cv2.medianBlur`` pass and propagate exclusions.

    ``kernel_size`` 1 is the identity (OpenCV requires sizes above 1).
    Returns ``(processed_image, accumulated_exclusion_mask)`` as new arrays.

    Raises:
        TypeError, ValueError: as ``gaussian_filter`` for invalid inputs.
    """
    _validate(image, exclusion_mask)
    excluded = expand_exclusion_mask(exclusion_mask, kernel_size)

    size = int(kernel_size)
    if size == 1:
        return image.copy(), excluded
    filtered = cv2.medianBlur(np.ascontiguousarray(image), size)
    return _finish(image, filtered, excluded)
