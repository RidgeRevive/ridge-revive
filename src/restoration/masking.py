"""Exclusion-mask propagation for neighbourhood filters."""
import cv2
import numpy as np

from src.common.contracts import Mask


def expand_exclusion_mask(mask: Mask, kernel_size: int) -> Mask:
    """Grow ``mask`` to cover the footprint of one centered square filter pass.

    ``mask`` is a bool (H, W) array where True marks excluded/unreliable
    pixels. A centered ``kernel_size`` x ``kernel_size`` filter reads every
    pixel within ``kernel_size // 2`` rows and columns of its output pixel,
    so any output whose footprint touches an excluded pixel is excluded too.
    This is a binary dilation with a square kernel; pixels outside the image
    count as not excluded (constant zero border). Existing exclusions are
    always kept. Call once per filter pass: two 3x3 passes equal one 5x5.

    This helper applies only to centered square footprints; other filter
    shapes need their own propagation.

    Returns a new bool array; the input (read-only or non-contiguous views
    included) is never modified.

    Raises:
        TypeError: for a non-array or non-bool mask, or a non-integer size.
        ValueError: for an empty or non-2D mask, or a size that is not a
            positive odd integer.
    """
    if not isinstance(mask, np.ndarray):
        raise TypeError(f"Expected mask as a NumPy ndarray, got {type(mask).__name__}")
    if mask.dtype != np.bool_:
        raise TypeError(
            f"Expected mask dtype bool, got {mask.dtype}; convert OpenCV masks with mask != 0"
        )
    if mask.ndim != 2:
        raise ValueError(f"Expected a 2D (H, W) mask, got shape {mask.shape}")
    if mask.size == 0:
        raise ValueError(f"Expected a nonempty mask, got shape {mask.shape}")
    if isinstance(kernel_size, (bool, np.bool_)) or not isinstance(kernel_size, (int, np.integer)):
        raise TypeError(f"Expected an integer kernel_size, got {type(kernel_size).__name__}")
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError(f"kernel_size must be a positive odd integer, got {kernel_size}")

    if kernel_size == 1:
        return mask.copy()

    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    dilated = cv2.dilate(
        np.ascontiguousarray(mask, dtype=np.uint8),
        kernel,
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return dilated != 0
