"""Binary morphology for segmentation masks.

All operations take and return bool (H, W) masks and use a centered square
``kernel_size`` x ``kernel_size`` structuring element (positive odd size).
Pixels outside the image never influence the result: dilation treats them
as False and erosion as True, so opening never grows and closing never
shrinks a mask, even at the borders. Image intensities are never read or
changed, so ridges cannot be altered or synthesized here.
"""
import numpy as np

from src.common.contracts import Mask
from src.restoration.masking import expand_exclusion_mask


def dilate_mask(mask: Mask, kernel_size: int = 3) -> Mask:
    """True wherever any pixel of the centered square footprint is True."""
    return expand_exclusion_mask(mask, kernel_size)


def erode_mask(mask: Mask, kernel_size: int = 3) -> Mask:
    """True only where every in-image pixel of the footprint is True."""
    # Duality: erosion is the complement of dilating the complement. The
    # zero border of the dilation acts as a True border for the erosion.
    return ~dilate_mask(~_checked(mask), kernel_size)


def open_mask(mask: Mask, kernel_size: int = 3) -> Mask:
    """Erode then dilate: removes True specks smaller than the kernel."""
    return dilate_mask(erode_mask(mask, kernel_size), kernel_size)


def close_mask(mask: Mask, kernel_size: int = 3) -> Mask:
    """Dilate then erode: fills False gaps smaller than the kernel."""
    return erode_mask(dilate_mask(mask, kernel_size), kernel_size)


def refine_foreground(
    foreground: Mask,
    exclusion_mask: Mask,
    kernel_size: int = 5,
) -> Mask:
    """Smooth a foreground mask and keep excluded pixels out of it.

    Applies closing (fills small holes between ridge blocks) followed by
    opening (removes isolated specks). Excluded pixels are removed from the
    foreground first and handled like the image border in every primitive:
    dilation treats them as False, so they never spread foreground, and
    erosion treats them as True, so they never carve into eligible
    foreground. Exclusions are re-applied after each primitive. Eligible
    outputs therefore depend only on eligible foreground values, and an
    excluded pixel is never marked as foreground.

    Raises:
        TypeError: for non-bool masks or an invalid kernel size type.
        ValueError: for empty, non-2D or misaligned masks, or a kernel size
            that is not a positive odd integer.
    """
    _checked(foreground)
    _checked(exclusion_mask)
    if exclusion_mask.shape != foreground.shape:
        raise ValueError(
            f"exclusion_mask shape {exclusion_mask.shape} does not match "
            f"foreground shape {foreground.shape}"
        )
    allowed = ~exclusion_mask

    def dilate(mask: Mask) -> Mask:
        return dilate_mask(mask & allowed, kernel_size) & allowed

    def erode(mask: Mask) -> Mask:
        return erode_mask(mask | exclusion_mask, kernel_size) & allowed

    closed = erode(dilate(foreground & allowed))
    return dilate(erode(closed))


def _checked(mask: Mask) -> Mask:
    """Validate a bool (H, W) mask before complementing it."""
    if not isinstance(mask, np.ndarray):
        raise TypeError(f"Expected mask as a NumPy ndarray, got {type(mask).__name__}")
    if mask.dtype != np.bool_:
        raise TypeError(f"Expected mask dtype bool, got {mask.dtype}")
    if mask.ndim != 2 or mask.size == 0:
        raise ValueError(f"Expected a nonempty 2D (H, W) mask, got shape {mask.shape}")
    return mask
