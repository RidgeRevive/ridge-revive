"""Mask-aware min-max intensity normalization."""
import numpy as np

from src.common.contracts import Gray, Mask


def _validate(image: np.ndarray, exclusion_mask: np.ndarray) -> None:
    if not isinstance(image, np.ndarray):
        raise TypeError(f"Expected image as a NumPy ndarray, got {type(image).__name__}")
    if image.dtype != np.uint8:
        raise TypeError(f"Expected image dtype uint8, got {image.dtype}")
    if image.ndim != 2:
        raise ValueError(f"Expected a 2D (H, W) grayscale image, got shape {image.shape}")
    if image.size == 0:
        raise ValueError(f"Expected a nonempty image, got shape {image.shape}")
    if not isinstance(exclusion_mask, np.ndarray):
        raise TypeError(
            f"Expected exclusion_mask as a NumPy ndarray, got {type(exclusion_mask).__name__}"
        )
    if exclusion_mask.dtype != np.bool_:
        raise TypeError(
            f"Expected exclusion_mask dtype bool, got {exclusion_mask.dtype}; "
            "convert OpenCV masks with mask != 0"
        )
    if exclusion_mask.shape != image.shape:
        raise ValueError(
            f"exclusion_mask shape {exclusion_mask.shape} does not match "
            f"image shape {image.shape}"
        )


def normalize_image(image: Gray, exclusion_mask: Mask) -> Gray:
    """Stretch verified pixels to the full 0-255 range.

    ``exclusion_mask`` is a bool (H, W) array aligned with ``image`` where
    True marks excluded/unreliable pixels and False marks verified pixels.
    The minimum and maximum are computed from verified pixels only, and only
    verified pixels are rescaled::

        out = round((value - min) * 255 / (max - min))

    Arithmetic is done in float64; results are rounded half-to-even
    (``np.rint``) and clipped to [0, 255] before casting back to uint8.
    Excluded pixels keep their original values exactly. Reliability is never
    inferred from intensity and no new detail is synthesized.

    If every pixel is excluded, or verified pixels share a single intensity
    (including the case of one verified pixel), an unchanged copy is returned.

    The inputs are never modified (read-only arrays are accepted) and the
    result is a new uint8 array with the same shape as ``image``.

    Raises:
        TypeError: for non-array inputs, a non-uint8 image or a non-bool mask.
        ValueError: for an empty or non-2D image, or a mask shape mismatch.
    """
    _validate(image, exclusion_mask)

    output = image.copy()
    verified = ~exclusion_mask
    if not verified.any():
        return output

    values = image[verified].astype(np.float64)
    low = values.min()
    high = values.max()
    if high == low:
        return output

    # Multiply before dividing so exact .5 results stay exact in float64.
    scaled = (values - low) * 255.0 / (high - low)
    output[verified] = np.clip(np.rint(scaled), 0, 255).astype(np.uint8)
    return output
