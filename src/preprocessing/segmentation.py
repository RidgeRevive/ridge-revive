"""Block-based fingerprint foreground segmentation."""
import math

import numpy as np

from src.common.contracts import Gray, Mask
from src.preprocessing.normalization import _validate


def _finite_number(value: float, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"Expected a numeric {name}, got {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"{name} is too large to be represented as a float") from None
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {number}")
    return number


def segment_foreground(
    image: Gray,
    exclusion_mask: Mask,
    block_size: int = 16,
    variance_threshold: float = 100.0,
    min_verified_fraction: float = 0.5,
) -> Mask:
    """Return a bool (H, W) mask where True marks the fingerprint region.

    The image is split into ``block_size`` x ``block_size`` blocks starting at
    the top-left corner; blocks on the right and bottom borders are smaller
    and nothing outside the image is read. For each block, using verified
    pixels only (``exclusion_mask`` False):

    - The block is *supported* if it has at least 2 verified pixels and at
      least ``min_verified_fraction`` of its in-image pixels are verified.
    - Its population variance of verified intensities is compared with
      ``variance_threshold`` (in squared gray levels; 100 means a standard
      deviation of 10). Ridged regions vary strongly; flat background,
      including constant images, does not.

    A block is foreground only if it is supported and its variance is
    strictly greater than the threshold. Excluded pixels are always False,
    so segmentation never makes an excluded pixel eligible again, and
    excluded intensities never influence the result. The image itself is
    not modified; only a new mask is returned.

    Raises:
        TypeError: for invalid image, mask or parameter types.
        ValueError: for misaligned or empty inputs, ``block_size`` below 2,
            a negative or non-finite threshold, or a fraction outside (0, 1].
    """
    _validate(image, exclusion_mask)
    if isinstance(block_size, (bool, np.bool_)) or not isinstance(block_size, (int, np.integer)):
        raise TypeError(f"Expected an integer block_size, got {type(block_size).__name__}")
    if block_size < 2:
        raise ValueError(f"block_size must be at least 2, got {block_size}")
    threshold = _finite_number(variance_threshold, "variance_threshold")
    if threshold < 0:
        raise ValueError(f"variance_threshold must be nonnegative, got {threshold}")
    fraction = _finite_number(min_verified_fraction, "min_verified_fraction")
    if not 0 < fraction <= 1:
        raise ValueError(f"min_verified_fraction must be in (0, 1], got {fraction}")

    height, width = image.shape
    size = int(block_size)
    rows, columns = -(-height // size), -(-width // size)
    padded_shape = (rows * size, columns * size)

    def blocks(array: np.ndarray) -> np.ndarray:
        """Zero-pad to whole blocks and sum each block exactly in int64."""
        padded = np.zeros(padded_shape, np.int64)
        padded[:height, :width] = array
        return padded.reshape(rows, size, columns, size).sum(axis=(1, 3))

    verified = ~exclusion_mask
    values = np.where(verified, image, 0).astype(np.int64)
    area = blocks(np.ones(image.shape, np.int64))
    count = blocks(verified)
    total = blocks(values)
    squares = blocks(values * values)

    # Compare the ratio itself: fraction * area can round up (0.56 * 100 is
    # 56.000000000000007), while count / area rounds to the same float as an
    # equal fraction literal.
    supported = (count >= 2) & (count / area >= fraction)
    # Population variance = (n * sum(x^2) - sum(x)^2) / n^2, numerator exact.
    safe_count = np.maximum(count, 1)
    variance = (count * squares - total * total) / (safe_count * safe_count)
    foreground_blocks = supported & (variance > threshold)

    foreground = np.repeat(np.repeat(foreground_blocks, size, axis=0), size, axis=1)
    return foreground[:height, :width] & verified
