"""Mask-aware global histogram equalization and CLAHE.

Both functions read verified pixels only (``exclusion_mask`` False): every
histogram is built from verified pixels and only verified pixels are
remapped. Excluded pixels keep their original values, so changing them can
never affect verified outputs and no new exclusions need to be propagated.
Rounding is half-to-even (``np.rint``), as in ``normalize_image``.
"""
import math

import numpy as np

from src.common.contracts import Gray, Mask
from src.preprocessing.normalization import _validate

_LEVELS = 256


def equalize_histogram(image: Gray, exclusion_mask: Mask) -> Gray:
    """Globally equalize verified pixels using the normalized CDF.

    With ``n`` verified pixels, cumulative histogram ``cdf`` and
    ``cdf_min`` the CDF value of the darkest verified intensity::

        lut[v] = round((cdf[v] - cdf_min) * 255 / (n - cdf_min))

    The darkest verified intensity maps to 0 and the brightest to 255.
    If every pixel is excluded or verified pixels share a single intensity,
    an unchanged copy is returned.

    Raises:
        TypeError, ValueError: as ``normalize_image`` for invalid inputs.
    """
    _validate(image, exclusion_mask)

    output = image.copy()
    verified = ~exclusion_mask
    values = image[verified]
    if values.size == 0:
        return output

    cdf = np.cumsum(np.bincount(values, minlength=_LEVELS))
    total = int(values.size)
    cdf_min = int(cdf[values.min()])
    if cdf_min == total:
        return output

    # Integer numerator, then one division: exact halves stay exact.
    lut = np.rint((cdf - cdf_min) * 255.0 / (total - cdf_min))
    output[verified] = np.clip(lut, 0, 255).astype(np.uint8)[values]
    return output


def _validate_clahe_params(clip_limit: float, tile_grid_size: tuple[int, int]) -> None:
    if isinstance(clip_limit, (bool, np.bool_)) or not isinstance(
        clip_limit, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"Expected a numeric clip_limit, got {type(clip_limit).__name__}")
    try:
        clip_value = float(clip_limit)
    except OverflowError:
        # Huge Python ints cannot become floats; avoid echoing their digits.
        raise ValueError("clip_limit is too large to be represented as a float") from None
    if not math.isfinite(clip_value) or clip_value <= 0:
        raise ValueError(f"clip_limit must be finite and positive, got {clip_value}")
    if not isinstance(tile_grid_size, (tuple, list)) or len(tile_grid_size) != 2:
        raise TypeError("Expected tile_grid_size as a (columns, rows) pair")
    for size in tile_grid_size:
        if isinstance(size, (bool, np.bool_)) or not isinstance(size, (int, np.integer)):
            raise TypeError(f"Expected integer tile counts, got {type(size).__name__}")
        if size < 1:
            raise ValueError(f"Tile counts must be positive, got {tuple(tile_grid_size)}")


def _tile_luts(histograms: np.ndarray, clip_limit: float) -> np.ndarray:
    """Clip, redistribute and integrate per-tile histograms into uint8 LUTs."""
    counts = histograms.sum(axis=1)
    # From clip_limit 256 on, the bin limit reaches n and nothing is clipped,
    # so capping there changes no result but keeps the int64 cast in range.
    clip_limit = min(clip_limit, float(_LEVELS))
    limits = np.maximum((clip_limit * counts / _LEVELS).astype(np.int64), 1)

    clipped = np.maximum(histograms - limits[:, None], 0).sum(axis=1)
    histograms = np.minimum(histograms, limits[:, None])
    batch, residual = np.divmod(clipped, _LEVELS)
    histograms += batch[:, None]
    for tile in np.flatnonzero(residual):
        # Spread the remainder evenly, one count per bin, as OpenCV does.
        step = max(_LEVELS // int(residual[tile]), 1)
        histograms[tile, np.arange(0, _LEVELS, step)[: residual[tile]]] += 1

    identity = np.arange(_LEVELS, dtype=np.float64)
    safe_counts = np.maximum(counts, 1)[:, None]
    luts = np.rint(np.cumsum(histograms, axis=1) * 255.0 / safe_counts)
    luts = np.where(counts[:, None] > 0, luts, identity)
    return np.clip(luts, 0, 255).astype(np.int64)


def _interpolation(length: int, tiles: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Neighbouring tile indices and exact integer weights along one axis.

    Pixel ``p`` sits at tile coordinate ``p * tiles / length - 1/2``, i.e.
    ``(2 * p * tiles - length) / (2 * length)``. Returns the clamped lower and
    upper tile indices, the weight numerator of the upper tile and the shared
    denominator ``2 * length``.
    """
    denominator = 2 * length
    numerator = 2 * np.arange(length, dtype=np.int64) * tiles - length
    low = numerator // denominator  # floor division, also for negatives
    weight = numerator - low * denominator
    return np.clip(low, 0, tiles - 1), np.clip(low + 1, 0, tiles - 1), weight, denominator


def apply_clahe(
    image: Gray,
    exclusion_mask: Mask,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> Gray:
    """Contrast Limited Adaptive Histogram Equalization over verified pixels.

    The image is split into ``tile_grid_size = (columns, rows)`` tiles (the
    OpenCV order); pixel ``(y, x)`` belongs to tile
    ``(y * rows // H, x * columns // W)``, so tiles differ by at most one
    pixel and no padding is read. Tile counts larger than the image are
    reduced to the image size. For each tile, using verified pixels only:

    1. Build the histogram of its ``n`` verified pixels.
    2. Clip every bin at ``max(int(clip_limit * n / 256), 1)``.
    3. Redistribute the clipped excess uniformly over all 256 bins; the
       remainder adds one count to evenly spaced bins starting at 0.
    4. ``lut[v] = round(cdf[v] * 255 / n)``.

    Each verified pixel is mapped through the four nearest tile LUTs and
    bilinearly interpolated between tile centres (edge tiles are clamped).
    The blend uses exact integer arithmetic, so exact .5 results always round
    half-to-even regardless of tile size.
    A tile without verified pixels falls back to the identity LUT, so it
    leaves intensities unchanged and pulls interpolated neighbours toward
    their original values rather than inventing contrast.

    Without exclusions and with tile sizes that divide the image, the result
    matches ``cv2.createCLAHE`` up to one gray level of float rounding.
    A fully excluded image returns an unchanged copy. Note that, as in
    OpenCV, a constant tile is still remapped by the redistributed histogram.

    Raises:
        TypeError, ValueError: as ``normalize_image`` for invalid image or
            mask, and for a non-positive or non-finite ``clip_limit`` or an
            invalid ``tile_grid_size``.
    """
    _validate(image, exclusion_mask)
    _validate_clahe_params(clip_limit, tile_grid_size)

    output = image.copy()
    verified = ~exclusion_mask
    if not verified.any():
        return output

    height, width = image.shape
    columns = min(int(tile_grid_size[0]), width)
    rows = min(int(tile_grid_size[1]), height)

    row_tile = np.arange(height) * rows // height
    col_tile = np.arange(width) * columns // width
    tile_index = row_tile[:, None] * columns + col_tile[None, :]
    keys = (tile_index * _LEVELS + image)[verified]
    histograms = np.bincount(keys, minlength=rows * columns * _LEVELS)
    luts = _tile_luts(histograms.reshape(rows * columns, _LEVELS), float(clip_limit))
    luts = luts.reshape(rows, columns, _LEVELS)

    y1, y2, wy, dy = _interpolation(height, rows)
    x1, x2, wx, dx = _interpolation(width, columns)
    ys, xs = np.nonzero(verified)
    values = image[ys, xs]
    y1, y2, wy = y1[ys], y2[ys], wy[ys]
    x1, x2, wx = x1[xs], x2[xs], wx[xs]

    # Exact integer bilinear blend scaled by dx * dy = 4 * H * W. The largest
    # numerator is 255 * 4 * H * W, far below the int64 limit for any image.
    top = luts[y1, x1, values] * (dx - wx) + luts[y1, x2, values] * wx
    bottom = luts[y2, x1, values] * (dx - wx) + luts[y2, x2, values] * wx
    blended = top * (dy - wy) + bottom * wy
    output[ys, xs] = _round_half_even(blended, dx * dy).astype(np.uint8)
    return output


def _round_half_even(numerator: np.ndarray, denominator: int) -> np.ndarray:
    """Round nonnegative ``numerator / denominator`` half-to-even in integers."""
    quotient, remainder = np.divmod(numerator, denominator)
    twice = 2 * remainder
    round_up = (twice > denominator) | ((twice == denominator) & (quotient % 2 == 1))
    return quotient + round_up
