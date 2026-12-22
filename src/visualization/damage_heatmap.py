"""Damage heatmap: where the localized damage is and how dense it is.

The app calls ``damage_heatmap(image, damage_mask, exclusion_mask)`` through
``src.integration.damage_view``. It is drawn only from the localizer's damage
mask, never from quality metrics, so it shows detected damage and not ridge
clarity (the quality heatmap in ``heatmap.py`` does that).

* Color: the fraction of damaged pixels in a (2r+1) x (2r+1) window around
  each pixel, with r = ``CLARITY_RADIUS`` (the same neighbourhood the quality
  metrics use). Yellow is sparse damage, dark red is dense damage. Pixels
  with no damage in their window keep the plain grayscale fingerprint.
* Outline: the border of the exclusion mask (the pixels removed from
  matching) is drawn in cyan, so excluded regions stand out from damage that
  is restored but still matched.
"""

from __future__ import annotations

import cv2
import numpy as np
from matplotlib import colormaps

from src.common.contracts import Gray, Mask
from src.quality.metrics import CLARITY_RADIUS

DAMAGE_CMAP = "YlOrRd"
EXCLUSION_RGB = (0, 200, 255)
MAX_ALPHA = 0.65
MIN_ALPHA = 0.25


def _check(image: Gray, damage_mask: Mask, exclusion_mask: Mask) -> None:
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
        raise TypeError("image must be a uint8 NumPy array")
    if image.ndim != 2 or image.size == 0:
        raise ValueError(f"image must be a nonempty 2D (H, W) array, got shape {image.shape}")
    for name, mask in (("damage_mask", damage_mask), ("exclusion_mask", exclusion_mask)):
        if not isinstance(mask, np.ndarray) or mask.dtype != np.bool_:
            raise TypeError(f"{name} must be a bool NumPy array")
        if mask.shape != image.shape:
            raise ValueError(f"{name} shape {mask.shape} does not match image shape {image.shape}")


def damage_density(damage_mask: Mask, radius: int = CLARITY_RADIUS) -> np.ndarray:
    """Fraction of damaged pixels in each pixel's (2r+1)^2 window, float32 in [0, 1].

    Windows are cut at the image border (only in-image pixels are counted).
    """
    if radius < 1:
        raise ValueError("radius must be at least 1")
    size = (2 * radius + 1, 2 * radius + 1)
    damaged = cv2.boxFilter(damage_mask.astype(np.float32), -1, size, normalize=False,
                            borderType=cv2.BORDER_CONSTANT)
    inside = cv2.boxFilter(np.ones(damage_mask.shape, np.float32), -1, size, normalize=False,
                           borderType=cv2.BORDER_CONSTANT)
    return np.clip(damaged / inside, 0.0, 1.0).astype(np.float32)


def exclusion_outline(exclusion_mask: Mask) -> Mask:
    """Pixels of the exclusion mask that touch a non-excluded pixel or the border."""
    if not exclusion_mask.any():
        return np.zeros(exclusion_mask.shape, np.bool_)
    padded = np.pad(exclusion_mask.astype(np.uint8), 1, constant_values=0)
    eroded = cv2.erode(padded, np.ones((3, 3), np.uint8))[1:-1, 1:-1].astype(bool)
    return exclusion_mask & ~eroded


def damage_heatmap(image: Gray, damage_mask: Mask, exclusion_mask: Mask) -> np.ndarray:
    """Return an RGB uint8 (H, W, 3) damage heatmap aligned with ``image``."""
    _check(image, damage_mask, exclusion_mask)
    density = damage_density(damage_mask)
    base = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB).astype(np.float32)
    colors = colormaps[DAMAGE_CMAP](0.25 + 0.75 * density)[..., :3].astype(np.float32) * 255.0
    alpha = np.where(density > 0, MIN_ALPHA + (MAX_ALPHA - MIN_ALPHA) * density, 0.0)[..., None]
    rgb = base * (1.0 - alpha) + colors * alpha
    rgb[exclusion_outline(exclusion_mask)] = EXCLUSION_RGB
    return np.ascontiguousarray(np.clip(rgb.round(), 0, 255).astype(np.uint8))
