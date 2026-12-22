"""Optional hook for Person 5's damage heatmap; nothing is drawn or guessed here.

Expected Person 5 API (not yet in the repository)::

    # src/visualization/damage_heatmap.py
    def damage_heatmap(image: Gray, damage_mask: Mask, exclusion_mask: Mask) -> NDArray[np.uint8]:
        '''Return an RGB uint8 (H, W, 3) overlay aligned with ``image``.'''

When the module or function is missing, or when there is no localized
damage mask, the outcome is UNAVAILABLE with a reason. A quality heatmap is
never substituted: quality maps describe ridge clarity, not detected damage.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from importlib import import_module

import numpy as np
from numpy.typing import NDArray

from src.common.contracts import Gray, Mask
from src.integration.models import Availability, StageStatus

DAMAGE_HEATMAP_MODULE = "src.visualization.damage_heatmap"
DAMAGE_HEATMAP_FUNCTION = "damage_heatmap"


@dataclass(frozen=True, eq=False)
class DamageHeatmapOutcome:
    status: StageStatus
    overlay: NDArray[np.uint8] | None = field(default=None, repr=False)


def _provider():
    try:
        module = import_module(DAMAGE_HEATMAP_MODULE)
    except ModuleNotFoundError as error:
        if error.name in (DAMAGE_HEATMAP_MODULE, "src.visualization"):
            return None
        raise
    function = getattr(module, DAMAGE_HEATMAP_FUNCTION, None)
    return function if callable(function) else None


def render_damage_heatmap(image: Gray, damage_mask: Mask | None, exclusion_mask: Mask) -> DamageHeatmapOutcome:
    """Call Person 5's damage heatmap for a localized damage mask, if both exist."""
    if damage_mask is None or not damage_mask.any():
        return DamageHeatmapOutcome(StageStatus(
            Availability.UNAVAILABLE, "No damage localization is available to draw a damage heatmap."))
    try:
        provider = _provider()
    except Exception as error:
        return DamageHeatmapOutcome(StageStatus(
            Availability.FAILED, f"The damage heatmap module could not be loaded ({type(error).__name__})."))
    if provider is None:
        return DamageHeatmapOutcome(StageStatus(
            Availability.UNAVAILABLE, "The damage heatmap module is not available yet."))
    try:
        overlay = provider(np.array(image, np.uint8, copy=True), np.array(damage_mask, bool, copy=True),
                           np.array(exclusion_mask, bool, copy=True))
    except Exception as error:
        return DamageHeatmapOutcome(StageStatus(
            Availability.FAILED, f"Damage heatmap generation failed ({type(error).__name__})."))
    if (not isinstance(overlay, np.ndarray) or overlay.dtype != np.uint8
            or overlay.shape != (*image.shape, 3)):
        return DamageHeatmapOutcome(StageStatus(
            Availability.FAILED, "The damage heatmap module returned an invalid overlay."))
    frozen = np.frombuffer(overlay.tobytes(), np.uint8).reshape(overlay.shape)
    return DamageHeatmapOutcome(StageStatus(Availability.AVAILABLE), frozen)
