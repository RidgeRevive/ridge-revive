"""Shared NumPy boundary for classification, restoration and matching."""
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

Gray = NDArray[np.uint8]
Mask = NDArray[np.bool_]


class DamageType(StrEnum):
    CLEAN = "clean"
    BLUR = "blur"
    NOISE = "noise"
    SCRATCH = "scratch"
    PARTIAL_MISSING = "partial_missing"
    LOW_CONTRAST = "low_contrast"


class Severity(StrEnum):
    NONE = "none"
    MILD = "mild"
    MODERATE = "moderate"
    SEVERE = "severe"


def _snapshot(array, dtype, shape=None):
    if not isinstance(array, np.ndarray) or array.dtype != dtype:
        raise TypeError(f"Expected ndarray with dtype {dtype}")
    if array.ndim != 2 or not array.size or (shape is not None and array.shape != shape):
        raise ValueError("Expected nonempty H x W array aligned with input")
    return np.frombuffer(array.tobytes(), dtype=dtype).reshape(array.shape)


@dataclass(frozen=True, eq=False)
class RestorationRequest:
    image: Gray
    damage_type: DamageType
    severity: Severity
    damage_mask: Mask | None
    exclusion_mask: Mask

    def __post_init__(self):
        if not isinstance(self.damage_type, DamageType) or not isinstance(self.severity, Severity):
            raise TypeError("Use DamageType and Severity members")
        if (self.damage_type == DamageType.CLEAN) != (self.severity == Severity.NONE):
            raise ValueError("Only clean images have severity none")
        image = _snapshot(self.image, np.uint8)
        excluded = _snapshot(self.exclusion_mask, np.bool_, image.shape)
        damage = self.damage_mask
        if damage is not None:
            damage = _snapshot(damage, np.bool_, image.shape)
        if self.damage_type in (DamageType.PARTIAL_MISSING, DamageType.SCRATCH):
            if damage is None or not damage.any():
                excluded = np.ones_like(excluded)
            else:
                excluded = excluded | damage
        object.__setattr__(self, "image", image)
        object.__setattr__(self, "damage_mask", damage)
        object.__setattr__(self, "exclusion_mask", _snapshot(excluded, np.bool_))


@dataclass(frozen=True, eq=False)
class RestorationResult:
    request: RestorationRequest
    restored: Gray
    exclusion_mask: Mask

    def __post_init__(self):
        if not isinstance(self.request, RestorationRequest):
            raise TypeError("Expected a RestorationRequest")
        original = self.request.image
        image = _snapshot(self.restored, np.uint8, original.shape)
        extra = _snapshot(self.exclusion_mask, np.bool_, original.shape)
        excluded = self.request.exclusion_mask | extra
        safe = np.where(excluded, original, image)
        object.__setattr__(self, "restored", _snapshot(safe, np.uint8))
        object.__setattr__(self, "exclusion_mask", _snapshot(excluded, np.bool_))

    def matching_mask(self) -> Mask:
        valid = ~self.exclusion_mask
        if not valid.any():
            raise ValueError("No verified region available for matching")
        return valid


class Restorer(Protocol):
    def restore(self, request: RestorationRequest) -> RestorationResult: ...
