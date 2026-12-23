"""Validated classification output at the shared module boundary."""

from dataclasses import dataclass

import numpy as np

from src.common.contracts import DamageType, Mask, RestorationRequest, Severity


def _mask_copy(mask: Mask | None, shape: tuple[int, int], name: str) -> Mask | None:
    if mask is None:
        return None
    if not isinstance(mask, np.ndarray) or mask.dtype != np.bool_:
        raise TypeError(f"{name} must be a bool ndarray")
    if mask.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    copied = np.array(mask, dtype=np.bool_, copy=True, order="C")
    copied.flags.writeable = False
    return copied


@dataclass(frozen=True, eq=False)
class DamagePrediction:
    """A classifier prediction ready to become a restoration request.

    ``exclusion_mask`` is always required. When a scratch or missing region
    cannot be localized, use :meth:`unlocalized`; it blocks matching instead
    of pretending that the whole image is verified. ``needs_review`` marks a
    label that could not be decided automatically and also blocks matching.
    """

    damage_type: DamageType
    severity: Severity
    damage_mask: Mask | None
    exclusion_mask: Mask
    confidence: float
    needs_review: bool = False
    # Optional softmax output for every damage class, most probable first:
    # ((DamageType, probability), ...). None when the classifier did not supply it.
    probabilities: tuple | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.damage_type, DamageType):
            raise TypeError("damage_type must be a DamageType")
        if not isinstance(self.severity, Severity):
            raise TypeError("severity must be a Severity")
        if (self.damage_type == DamageType.CLEAN) != (self.severity == Severity.NONE):
            raise ValueError("Only clean predictions may have severity none")
        if isinstance(self.confidence, bool) or not isinstance(
            self.confidence, (int, float, np.integer, np.floating)
        ):
            raise TypeError("confidence must be numeric")
        confidence = float(self.confidence)
        if not np.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")
        if not isinstance(self.exclusion_mask, np.ndarray):
            raise TypeError("exclusion_mask must be a bool ndarray")
        shape = self.exclusion_mask.shape
        if len(shape) != 2 or not all(shape):
            raise ValueError("masks must be nonempty H x W arrays")
        if not isinstance(self.needs_review, (bool, np.bool_)):
            raise TypeError("needs_review must be a bool")
        excluded = _mask_copy(self.exclusion_mask, shape, "exclusion_mask")
        damage = _mask_copy(self.damage_mask, shape, "damage_mask")
        if self.needs_review:
            # The label could not be decided automatically: nothing is
            # verified until a person reviews the image.
            excluded = np.ones(shape, dtype=np.bool_)
            excluded.flags.writeable = False
        elif self.damage_type in (DamageType.SCRATCH, DamageType.PARTIAL_MISSING):
            if damage is None or not damage.any():
                excluded = np.ones(shape, dtype=np.bool_)
                excluded.flags.writeable = False
            else:
                merged = np.asarray(excluded | damage, dtype=np.bool_)
                merged.flags.writeable = False
                excluded = merged
        if self.probabilities is not None:
            pairs = []
            for item in self.probabilities:
                label, value = item
                if not isinstance(label, DamageType):
                    raise TypeError("probabilities must pair a DamageType with a value")
                value = float(value)
                if not np.isfinite(value) or not 0.0 <= value <= 1.0:
                    raise ValueError("probabilities must be between 0 and 1")
                pairs.append((label, value))
            object.__setattr__(self, "probabilities", tuple(sorted(pairs, key=lambda pair: -pair[1])))
        object.__setattr__(self, "damage_mask", damage)
        object.__setattr__(self, "exclusion_mask", excluded)
        object.__setattr__(self, "confidence", confidence)
        object.__setattr__(self, "needs_review", bool(self.needs_review))

    @classmethod
    def unlocalized(
        cls,
        shape: tuple[int, int],
        damage_type: DamageType,
        severity: Severity,
        confidence: float,
        needs_review: bool = False,
        probabilities: tuple | None = None,
    ) -> "DamagePrediction":
        """Build a prediction when the model has no localization head.

        ``needs_review`` marks a label the classifier could not decide; the
        whole image then stays excluded until a person reviews it.
        """
        if len(shape) != 2 or not all(isinstance(v, int) and v > 0 for v in shape):
            raise ValueError("shape must contain positive height and width")
        # Scratch and missing areas are unsafe without localization. Other
        # labels may still be restored globally, so they begin fully verified.
        unsafe = damage_type in (DamageType.SCRATCH, DamageType.PARTIAL_MISSING)
        return cls(
            damage_type,
            severity,
            None,
            np.full(shape, unsafe, dtype=np.bool_),
            confidence,
            needs_review,
            probabilities,
        )

    def to_request(self, image: np.ndarray) -> RestorationRequest:
        """Attach the prediction to the exact image that will be restored."""
        if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
            raise TypeError("image must be a grayscale uint8 ndarray")
        if image.shape != self.exclusion_mask.shape:
            raise ValueError("image and prediction masks must be aligned")
        return RestorationRequest(
            image,
            self.damage_type,
            self.severity,
            self.damage_mask,
            self.exclusion_mask,
        )
