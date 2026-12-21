"""Deterministic synthetic fingerprint damage for classifier training."""

from dataclasses import dataclass

import cv2
import numpy as np

from src.common.contracts import DamageType, RestorationRequest, Severity


_STRENGTH = {Severity.MILD: 0, Severity.MODERATE: 1, Severity.SEVERE: 2}


def _validate_image(image: np.ndarray) -> np.ndarray:
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
        raise TypeError("image must be a uint8 ndarray")
    if image.ndim != 2 or not image.size:
        raise ValueError("image must be a nonempty grayscale H x W array")
    return np.array(image, copy=True, order="C")


@dataclass(frozen=True, eq=False)
class SyntheticSample:
    image: np.ndarray
    damage_type: DamageType
    severity: Severity
    damage_mask: np.ndarray | None
    exclusion_mask: np.ndarray

    def request(self) -> RestorationRequest:
        return RestorationRequest(
            self.image,
            self.damage_type,
            self.severity,
            self.damage_mask,
            self.exclusion_mask,
        )


class SyntheticDamageGenerator:
    """Create reproducible labels and masks without touching the source image."""

    def __init__(self, seed: int = 0):
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
            raise TypeError("seed must be an integer")
        self._rng = np.random.default_rng(int(seed))

    def _region(self, shape: tuple[int, int], level: int) -> np.ndarray:
        height, width = shape
        mask = np.zeros(shape, np.uint8)
        center = (
            int(self._rng.integers(max(1, width // 3), max(2, 2 * width // 3 + 1))),
            int(self._rng.integers(max(1, height // 3), max(2, 2 * height // 3 + 1))),
        )
        scale = (0.18, 0.28, 0.40)[level]
        axes = (max(1, int(width * scale)), max(1, int(height * scale)))
        angle = float(self._rng.uniform(0, 180))
        cv2.ellipse(mask, center, axes, angle, 0, 360, 1, -1)
        return mask != 0

    def generate(
        self,
        image: np.ndarray,
        damage_type: DamageType,
        severity: Severity,
    ) -> SyntheticSample:
        source = _validate_image(image)
        if not isinstance(damage_type, DamageType) or not isinstance(severity, Severity):
            raise TypeError("Use DamageType and Severity members")
        if (damage_type == DamageType.CLEAN) != (severity == Severity.NONE):
            raise ValueError("Only clean samples may have severity none")
        empty = np.zeros(source.shape, dtype=np.bool_)
        if damage_type == DamageType.CLEAN:
            return SyntheticSample(source, damage_type, severity, empty, empty.copy())

        level = _STRENGTH[severity]
        mask = self._region(source.shape, level)
        output = source.copy()
        exclusion = empty.copy()

        if damage_type == DamageType.BLUR:
            sigma = (0.8, 1.5, 2.5)[level]
            filtered = cv2.GaussianBlur(source, (0, 0), sigmaX=sigma, sigmaY=sigma)
            output[mask] = filtered[mask]
        elif damage_type == DamageType.NOISE:
            sigma = (8.0, 18.0, 32.0)[level]
            noise = self._rng.normal(0.0, sigma, source.shape)
            noisy = np.clip(np.rint(source.astype(float) + noise), 0, 255).astype(np.uint8)
            output[mask] = noisy[mask]
        elif damage_type == DamageType.LOW_CONTRAST:
            alpha = (0.70, 0.45, 0.25)[level]
            faded = np.clip(np.rint(128 + alpha * (source.astype(float) - 128)), 0, 255)
            output[mask] = faded.astype(np.uint8)[mask]
        elif damage_type == DamageType.SCRATCH:
            mask = np.zeros(source.shape, np.uint8)
            height, width = source.shape
            count, thickness = ((1, 1), (2, 2), (3, 3))[level]
            for _ in range(count):
                start = (int(self._rng.integers(width)), int(self._rng.integers(height)))
                end = (int(self._rng.integers(width)), int(self._rng.integers(height)))
                cv2.line(mask, start, end, 1, thickness, cv2.LINE_8)
            mask = mask != 0
            output[mask] = np.uint8(255 if float(source.mean()) < 128 else 0)
            exclusion = mask.copy()
        elif damage_type == DamageType.PARTIAL_MISSING:
            fill = int(np.median(source))
            output[mask] = np.uint8(fill)
            exclusion = mask.copy()
        else:  # pragma: no cover - every current enum member is handled above
            raise ValueError(f"Unsupported damage type: {damage_type}")

        return SyntheticSample(output, damage_type, severity, mask, exclusion)
