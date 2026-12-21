"""Classical baseline for verified feature extraction outputs."""
from dataclasses import dataclass
from math import isfinite, radians

import numpy as np

from src.features.types import ExtractionResult, FeatureSet
from src.matching.alignment import align
from src.matching.types import MatchResult

_MIN_POINTS = 3


def _candidates(probe: FeatureSet, reference: FeatureSet, distance: float) -> np.ndarray:
    """Mutual nearest neighbors within type, retaining equal-distance ties."""
    a, b = np.asarray(probe.descriptors), np.asarray(reference.descriptors)
    if a.shape[1] != b.shape[1]:
        raise ValueError("Descriptor dimensions must match")
    # Squared Euclidean distances without a three-dimensional difference array.
    d2 = (a * a).sum(axis=1)[:, None] + (b * b).sum(axis=1) - 2 * (a @ b.T)
    left = np.array([p.kind.value for p in probe.minutiae])
    right = np.array([p.kind.value for p in reference.minutiae])
    d2[left[:, None] != right] = np.inf
    keep = ((d2 <= distance ** 2)
            & (d2 <= d2.min(axis=1, keepdims=True) + 1e-12)
            & (d2 <= d2.min(axis=0, keepdims=True) + 1e-12))
    return np.where(keep, np.sqrt(np.maximum(d2, 0)), np.inf)


@dataclass(frozen=True)
class ClassicalMatcher:
    """Compare two mask-verified extraction outputs from FingerprintFeatureExtractor."""

    max_distance: float = 0.65
    position_px: float = 5.0
    angle_deg: float = 30.0
    min_matches: int = 3

    def __post_init__(self):
        for value in (self.max_distance, self.position_px, self.angle_deg):
            if isinstance(value, bool) or not isfinite(value) or value <= 0:
                raise ValueError("Expected finite positive tolerances")
        if self.angle_deg > 180 or self.max_distance > 2:
            raise ValueError("Invalid angle or normalized descriptor distance")
        if type(self.min_matches) is not int or self.min_matches < _MIN_POINTS:
            raise ValueError("At least three matches required")

    def match(self, probe: ExtractionResult, reference: ExtractionResult) -> MatchResult:
        """Return a 0-100 overlap score, not a probability or identity decision."""
        for label, item in (("Probe", probe), ("Reference", reference)):
            if not isinstance(item, ExtractionResult):
                raise TypeError("Expected an ExtractionResult")
            if item.skipped:
                return MatchResult(None, skip_reason=f"{label}: {item.skip_reason}")
            if len(item.features.minutiae) < _MIN_POINTS:
                return MatchResult(None, skip_reason=f"{label}: At least three minutiae required")

        left, right = probe.features, reference.features
        distances = _candidates(left, right, self.max_distance)
        transform, pairs = align(left, right, distances, position_limit=self.position_px,
                                 angle_limit=radians(self.angle_deg))
        if len(pairs) < self.min_matches:
            return MatchResult(0.0)
        similarity = 200.0 * len(pairs) / (len(left.minutiae) + len(right.minutiae))
        return MatchResult(similarity, pairs, transform)
