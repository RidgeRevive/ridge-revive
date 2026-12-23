"""Logistic scoring of geometrically verified fingerprint pairs."""
import json
from dataclasses import dataclass, replace
from math import cos, hypot, log1p, sin
from pathlib import Path

import numpy as np

from src.features.types import ExtractionResult
from src.matching.matcher import ClassicalMatcher
from src.matching.types import MatchResult

_COLUMNS = ("overlap", "log_count", "descriptor_distance", "position_error",
            "angle_agreement", "quality")


def pair_features(probe: ExtractionResult, reference: ExtractionResult):
    """Use the same measurements at training and inference, without identity metadata."""
    result = ClassicalMatcher().match(probe, reference)
    if result.skipped:
        return result, None
    if not result.pairs:
        return result, np.zeros(len(_COLUMNS))

    left, right = probe.features, reference.features
    transform = result.alignment
    c, s = cos(transform.angle), sin(transform.angle)
    rows = []
    for i, j in result.pairs:
        a, b = left.minutiae[i], right.minutiae[j]
        dx = c * a.x - s * a.y + transform.dx - b.x
        dy = s * a.x + c * a.y + transform.dy - b.y
        distance = np.linalg.norm(np.subtract(left.descriptors[i], right.descriptors[j]))
        rows.append((distance, hypot(dx, dy), cos(a.orientation + transform.angle - b.orientation),
                     min(a.quality, b.quality)))
    return result, np.array([result.similarity / 100, log1p(len(rows)), *np.mean(rows, axis=0)])


@dataclass(frozen=True)
class MLMatcher:
    """Fitted coefficients only. Scores are uncalibrated and require validation."""

    weights: tuple[float, ...]
    intercept: float
    threshold: float | None = None
    # Fewest matched minutia pairs a Match needs (0 = score only). On the
    # validation subjects no impostor pair ever had more than 4 matched pairs,
    # while some genuine pairs scored 100 with only 3, so 5 is the smallest
    # value with a margin; it is off by default to keep the reported rates.
    min_pairs: int = 0

    def __post_init__(self):
        if self.threshold is not None and not 0 < self.threshold <= 100:
            raise ValueError("Invalid decision threshold")
        if isinstance(self.min_pairs, bool) or not isinstance(self.min_pairs, int) or self.min_pairs < 0:
            raise ValueError("min_pairs must be a non-negative integer")
        if len(self.weights) != len(_COLUMNS) or not np.isfinite((*self.weights, self.intercept)).all():
            raise ValueError("Invalid logistic model parameters")

    def match(self, probe: ExtractionResult, reference: ExtractionResult) -> MatchResult:
        result, values = pair_features(probe, reference)
        if not result.pairs:
            return result
        logit = np.dot(values, self.weights) + self.intercept
        return replace(result, similarity=float(100 * np.exp(-np.logaddexp(0, -logit))))

    def accepts(self, result: MatchResult) -> bool | None:
        """Decide a result from this model, preserving unavailable comparisons."""
        if result.skipped:
            return None
        if self.threshold is None:
            raise ValueError("No decision threshold configured")
        if result.similarity is None or not 0 <= result.similarity <= 100:
            raise ValueError("Expected a similarity in [0, 100]")
        if len(result.pairs) < self.min_pairs:
            return False
        return bool(result.similarity >= self.threshold)

    def save(self, path: Path) -> None:
        """Export only numeric coefficients and schema to a local JSON file."""
        payload = dict(columns=_COLUMNS, weights=self.weights, intercept=self.intercept,
                       threshold=self.threshold)
        if self.min_pairs:
            payload["min_pairs"] = self.min_pairs
        path.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "MLMatcher":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload["columns"] != list(_COLUMNS):
            raise ValueError("Incompatible matching model schema")
        return cls(tuple(map(float, payload["weights"])), float(payload["intercept"]),
                   payload.get("threshold"), int(payload.get("min_pairs", 0)))
