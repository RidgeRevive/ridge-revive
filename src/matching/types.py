"""Classical matching results in probe and reference coordinates."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Alignment:
    """Rotate clockwise in image coordinates (radians), then translate in pixels."""

    angle: float
    dx: float
    dy: float


@dataclass(frozen=True)
class MatchResult:
    """Pairs index the descriptor-bearing minutiae, not all displayed detections."""

    similarity: float | None
    pairs: tuple[tuple[int, int], ...] = ()
    alignment: Alignment | None = None
    skip_reason: str | None = None

    @property
    def skipped(self) -> bool:
        return self.skip_reason is not None
