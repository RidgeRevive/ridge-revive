"""Feature records in the original image coordinate system."""
from dataclasses import dataclass
from enum import StrEnum
from math import isfinite


class MinutiaType(StrEnum):
    ENDING = "ending"
    BIFURCATION = "bifurcation"


@dataclass(frozen=True)
class Minutia:
    """Pixel (x, y), clockwise radians from +x, and normalized quality."""

    x: int
    y: int
    kind: MinutiaType
    orientation: float
    quality: float

    def __post_init__(self):
        if not isinstance(self.kind, MinutiaType):
            raise TypeError("Expected a MinutiaType")
        if any(type(v) is not int or v < 0 for v in (self.x, self.y)):
            raise ValueError("Coordinates must be nonnegative integers")
        if not isfinite(self.orientation) or not 0 <= self.quality <= 1:
            raise ValueError("Expected finite orientation and quality in [0, 1]")


@dataclass(frozen=True)
class FeatureSet:
    """Each descriptor corresponds to the minutia at the same index."""

    minutiae: tuple[Minutia, ...]
    descriptors: tuple[tuple[float, ...], ...]

    def __post_init__(self):
        if len(self.minutiae) != len(self.descriptors):
            raise ValueError("Expected one descriptor per minutia")
        for row in self.descriptors:
            if not row or len(row) != len(self.descriptors[0]) or not all(map(isfinite, row)):
                raise ValueError("Expected finite descriptors of equal, positive length")


@dataclass(frozen=True)
class ExtractionResult:
    """A completed extraction may contain zero minutiae. A skip has no features."""

    features: FeatureSet | None
    skip_reason: str | None = None

    def __post_init__(self):
        if self.features is None:
            if not self.skip_reason or not self.skip_reason.strip():
                raise ValueError("Skipped extraction requires a reason")
        elif self.skip_reason is not None:
            raise ValueError("Completed extraction cannot have a skip reason")

    @property
    def skipped(self) -> bool:
        return self.features is None
