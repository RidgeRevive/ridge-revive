"""Single-pass feature extraction for integration and visualization."""
from dataclasses import dataclass

from src.common.contracts import RestorationResult
from src.features.descriptor import describe_with_detections
from src.features.types import ExtractionResult, Minutia


@dataclass(frozen=True)
class ImageFeatures:
    """Keep all detections for display, but only paired rows for matching."""

    detected: tuple[Minutia, ...]
    extraction: ExtractionResult

    @property
    def descriptor_count(self) -> int:
        features = self.extraction.features
        return 0 if features is None else len(features.descriptors)


@dataclass(frozen=True)
class FeatureComparison:
    """Extraction results only. A matcher still needs a reference and enough pairs."""

    before: ImageFeatures
    after: ImageFeatures
    verified_fraction: float

    @property
    def skip_reason(self) -> str | None:
        """Explain why the pair cannot proceed, preserving each side's result."""
        for label, side in (("Before", self.before), ("After", self.after)):
            if side.extraction.skipped:
                return f"{label}: {side.extraction.skip_reason}"
            if not side.descriptor_count:
                return f"{label}: No usable descriptors"
        return None


class FingerprintFeatureExtractor:
    """Extract both images from the same restoration result without changing inputs."""

    def extract(self, result: RestorationResult) -> FeatureComparison:
        """Report verified coverage before detector and descriptor erosion."""
        (before, left), (after, right) = describe_with_detections(result)
        return FeatureComparison(
            before=ImageFeatures(before.minutiae, left),
            after=ImageFeatures(after.minutiae, right),
            verified_fraction=float((~result.exclusion_mask).mean()),
        )
