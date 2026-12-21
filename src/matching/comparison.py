"""Paired restoration comparisons against a fixed reference fingerprint."""
from dataclasses import dataclass

from src.common.contracts import RestorationResult
from src.features import FingerprintFeatureExtractor, ImageFeatures
from src.matching.matcher import ClassicalMatcher
from src.matching.ml_matcher import MLMatcher
from src.matching.types import MatchResult


@dataclass(frozen=True)
class MatchingStage:
    """Match indices refer to features.extraction.features and the reference template."""

    features: ImageFeatures
    match: MatchResult

    @property
    def detected_count(self) -> int:
        return len(self.features.detected)

    @property
    def matched_count(self) -> int | None:
        return None if self.match.skipped else len(self.match.pairs)


@dataclass(frozen=True)
class MatchingComparison:
    """Retain individual results even if only one side can be scored."""

    before: MatchingStage
    after: MatchingStage
    reference: ImageFeatures
    verified_fraction: float
    reference_verified_fraction: float

    @property
    def skip_reason(self) -> str | None:
        reasons = [
            f"{name}: {stage.match.skip_reason}"
            for name, stage in (("Before", self.before), ("After", self.after))
            if stage.match.skipped
        ]
        return " / ".join(reasons) or None

    @property
    def similarity_delta(self) -> float | None:
        """After minus before, in points on the 0-100 similarity scale."""
        left, right = self.before.match.similarity, self.after.match.similarity
        return None if left is None or right is None else right - left

    @property
    def detected_delta(self) -> int | None:
        if self.before.features.extraction.skipped or self.after.features.extraction.skipped:
            return None
        return self.after.detected_count - self.before.detected_count

    @property
    def matched_delta(self) -> int | None:
        left, right = self.before.matched_count, self.after.matched_count
        return None if left is None or right is None else right - left


def compare_matching(
    probe: RestorationResult,
    reference: RestorationResult,
    matcher: ClassicalMatcher | MLMatcher | None = None,
) -> MatchingComparison:
    """Compare both probe versions to the original side of an independent reference.

    The extractor applies the shared probe mask and the reference's own mask.
    Pass a fitted MLMatcher to use learned scores instead of the classical baseline.
    """
    if probe is reference or probe.request is reference.request:
        raise ValueError("Provide an independent reference fingerprint")
    extractor = FingerprintFeatureExtractor()
    pair = extractor.extract(probe)
    template = extractor.extract(reference)
    scorer = ClassicalMatcher() if matcher is None else matcher

    def score(side: ImageFeatures) -> MatchingStage:
        return MatchingStage(side, scorer.match(side.extraction, template.before.extraction))

    return MatchingComparison(
        before=score(pair.before),
        after=score(pair.after),
        reference=template.before,
        verified_fraction=pair.verified_fraction,
        reference_verified_fraction=template.verified_fraction,
    )
