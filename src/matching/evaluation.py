"""Score-level verification metrics. All rates and AUC are fractions in [0, 1]."""
from collections.abc import Iterable
from dataclasses import dataclass
from math import inf
from numbers import Real

from src.matching.comparison import MatchingComparison
from src.matching.types import MatchResult


@dataclass(frozen=True)
class RocPoint:
    threshold: float
    far: float
    true_accept_rate: float


@dataclass(frozen=True)
class Evaluation:
    threshold: float
    genuine: int
    impostor: int
    skipped_genuine: int
    skipped_impostor: int
    false_accepts: int
    false_rejects: int
    roc: tuple[RocPoint, ...]
    auc: float | None
    eer: float | None

    @property
    def accuracy(self) -> float | None:
        scored = self.genuine + self.impostor
        return 1 - (self.false_accepts + self.false_rejects) / scored if scored else None

    @property
    def far(self) -> float | None:
        return self.false_accepts / self.impostor if self.impostor else None

    @property
    def frr(self) -> float | None:
        return self.false_rejects / self.genuine if self.genuine else None

    @property
    def skip_rate(self) -> float | None:
        skipped = self.skipped_genuine + self.skipped_impostor
        total = self.genuine + self.impostor + skipped
        return skipped / total if total else None


def _score(value: Real) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value <= 100:
        raise ValueError("Expected a finite score or threshold in [0, 100]")
    return float(value)


def _curve(bins, genuine, impostor):
    """Sweep tied scores together. Interpolate EER on the ROC, not score thresholds."""
    if not genuine or not impostor:
        return (), None, None
    points = [RocPoint(inf, 0., 0.)]
    accepted_genuine = accepted_impostor = 0
    area = 0.
    eer = None
    for score in sorted(bins, reverse=True):
        negatives, positives = bins[score]
        accepted_genuine += positives
        accepted_impostor += negatives
        x, y = accepted_impostor / impostor, accepted_genuine / genuine
        previous = points[-1]
        width = x - previous.far
        area += width * (previous.true_accept_rate + y) / 2
        # FAR equals FRR where x + y = 1.
        gap = 1 - (previous.far + previous.true_accept_rate)
        if eer is None and x + y >= 1:
            eer = previous.far + width * gap / (width + (y - previous.true_accept_rate))
        points.append(RocPoint(score, x, y))
    return tuple(points), area, eer


def evaluate_matches(
    trials: Iterable[tuple[bool, MatchResult]], *, threshold: float
) -> Evaluation:
    """True denotes the same finger. Accept scores >= the fixed validation threshold.

    Only scored attempts enter FAR/FRR. Missing classes have undefined rates.
    """
    threshold = _score(threshold)
    bins = {}
    skipped = [0, 0]
    counts = [0, 0]
    errors = [0, 0]
    for genuine, match in trials:
        if not isinstance(genuine, bool) or not isinstance(match, MatchResult):
            raise TypeError("Expected (same_finger: bool, MatchResult)")
        if match.skipped:
            if match.similarity is not None:
                raise ValueError("Skipped match cannot have a score")
            skipped[genuine] += 1
            continue
        score = _score(match.similarity)
        counts[genuine] += 1
        errors[genuine] += (score >= threshold) != genuine
        bins.setdefault(score, [0, 0])[genuine] += 1

    impostor, genuine_count = counts
    roc, auc, eer = _curve(bins, genuine_count, impostor)
    return Evaluation(threshold, genuine_count, impostor, skipped[1], skipped[0],
                      errors[0], errors[1], roc, auc, eer)


@dataclass(frozen=True)
class PairedEvaluation:
    """Compare the common scored subset and report actual skips separately."""

    before: Evaluation
    after: Evaluation
    before_skip_rate: float | None
    after_skip_rate: float | None
    excluded_pairs: int


def evaluate_comparisons(
    trials: Iterable[tuple[bool, MatchingComparison]], *, threshold: float
) -> PairedEvaluation:
    """Evaluate the same trials on both sides without hiding asymmetric skips."""
    before, after = [], []
    excluded = 0
    for label, report in trials:
        left, right = report.before.match, report.after.match
        before.append((label, left))
        after.append((label, right))
        excluded += left.skipped or right.skipped
    left_rate = evaluate_matches(before, threshold=threshold).skip_rate
    right_rate = evaluate_matches(after, threshold=threshold).skip_rate
    common = [(a, b) for a, b in zip(before, after) if not a[1].skipped and not b[1].skipped]
    return PairedEvaluation(
        evaluate_matches((a for a, _ in common), threshold=threshold),
        evaluate_matches((b for _, b in common), threshold=threshold),
        left_rate, right_rate, excluded,
    )
