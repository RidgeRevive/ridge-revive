"""Public fingerprint matching API."""
from src.matching.comparison import MatchingComparison, MatchingStage, compare_matching
from src.matching.evaluation import Evaluation, PairedEvaluation, RocPoint, evaluate_comparisons, evaluate_matches
from src.matching.matcher import ClassicalMatcher
from src.matching.ml_matcher import MLMatcher
from src.matching.types import Alignment, MatchResult

__all__ = [
    "Evaluation", "PairedEvaluation", "RocPoint", "evaluate_comparisons", "evaluate_matches",
    "Alignment", "ClassicalMatcher", "MatchResult", "MLMatcher",
    "MatchingComparison", "MatchingStage", "compare_matching",
]
