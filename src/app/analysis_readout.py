"""Validate real integration output before committing any analysis UI state."""
from dataclasses import dataclass
from math import isclose, isfinite
from numbers import Real

import numpy as np

from src.common.contracts import RestorationRequest, RestorationResult
from src.integration.models import Availability, ClassificationSource, IntegrationResult, StageStatus
from src.quality.score import Comparison, QualityReport
from src.quality.metrics import CLARITY_RADIUS, footprint_mask
from src.app.text import DAMAGE_LABELS, SEVERITY_LABELS, TEXT


def label_summary(result: IntegrationResult) -> str:
    """Labels used for this result and where they came from: AI, user change or manual."""
    request = result.restoration.request
    names = dict(damage=DAMAGE_LABELS[request.damage_type.value], severity=SEVERITY_LABELS[request.severity.value])
    prediction = getattr(result, "prediction", None)
    if result.classification_source == ClassificationSource.AUTOMATIC and prediction is not None:
        text = TEXT["labels_automatic"].format(confidence=f"{prediction.confidence:.0%}", **names)
        return text + TEXT["labels_needs_review"] if getattr(prediction, "needs_review", False) else text
    if prediction is not None:
        return TEXT["labels_overridden"].format(**names)
    if result.classification_source == ClassificationSource.EXTERNAL:
        return TEXT["labels_external"].format(**names)
    return TEXT["quality_labels"].format(**names)


def label_source_text(result: IntegrationResult) -> str:
    prediction = getattr(result, "prediction", None)
    if result.classification_source == ClassificationSource.AUTOMATIC and prediction is not None:
        return TEXT["export_source_automatic"].format(confidence=f"{prediction.confidence:.0%}")
    if prediction is not None:
        return TEXT["export_source_overridden"]
    if result.classification_source == ClassificationSource.EXTERNAL:
        return TEXT["export_source_external"]
    return TEXT["export_source_manual"]


@dataclass(frozen=True)
class AnalysisReadout:
    values: tuple[float | None, float | None, float | None]
    statuses: tuple[str, str, str]
    summary: str


def _number(value, maximum: float) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError("Expected a finite numeric result")
    if not isfinite(value) or not 0 <= value <= maximum:
        raise ValueError("Result is outside its bounds")
    return float(value)


def read_analysis(result: IntegrationResult, *, source_image: np.ndarray | None,
                  request: RestorationRequest | None) -> AnalysisReadout:
    if not isinstance(result, IntegrationResult) or not isinstance(request, RestorationRequest):
        raise TypeError("Expected an integration result and its original request")
    restoration = result.restoration
    if not isinstance(restoration, RestorationResult) or restoration.request is not request:
        raise ValueError("Result must retain the original request identity")
    if source_image is None or not np.array_equal(request.image, source_image):
        raise ValueError("Result does not belong to the current source")
    for status in (result.eligibility_status, result.quality_status):
        if not isinstance(status, StageStatus) or not isinstance(status.state, Availability):
            raise TypeError("Expected explicit stage availability")
    coverage = _number(result.coverage, 1)
    analysis_coverage = _number(result.analysis_coverage, 1)
    expected = ~restoration.exclusion_mask
    for mask in (result.eligibility_mask, result.analysis_mask):
        if mask is not None:
            if not isinstance(mask, np.ndarray) or mask.dtype != np.bool_:
                raise TypeError("Result masks must be boolean arrays")
            if mask.shape != source_image.shape or mask.flags.writeable:
                raise ValueError("Result masks must be aligned immutable snapshots")
    eligible = result.eligibility_mask
    analysis = result.analysis_mask
    if eligible is None:
        if expected.any():
            raise ValueError("Missing eligibility contradicts restoration exclusions")
    elif not np.array_equal(eligible, expected):
        raise ValueError("Eligibility contradicts restoration exclusions")
    actual_coverage = np.count_nonzero(expected)/expected.size
    actual_analysis = np.count_nonzero(analysis)/expected.size if analysis is not None else 0.0
    if analysis is not None and np.any(analysis & ~expected):
        raise ValueError("Analysis must be a subset of the eligible pixels")
    if (not isclose(coverage, actual_coverage, abs_tol=1e-12, rel_tol=0)
            or not isclose(analysis_coverage, actual_analysis, abs_tol=1e-12, rel_tol=0)):
        raise ValueError("Coverage contradicts its source-aligned mask")
    quality = None
    if result.quality_status.state == Availability.AVAILABLE:
        if analysis is None or not footprint_mask(analysis, CLARITY_RADIUS).any():
            raise ValueError("Available quality requires supported analysis pixels")
        comparison = result.quality
        if not isinstance(comparison, Comparison):
            raise TypeError("Available quality requires a real comparison")
        for report in (comparison.before, comparison.after):
            if not isinstance(report, QualityReport):
                raise TypeError("Expected quality reports")
            _number(report.score, 100)
            if not isclose(_number(report.coverage, 1), analysis_coverage, abs_tol=1e-12, rel_tol=0):
                raise ValueError("Quality coverage contradicts the analysis mask")
        quality = _number(comparison.after.score, 100)
    eligibility_known = (result.eligibility_status.state == Availability.AVAILABLE
                         or (coverage == 0 and result.eligibility_status.state == Availability.UNAVAILABLE))
    analysis_known = eligibility_known and (analysis is not None or coverage == 0)
    quality_note = (TEXT["analysis_quality_ready"] if quality is not None
                    else TEXT["analysis_failed"] if result.quality_status.state == Availability.FAILED
                    else TEXT["analysis_pending"] if result.quality_status.state == Availability.NOT_REQUESTED
                    else TEXT["analysis_quality_unavailable"])
    empty = TEXT["analysis_empty"]
    statuses = (quality_note,
                (empty if coverage == 0 else TEXT["analysis_verified"]) if eligibility_known else TEXT["analysis_pending"],
                (TEXT["analysis_scope_empty"] if analysis_coverage == 0 else TEXT["analysis_scope"])
                if analysis_known else TEXT["analysis_pending"])
    summary = (empty if coverage == 0 else TEXT["analysis_ready"] if quality is not None
               else TEXT["analysis_partial"])
    return AnalysisReadout((quality, 100*coverage if eligibility_known else None,
                            100*analysis_coverage if analysis_known else None), statuses, summary)
