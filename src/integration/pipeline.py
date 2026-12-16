"""Orchestrate shared restoration and analysis APIs without GUI dependencies."""
from __future__ import annotations

from math import isclose, isfinite
from numbers import Real
from typing import TYPE_CHECKING

import numpy as np

from src.common.contracts import (
    DamageType, Gray, Mask, RestorationRequest, RestorationResult, Restorer, Severity,
)
from src.integration.models import (
    Availability, ClassificationSource, HeatmapOptions, HeatmapResult,
    IntegrationError, IntegrationResult, StageStatus,
)

if TYPE_CHECKING:
    from src.quality.score import Comparison


# At the verified Person 5 implementation, clarity's declared radius is 7.
# Its float64 GaussianBlur(sigma=2, ksize=0) actually reads radius 8, plus
# Sobel's radius 1. The extra 2-pixel erosion makes its internal radius-7
# scoring footprint safe without changing its algorithms or any image pixels.
_ANALYSIS_GUARD_RADIUS = 2


def create_request(
    image: Gray,
    damage_type: DamageType,
    severity: Severity,
    *,
    exclusion_mask: Mask,
    damage_mask: Mask | None = None,
) -> RestorationRequest:
    """Validate explicit labels and masks through the shared request contract.

    ``exclusion_mask`` is mandatory. Unknown verification must be represented by
    all True, never by omitting the mask. No classifier or confidence is inferred.
    """
    return RestorationRequest(image, damage_type, severity, damage_mask, exclusion_mask)


def _snapshot(array: np.ndarray) -> np.ndarray:
    """Copy derived output into immutable storage, like the shared contracts."""
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


def _validate_request(request: RestorationRequest) -> None:
    if not isinstance(request, RestorationRequest):
        raise TypeError("Expected a RestorationRequest")
    # Validate even subclasses or objects whose frozen fields were bypassed,
    # without replacing the caller's request identity at the handoff.
    checked = RestorationRequest(
        request.image, request.damage_type, request.severity,
        request.damage_mask, request.exclusion_mask,
    )
    if not np.array_equal(checked.exclusion_mask, request.exclusion_mask):
        raise ValueError("Request exclusions do not satisfy the shared contract")
    for array in (request.image, request.damage_mask, request.exclusion_mask):
        if array is not None and array.flags.writeable:
            raise ValueError("Request arrays must retain the shared contract's read-only snapshots")


def _validate_restoration(result: RestorationResult, request: RestorationRequest) -> None:
    if not isinstance(result, RestorationResult):
        raise TypeError("Restorer must return a RestorationResult")
    if result.request is not request:
        raise ValueError("RestorationResult.request must be the original request object")
    checked = RestorationResult(request, result.restored, result.exclusion_mask)
    if result.restored.flags.writeable or result.exclusion_mask.flags.writeable:
        raise ValueError("Restoration arrays must retain the shared contract's read-only snapshots")
    if not np.array_equal(checked.exclusion_mask, result.exclusion_mask):
        raise ValueError("Restoration discarded previously excluded pixels")
    if not np.array_equal(checked.restored, result.restored):
        raise ValueError("Restoration changed excluded image pixels")
    if request.damage_type == DamageType.CLEAN and not np.array_equal(result.restored, request.image):
        raise ValueError("Restoration changed a clean image")
    if request.damage_mask is not None:
        outside = ~request.damage_mask
        if not np.array_equal(result.restored[outside], request.image[outside]):
            raise ValueError("Restoration wrote outside the supplied damage mask")


def _eligibility(result: RestorationResult) -> Mask | None:
    try:
        eligible = result.matching_mask()
    except ValueError as error:
        # The shared method raises ValueError only for no verified region.
        # A ValueError with verified pixels is an unexpected dependency failure.
        if (result.exclusion_mask.all()
                and str(error) == "No verified region available for matching"):
            return None
        raise
    if not isinstance(eligible, np.ndarray) or eligible.dtype != np.bool_:
        raise TypeError("Matching eligibility must be a boolean NumPy array")
    if eligible.shape != result.restored.shape:
        raise ValueError("Matching eligibility must preserve image coordinates")
    if not np.array_equal(eligible, ~result.exclusion_mask):
        raise ValueError("Matching eligibility contradicts the restoration exclusions")
    return _snapshot(eligible) if eligible.any() else None


def _finite_number(value: object) -> bool:
    return isinstance(value, Real) and not isinstance(value, (bool, np.bool_)) and isfinite(value)


def _validate_comparison(comparison: Comparison, cov: float, supported: bool) -> None:
    """Validate report semantics without calculating or changing quality scores."""
    from src.quality.score import Comparison, QualityReport

    if not isinstance(comparison, Comparison):
        raise TypeError("Quality comparison must return a Comparison")
    if any(value is not None for value in (
        comparison.psnr_before, comparison.psnr_after,
        comparison.ssim_before, comparison.ssim_after,
    )):
        raise ValueError("Reference quality metrics are unavailable without a reference image")
    if not _finite_number(cov) or not 0.0 <= cov <= 1.0:
        raise ValueError("Quality API returned invalid eligible coverage")
    for report in (comparison.before, comparison.after):
        if not isinstance(report, QualityReport):
            raise TypeError("Quality comparison must contain QualityReport values")
        if (not _finite_number(report.coverage) or not 0.0 <= report.coverage <= 1.0
                or not isclose(report.coverage, cov, rel_tol=0.0, abs_tol=1e-12)):
            raise ValueError("Quality coverage contradicts the shared eligibility mask")
        if report.scored != supported:
            raise ValueError("Quality score availability contradicts the metric footprint")
        metrics = (report.sharpness, report.contrast, report.noise_sigma, report.ridge_clarity)
        if supported:
            if not _finite_number(report.score) or not 0.0 <= report.score <= 100.0:
                raise ValueError("Quality API returned an invalid score")
            if not all(_finite_number(value) and value >= 0.0 for value in metrics):
                raise ValueError("Quality API returned invalid metric values")
            if report.ridge_clarity > 1.0 + 1e-12:
                raise ValueError("Quality API returned invalid ridge clarity")
        elif any(value is not None for value in metrics):
            raise ValueError("Unscored quality reports must not contain invented metric values")


def _build_heatmaps(
    before: Gray, after: Gray, eligible: Mask, options: HeatmapOptions,
) -> HeatmapResult:
    # Import only on explicit request: ordinary integration imports and quality
    # processing do not initialize Matplotlib or its filesystem caches.
    from src.visualization.heatmap import block_scores, overlay
    from src.quality.metrics import CLARITY_RADIUS, footprint_mask

    before_scores, before_coverage = block_scores(
        before, eligible, block=options.block_size,
        metric=options.metric, min_coverage=options.min_coverage,
    )
    after_scores, after_coverage = block_scores(
        after, eligible, block=options.block_size,
        metric=options.metric, min_coverage=options.min_coverage,
    )
    expected_grid = tuple((size + options.block_size - 1) // options.block_size for size in before.shape)
    for array in (before_scores, after_scores, before_coverage, after_coverage):
        if not isinstance(array, np.ndarray) or array.shape != expected_grid or array.dtype != np.float64:
            raise ValueError("Heatmap API returned an invalid block array")
    if not np.array_equal(before_coverage, after_coverage):
        raise ValueError("Heatmap coverage differs despite the shared eligibility mask")
    # Validate coverage against the actual mask, not just against the second
    # dependency output. This counts support pixels; it calculates no scores.
    radius = CLARITY_RADIUS if options.metric == "clarity" else 1
    supported = footprint_mask(eligible, radius)
    expected_coverage = np.empty(expected_grid, np.float64)
    for row, col in np.ndindex(expected_grid):
        region = supported[
            row * options.block_size:(row + 1) * options.block_size,
            col * options.block_size:(col + 1) * options.block_size,
        ]
        expected_coverage[row, col] = region.mean()
    for scores, cov in ((before_scores, before_coverage), (after_scores, after_coverage)):
        if not np.isfinite(cov).all() or ((cov < 0.0) | (cov > 1.0)).any():
            raise ValueError("Heatmap API returned invalid block coverage")
        if not np.allclose(cov, expected_coverage, rtol=0.0, atol=1e-12):
            raise ValueError("Heatmap coverage contradicts the analysis mask")
        if np.isinf(scores).any() or (scores[np.isfinite(scores)] < 0.0).any():
            raise ValueError("Heatmap API returned invalid block scores")
        if options.metric == "clarity" and (scores[np.isfinite(scores)] > 1.0 + 1e-12).any():
            raise ValueError("Heatmap API returned invalid clarity scores")
        if not np.array_equal(np.isnan(scores), cov < options.min_coverage):
            raise ValueError("Heatmap scores contradict the requested eligible coverage")
    # Visualization normalization only; the scores come entirely from Person 5.
    vmin, vmax = 0.0, 1.0
    if options.metric == "sharpness":
        finite = np.concatenate([
            before_scores[np.isfinite(before_scores)],
            after_scores[np.isfinite(after_scores)],
        ])
        if finite.size and finite.max() > 0:
            vmax = float(finite.max())
    before_overlay = overlay(
        before, before_scores, block=options.block_size,
        alpha=options.alpha, vmin=vmin, vmax=vmax,
    )
    after_overlay = overlay(
        after, after_scores, block=options.block_size,
        alpha=options.alpha, vmin=vmin, vmax=vmax,
    )
    for image in (before_overlay, after_overlay):
        if not isinstance(image, np.ndarray) or image.shape != (*before.shape, 3) or image.dtype != np.uint8:
            raise ValueError("Heatmap API returned an invalid RGB overlay")
    return HeatmapResult(
        _snapshot(before_scores), _snapshot(after_scores),
        _snapshot(before_coverage), _snapshot(after_coverage),
        _snapshot(before_overlay), _snapshot(after_overlay),
        options.block_size, options.metric, vmin, vmax,
    )


class IntegrationPipeline:
    """Stateless orchestration using the existing injectable Restorer protocol.

    Future classifiers can supply explicitly labelled requests with EXTERNAL
    provenance. Future matching integration can consume the returned restoration
    and verified mask; this service guesses neither module's future API.
    Unexpected dependency failures raise IntegrationError with the original cause.
    """

    def __init__(self, restorer: Restorer | None = None) -> None:
        if restorer is None:
            from src.restoration import AdaptiveRestorer

            restorer = AdaptiveRestorer()
        if not callable(getattr(restorer, "restore", None)):
            raise TypeError("Restorer must provide restore(request)")
        self._restorer = restorer

    def run(
        self,
        request: RestorationRequest,
        *,
        classification_source: ClassificationSource = ClassificationSource.MANUAL,
        heatmaps: HeatmapOptions | None = None,
    ) -> IntegrationResult:
        """Restore a validated request, then analyze only its verified pixels.

        No data is logged, matched, classified automatically, or exported. Quality
        before/after and heatmaps use one immutable conservative analysis mask.
        Raw matching eligibility remains available separately. Heatmaps are opt-in.
        """
        _validate_request(request)
        if not isinstance(classification_source, ClassificationSource):
            raise TypeError("Use a ClassificationSource member")
        if heatmaps is not None and not isinstance(heatmaps, HeatmapOptions):
            raise TypeError("Expected HeatmapOptions or None")

        try:
            restoration = self._restorer.restore(request)
            _validate_restoration(restoration, request)
        except Exception as exc:
            raise IntegrationError(
                "restoration", "Restoration failed or violated the shared request/result contract.",
            ) from exc

        try:
            eligible = _eligibility(restoration)
        except Exception as exc:
            raise IntegrationError(
                "eligibility", "Eligibility calculation failed or contradicted the exclusion mask.",
            ) from exc

        label_message = (
            "Automatic classification is unavailable; manual labels were supplied."
            if classification_source == ClassificationSource.MANUAL else
            "Automatic classification is unavailable; external labels were supplied."
        )
        classification_status = StageStatus(Availability.UNAVAILABLE, label_message)
        matching_message = "Fingerprint matching is unavailable; no matcher is integrated."
        matching_status = StageStatus(Availability.UNAVAILABLE, matching_message)
        warnings = [label_message, matching_message]
        heatmap_status = StageStatus(Availability.NOT_REQUESTED)
        if eligible is None:
            message = "No verified pixels are available; quality, heatmaps, and matching were skipped."
            warnings.append(message)
            unavailable = StageStatus(Availability.UNAVAILABLE, message)
            return IntegrationResult(
                restoration=restoration, eligibility_mask=None, coverage=0.0,
                analysis_mask=None, analysis_coverage=0.0, quality=None, heatmaps=None,
                eligibility_status=unavailable, quality_status=unavailable,
                heatmap_status=unavailable if heatmaps is not None else heatmap_status,
                automatic_classification_status=classification_status,
                matching_status=matching_status, classification_source=classification_source,
                warnings=tuple(warnings),
            )

        try:
            from src.quality.metrics import CLARITY_RADIUS, coverage, footprint_mask
            from src.quality.score import Comparison, QualityReport, compare

            cov = coverage(eligible)
            analysis_mask = _snapshot(footprint_mask(eligible, _ANALYSIS_GUARD_RADIUS))
            analysis_cov = coverage(analysis_mask)
            if not _finite_number(cov) or not 0.0 <= cov <= 1.0:
                raise ValueError("Quality API returned invalid matching coverage")
            supported = bool(footprint_mask(analysis_mask, CLARITY_RADIUS).any())
            if supported:
                comparison = compare(request.image, restoration.restored, analysis_mask)
            else:
                # No metric backend is needed to discover this expected absence.
                # Avoid assess()'s broad ValueError handler masking an unrelated
                # backend error before it reaches the unsupported clarity stage.
                report = QualityReport(coverage=analysis_cov)
                comparison = Comparison(report, report)
            _validate_comparison(comparison, analysis_cov, supported)
            scored = comparison.before.scored and comparison.after.scored
        except Exception as exc:
            raise IntegrationError("quality", "Quality comparison failed unexpectedly.") from exc
        quality_status = StageStatus(Availability.AVAILABLE)
        if analysis_cov < cov:
            warnings.append(
                "Analysis uses a smaller verified region to keep filter neighborhoods "
                "clear of excluded pixels and image borders."
            )
        if not scored:
            message = "Verified area is too small for the quality metric footprints; scores are unavailable."
            warnings.append(message)
            quality_status = StageStatus(Availability.UNAVAILABLE, message)

        heatmap_result = None
        if heatmaps is not None:
            try:
                heatmap_result = _build_heatmaps(
                    request.image, restoration.restored, analysis_mask, heatmaps,
                )
            except Exception as exc:
                raise IntegrationError("heatmap", "Heatmap generation failed unexpectedly.") from exc
            heatmap_status = StageStatus(Availability.AVAILABLE)
            if not (np.isfinite(heatmap_result.before_scores).any()
                    and np.isfinite(heatmap_result.after_scores).any()):
                message = "No heatmap blocks meet the requested eligible coverage; scores remain unavailable."
                warnings.append(message)
                heatmap_status = StageStatus(Availability.UNAVAILABLE, message)

        return IntegrationResult(
            restoration=restoration, eligibility_mask=eligible, coverage=cov,
            analysis_mask=analysis_mask, analysis_coverage=analysis_cov,
            quality=comparison, heatmaps=heatmap_result,
            eligibility_status=StageStatus(Availability.AVAILABLE),
            quality_status=quality_status, heatmap_status=heatmap_status,
            automatic_classification_status=classification_status,
            matching_status=matching_status, classification_source=classification_source,
            warnings=tuple(warnings),
        )
