"""GUI-independent outcomes for manual, external or AI-labelled restoration."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from math import isfinite
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import NDArray

from src.common.contracts import Mask, RestorationResult

if TYPE_CHECKING:
    from src.classification.prediction import DamagePrediction
    from src.quality.score import Comparison


class Availability(StrEnum):
    """Distinguish usable output, expected absence, and processing failure."""

    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"
    NOT_REQUESTED = "not_requested"
    FAILED = "failed"


class ClassificationSource(StrEnum):
    """Provenance of the labels in a request.

    AUTOMATIC requires the exact DamagePrediction the request was built from;
    the pipeline verifies that the labels and masks really came from it.
    """

    MANUAL = "manual"
    EXTERNAL = "external"
    AUTOMATIC = "automatic"


@dataclass(frozen=True)
class StageStatus:
    """A stage's availability and a displayable explanation when appropriate."""

    state: Availability
    message: str | None = None


class IntegrationError(RuntimeError):
    """Unexpected stage failure with a safe message and a chained original cause.

    A UI can display ``status.message`` without rendering a dependency's
    exception text, which could contain image data. No failures are logged.
    Invalid caller inputs instead raise the shared contract's TypeError or
    ValueError before processing begins.
    """

    def __init__(self, stage: str, message: str) -> None:
        self.stage = stage
        self.status = StageStatus(Availability.FAILED, message)
        super().__init__(message)


@dataclass(frozen=True)
class HeatmapOptions:
    """Opt in to block scores and RGB overlays with a shared color scale."""

    block_size: int = 16
    metric: Literal["clarity", "sharpness"] = "clarity"
    min_coverage: float = 0.5
    alpha: float = 0.45

    def __post_init__(self) -> None:
        if isinstance(self.block_size, bool) or not isinstance(self.block_size, int):
            raise TypeError("Heatmap block_size must be an integer")
        if self.block_size < 4:
            raise ValueError("Heatmap block_size must be at least 4 pixels")
        if self.metric not in ("clarity", "sharpness"):
            raise ValueError("Heatmap metric must be 'clarity' or 'sharpness'")
        for name, value in (("min_coverage", self.min_coverage), ("alpha", self.alpha)):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"Heatmap {name} must be a real number")
            if not isfinite(value):
                raise ValueError(f"Heatmap {name} must be finite")
        if not 0.0 < self.min_coverage <= 1.0:
            raise ValueError("Heatmap min_coverage must be in (0, 1]")
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError("Heatmap alpha must be in [0, 1]")


@dataclass(frozen=True, eq=False)
class HeatmapResult:
    """Read-only block arrays and coordinate-aligned RGB uint8 overlays.

    Scores remain NaN where Person 5's API cannot score a block. Both overlays
    use the same ``vmin`` and ``vmax``; no figure, window, or file is created.
    """

    before_scores: NDArray[np.float64] = field(repr=False)
    after_scores: NDArray[np.float64] = field(repr=False)
    before_coverage: NDArray[np.float64] = field(repr=False)
    after_coverage: NDArray[np.float64] = field(repr=False)
    before_overlay: NDArray[np.uint8] = field(repr=False)
    after_overlay: NDArray[np.uint8] = field(repr=False)
    block_size: int
    metric: Literal["clarity", "sharpness"]
    vmin: float
    vmax: float


@dataclass(frozen=True, eq=False)
class IntegrationResult:
    """Restoration and optional analysis, preserving the original result object.

    ``coverage`` is the verified pixel fraction, including a known 0.0 when
    nothing is eligible. ``analysis_mask`` conservatively restricts filter
    neighborhoods; quality reports use ``analysis_coverage``. Both masks retain
    the original image coordinates. ``quality`` can contain unscored Comparison reports;
    consult ``quality_status`` and the reports' optional scores. An unavailable
    eligibility mask is None, never an invented all-clear mask. Labels and their
    provenance describe the request; ``prediction`` is set only when a real
    classifier output was supplied (AUTOMATIC, or MANUAL after a user override).
    ``localization_status`` reports whether ``damage_mask`` localizes the damage.
    """

    restoration: RestorationResult = field(repr=False)
    eligibility_mask: Mask | None = field(repr=False)
    coverage: float
    analysis_mask: Mask | None = field(repr=False)
    analysis_coverage: float
    quality: Comparison | None
    heatmaps: HeatmapResult | None = field(repr=False)
    eligibility_status: StageStatus
    quality_status: StageStatus
    heatmap_status: StageStatus
    automatic_classification_status: StageStatus
    matching_status: StageStatus
    classification_source: ClassificationSource
    warnings: tuple[str, ...] = ()
    localization_status: StageStatus = StageStatus(Availability.NOT_REQUESTED)
    prediction: DamagePrediction | None = field(default=None, repr=False)
