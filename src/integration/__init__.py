"""Person 1's image I/O and GUI-independent restoration integration core."""
from src.integration.classification import (
    DEFAULT_CLASSIFIER_PATH, DEFAULT_LOCALIZER_PATH, ClassificationOutcome, DamageClassifierService,
    RestorationPlan, describe_restoration, localization_status, request_from_prediction,
)
from src.integration.damage_view import DamageHeatmapOutcome, render_damage_heatmap
from src.integration.image_io import load_grayscale, save_png
from src.integration.models import (
    Availability, ClassificationSource, HeatmapOptions, HeatmapResult,
    IntegrationError, IntegrationResult, StageStatus,
)
from src.integration.pipeline import IntegrationPipeline, create_request

__all__ = [
    "Availability", "ClassificationOutcome", "ClassificationSource", "DEFAULT_CLASSIFIER_PATH",
    "DEFAULT_LOCALIZER_PATH",
    "DamageClassifierService", "DamageHeatmapOutcome", "HeatmapOptions", "HeatmapResult",
    "IntegrationError", "IntegrationPipeline", "IntegrationResult", "RestorationPlan", "StageStatus",
    "create_request", "describe_restoration", "load_grayscale", "localization_status",
    "render_damage_heatmap", "request_from_prediction", "save_png",
]
