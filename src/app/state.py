"""Truthful shell capabilities, without running an image-processing workflow."""
from dataclasses import dataclass
from importlib import import_module

from src.integration import Availability


@dataclass(frozen=True)
class ModuleAvailability:
    """Availability means importable module APIs, not connected UI actions."""

    restoration: Availability = Availability.UNAVAILABLE
    quality: Availability = Availability.UNAVAILABLE
    classification: Availability = Availability.UNAVAILABLE
    matching: Availability = Availability.UNAVAILABLE
    diagnostics: tuple[str, ...] = ()
    features: Availability = Availability.UNAVAILABLE


def inspect_modules() -> ModuleAvailability:
    """Check current public APIs; never infer a classifier or matcher interface."""
    available = {}
    messages = []
    for name, module_name, attribute, method in (
        ("restoration", "src.restoration", "AdaptiveRestorer", "restore"),
        ("quality", "src.quality.score", "compare", None),
        ("classification", "src.classification", "DamagePrediction", "to_request"),
        ("features", "src.features", "FingerprintFeatureExtractor", "extract"),
        ("matching", "src.matching", "FingerprintMatcher", "match"),
    ):
        try:
            api = getattr(import_module(module_name), attribute)
            entry = api if method is None else getattr(api, method, None)
            if not callable(entry):
                raise TypeError("Required public API is not callable")
        except Exception:
            # An import fault is a visible capability failure, never a fabricated
            # healthy state. Dependency traces can contain local paths; omit them.
            available[name] = Availability.UNAVAILABLE
            messages.append(f"{name.capitalize()} module could not be initialized.")
        else:
            available[name] = Availability.AVAILABLE
    return ModuleAvailability(**available, diagnostics=tuple(messages))
