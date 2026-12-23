"""Automatic damage classification adapter and prediction-to-request handoff.

This module wraps Person 2's ``TorchDamageClassifier``; it contains no model,
no training code and no restoration algorithm. A missing PyTorch install, a
missing or unreadable checkpoint and an inference failure each become an
explicit UNAVAILABLE/FAILED outcome. No placeholder prediction is ever produced.
"""
from __future__ import annotations

import inspect
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from src.common.contracts import DamageType, Gray, Mask, RestorationRequest
from src.integration.models import Availability, StageStatus

if TYPE_CHECKING:
    from src.classification.prediction import DamagePrediction

DEFAULT_CLASSIFIER_PATH = Path(__file__).resolve().parents[2] / "models" / "damage_classifier.pt"
DEFAULT_LOCALIZER_PATH = DEFAULT_CLASSIFIER_PATH.with_name("damage_localizer.pt")

# Localization head states (see DamageClassifierService.localizer_state).
LOCALIZER_CONNECTED = "connected"
LOCALIZER_MISSING = "missing"
LOCALIZER_UNSUPPORTED = "unsupported"
LOCALIZER_FAILED = "failed"
LOCALIZER_NOT_LOADED = "not_loaded"

# Machine-readable reasons; the UI maps them to its own copy.
REASON_READY = "ready"
REASON_TORCH_MISSING = "torch_missing"
REASON_MODEL_MISSING = "model_missing"
REASON_MODEL_INVALID = "model_invalid"
REASON_INFERENCE_FAILED = "inference_failed"
REASON_INVALID_OUTPUT = "invalid_output"

_UNSAFE_UNLOCALIZED = (DamageType.SCRATCH, DamageType.PARTIAL_MISSING)

ClassifierFactory = Callable[[Path, str], Any]


def _accepts_keyword(callable_: Any, name: str) -> bool:
    try:
        return name in inspect.signature(callable_).parameters
    except (TypeError, ValueError):
        return False


def _build_localizer(path: Path, device: str) -> tuple[Any, str]:
    """Person 2's ``TorchDamageLocalizer(weights, device=...)``, or why there is none.

    Returns ``(localizer, LOCALIZER_*)``. A missing class means the installed
    classification module predates the loader; a failing checkpoint leaves the
    classifier usable without localization.
    """
    try:
        from src.classification import TorchDamageLocalizer
    except ImportError:
        return None, LOCALIZER_UNSUPPORTED
    try:
        localizer = TorchDamageLocalizer(path, device=device)
        if not callable(getattr(localizer, "localize", None)):
            raise TypeError("Localizer must provide localize(image, damage_type, severity)")
    except Exception:
        return None, LOCALIZER_FAILED
    return localizer, LOCALIZER_CONNECTED


def _torch_factory(path: Path, device: str, localizer_path: Path | None = None) -> tuple[Any, str]:
    """Build Person 2's classifier and attach the localizer when both sides support it.

    Returns ``(classifier, LOCALIZER_*)``. The localizer is passed as
    ``localizer=`` only if its checkpoint exists, ``TorchDamageLocalizer`` is
    available and loads, and ``TorchDamageClassifier`` accepts the keyword;
    otherwise the classifier loads alone and predictions stay unlocalized.
    """
    from src.classification.inference import TorchDamageClassifier

    if localizer_path is None:
        return TorchDamageClassifier(path, device=device), LOCALIZER_MISSING
    if not _accepts_keyword(TorchDamageClassifier, "localizer"):
        return TorchDamageClassifier(path, device=device), LOCALIZER_UNSUPPORTED
    localizer, state = _build_localizer(localizer_path, device)
    if localizer is None:
        return TorchDamageClassifier(path, device=device), state
    return TorchDamageClassifier(path, device=device, localizer=localizer), state


def _torch_installed() -> bool:
    try:
        return find_spec("torch") is not None
    except (ImportError, ValueError):
        return False


@dataclass(frozen=True, eq=False)
class ClassificationOutcome:
    """A real prediction for one image, or the reason none is available.

    ``prediction`` is None whenever ``status.state`` is not AVAILABLE. ``reason``
    is one of the module's REASON_* codes. ``detail`` names an exception type
    only, never a path or pixel data.
    """

    status: StageStatus
    reason: str
    prediction: DamagePrediction | None = field(default=None, repr=False)
    detail: str | None = None

    @property
    def available(self) -> bool:
        return self.status.state == Availability.AVAILABLE and self.prediction is not None


def localization_status(damage_type: DamageType, damage_mask: Mask | None) -> StageStatus:
    """Describe whether the damage is localized, without inventing a mask."""
    if damage_mask is not None and damage_mask.any():
        return StageStatus(Availability.AVAILABLE,
                           f"Damage localized: {int(np.count_nonzero(damage_mask)):,} px marked.")
    if damage_type == DamageType.CLEAN:
        return StageStatus(Availability.NOT_REQUESTED, "No damage to localize.")
    if damage_type in _UNSAFE_UNLOCALIZED:
        return StageStatus(
            Availability.UNAVAILABLE,
            "Damage localization is unavailable; scratch and missing areas without a reliable "
            "mask exclude the whole image, so matching is blocked.",
        )
    return StageStatus(
        Availability.UNAVAILABLE,
        "Damage localization is unavailable; restoration applies to verified pixels only.",
    )


def _validate_prediction(prediction: object, shape: tuple[int, int]) -> DamagePrediction:
    from src.classification.prediction import DamagePrediction

    if not isinstance(prediction, DamagePrediction):
        raise TypeError("Classifier must return a DamagePrediction")
    for mask in (prediction.exclusion_mask, prediction.damage_mask):
        if mask is None:
            continue
        if not isinstance(mask, np.ndarray) or mask.dtype != np.bool_ or mask.shape != shape:
            raise ValueError("Prediction masks must be aligned boolean arrays")
    if prediction.damage_type in _UNSAFE_UNLOCALIZED and (
            prediction.damage_mask is None or not prediction.damage_mask.any()):
        # DamagePrediction already enforces this; check again at the handoff.
        if not prediction.exclusion_mask.all():
            raise ValueError("Unlocalized scratch/missing damage must exclude the whole image")
    return prediction


class DamageClassifierService:
    """Load the classifier once, lazily, and classify images on any thread.

    The model is created on first use (from a worker thread, not the GUI
    thread) and cached. A load failure is cached too, so a broken checkpoint
    is not re-read for every image; call ``reload()`` to try again. Calls are
    serialized with a lock because the underlying model is not assumed to be
    thread-safe.
    """

    def __init__(self, model_path: str | Path = DEFAULT_CLASSIFIER_PATH, *,
                 device: str = "cpu", factory: ClassifierFactory | None = None,
                 localizer_path: str | Path | None = DEFAULT_LOCALIZER_PATH) -> None:
        self.model_path = Path(model_path)
        self.localizer_path = None if localizer_path is None else Path(localizer_path)
        self.device = device
        self._localizer_state = LOCALIZER_NOT_LOADED
        self._factory = factory
        self._lock = threading.Lock()
        self._classifier = None
        self._load_failure: ClassificationOutcome | None = None
        self._loads = 0

    @property
    def load_count(self) -> int:
        """How many times a classifier was constructed (for diagnostics/tests)."""
        return self._loads

    @property
    def loaded(self) -> bool:
        return self._classifier is not None

    @property
    def localizer_state(self) -> str:
        """LOCALIZER_* code for the loaded model (NOT_LOADED before first use).

        An injected ``factory`` is trusted to attach the localizer itself, so
        with a factory the state only reflects whether the file is present.
        """
        return self._localizer_state

    def _localizer_file(self) -> Path | None:
        if self.localizer_path is not None and self.localizer_path.is_file():
            return self.localizer_path
        return None

    def preflight(self) -> ClassificationOutcome:
        """Cheap check without importing PyTorch or reading weights."""
        if self._classifier is not None:
            return ClassificationOutcome(StageStatus(Availability.AVAILABLE), REASON_READY)
        if self._load_failure is not None:
            return self._load_failure
        if not self.model_path.is_file():
            return ClassificationOutcome(StageStatus(
                Availability.UNAVAILABLE,
                "Damage classifier model not found: place damage_classifier.pt in the models folder.",
            ), REASON_MODEL_MISSING)
        if self._factory is None and not _torch_installed():
            return ClassificationOutcome(StageStatus(
                Availability.UNAVAILABLE,
                "PyTorch is not installed; install requirements-training.txt for automatic detection.",
            ), REASON_TORCH_MISSING)
        return ClassificationOutcome(StageStatus(Availability.AVAILABLE), REASON_READY)

    def reload(self) -> None:
        with self._lock:
            self._classifier = None
            self._load_failure = None
            self._localizer_state = LOCALIZER_NOT_LOADED

    def _ensure_loaded(self) -> ClassificationOutcome | None:
        if self._classifier is not None:
            return None
        check = self.preflight()
        if not check.available and check.reason != REASON_READY:
            return check
        localizer = self._localizer_file()
        try:
            self._loads += 1
            if self._factory is not None:
                classifier = self._factory(self.model_path, self.device)
                state = LOCALIZER_CONNECTED if localizer is not None else LOCALIZER_MISSING
            else:
                classifier, state = _torch_factory(self.model_path, self.device, localizer)
            if not callable(getattr(classifier, "predict", None)):
                raise TypeError("Classifier must provide predict(image)")
        except Exception as error:  # Paths can appear in messages; keep the type only.
            reason = REASON_TORCH_MISSING if isinstance(error, (ModuleNotFoundError, ImportError)) \
                or "PyTorch" in str(error) or "requirements-training" in str(error) else REASON_MODEL_INVALID
            message = ("PyTorch is not installed; install requirements-training.txt for automatic detection."
                       if reason == REASON_TORCH_MISSING else
                       f"The damage classifier model could not be loaded ({type(error).__name__}); "
                       "replace models/damage_classifier.pt or use Manual Selection.")
            self._load_failure = ClassificationOutcome(
                StageStatus(Availability.UNAVAILABLE, message), reason, detail=type(error).__name__)
            return self._load_failure
        self._classifier = classifier
        self._localizer_state = state
        return None

    def classify(self, image: Gray) -> ClassificationOutcome:
        """Predict damage type and severity for exactly this image."""
        if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
            raise TypeError("image must be a grayscale uint8 ndarray")
        if image.ndim != 2 or not image.size:
            raise ValueError("image must be a nonempty H x W array")
        with self._lock:
            failure = self._ensure_loaded()
            if failure is not None:
                return failure
            try:
                # The classifier receives a private copy; the caller's pixels stay untouched.
                raw = self._classifier.predict(np.array(image, np.uint8, copy=True))
            except Exception as error:
                return ClassificationOutcome(StageStatus(
                    Availability.FAILED,
                    f"Automatic damage detection failed ({type(error).__name__}); use Manual Selection.",
                ), REASON_INFERENCE_FAILED, detail=type(error).__name__)
        try:
            prediction = _validate_prediction(raw, image.shape)
        except Exception as error:
            return ClassificationOutcome(StageStatus(
                Availability.FAILED,
                "The classifier returned an invalid prediction; use Manual Selection.",
            ), REASON_INVALID_OUTPUT, detail=type(error).__name__)
        message = (f"AI prediction: {prediction.damage_type.value} · {prediction.severity.value} "
                   f"({prediction.confidence:.0%} confidence).")
        return ClassificationOutcome(StageStatus(Availability.AVAILABLE, message), REASON_READY, prediction)


def request_from_prediction(
    image: Gray,
    prediction: DamagePrediction,
    *,
    verification_exclusion: Mask,
) -> RestorationRequest:
    """Build the shared request from an AI prediction for this exact image.

    Labels and ``damage_mask`` come unchanged from the prediction. The final
    ``exclusion_mask`` is the union of the prediction's exclusions and the
    user's verification exclusions (True = unverified): the classifier's
    lack of a localization head is never treated as proof that pixels are
    verified, and the masks stay separate. Coordinates are unchanged.
    """
    from src.classification.prediction import DamagePrediction

    if not isinstance(prediction, DamagePrediction):
        raise TypeError("Expected a DamagePrediction")
    if not isinstance(verification_exclusion, np.ndarray) or verification_exclusion.dtype != np.bool_:
        raise TypeError("verification_exclusion must be a boolean array")
    if not isinstance(image, np.ndarray) or image.shape != prediction.exclusion_mask.shape \
            or verification_exclusion.shape != prediction.exclusion_mask.shape:
        raise ValueError("Image, prediction and verification masks must be aligned")
    excluded = np.asarray(prediction.exclusion_mask | verification_exclusion, np.bool_)
    return RestorationRequest(image, prediction.damage_type, prediction.severity,
                              prediction.damage_mask, excluded)


def prediction_matches_request(prediction: DamagePrediction, request: RestorationRequest) -> bool:
    """True when the request is exactly this prediction applied to its image."""
    if prediction.damage_type != request.damage_type or prediction.severity != request.severity:
        return False
    if prediction.exclusion_mask.shape != request.image.shape:
        return False
    if (prediction.damage_mask is None) != (request.damage_mask is None):
        return False
    if prediction.damage_mask is not None and not np.array_equal(prediction.damage_mask, request.damage_mask):
        return False
    # Every exclusion the classifier reported must survive into the request.
    return bool(np.all(request.exclusion_mask[prediction.exclusion_mask]))


@dataclass(frozen=True)
class RestorationPlan:
    """The restoration policy Person 3's ``select_strategy`` picks for a request."""

    method: str
    parameters: tuple[tuple[str, object], ...] = ()
    edits_pixels: bool = True


def describe_restoration(request: RestorationRequest) -> RestorationPlan:
    """Ask the restoration module which policy it would run; implement none here."""
    from src.common.contracts import DamageType, Severity
    from src.restoration.strategy import select_strategy

    from src.restoration.ridge_reconstruction import can_deblur, likely_missing
    if likely_missing(request):
        return RestorationPlan("flat_gap", (), False)
    if can_deblur(request):
        return RestorationPlan("deblur", (), True)
    if (request.damage_type == DamageType.BLUR and request.severity == Severity.SEVERE
            and request.damage_mask is not None and request.damage_mask.all()):
        return RestorationPlan("none", (), False)
    policy = select_strategy(request)
    if policy is None:
        return RestorationPlan("none", (), False)
    func = getattr(policy, "func", policy)
    name = getattr(func, "__name__", type(func).__name__).strip("_") or "policy"
    keywords = getattr(policy, "keywords", None) or {}
    parameters = tuple(sorted((key, value) for key, value in keywords.items()
                              if isinstance(value, (int, float, str))))
    return RestorationPlan(name, parameters, True)
