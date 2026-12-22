"""Load a trained classifier and convert its labels to the shared contract."""

import logging
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from src.classification.model import DAMAGE_CLASSES, SEVERITY_CLASSES, DamageClassifierNet
from src.classification.prediction import DamagePrediction
from src.common.contracts import DamageType, Severity


class DamageLocalizer(Protocol):
    """Localization boundary used by the classifier inference adapter.

    Implementations return an aligned boolean damage mask. ``None`` means that
    localization was unavailable; an empty mask means that localization ran but
    found no affected pixels. The prediction contract applies the conservative
    full-exclusion rule to unlocalized scratch and partial-missing predictions.
    """

    def localize(
        self,
        image: np.ndarray,
        damage_type: DamageType,
        severity: Severity,
    ) -> np.ndarray | None:
        """Return a bool mask aligned with ``image``, or ``None``."""


class TorchDamageClassifier:
    """Inference adapter with an optional damage-localization dependency."""

    def __init__(
        self,
        weights: Path,
        image_size: int = 128,
        device: str = "cpu",
        localizer: DamageLocalizer | None = None,
    ) -> None:
        try:
            import torch
        except ModuleNotFoundError as exc:
            raise RuntimeError("Install requirements-training.txt for inference") from exc
        if isinstance(image_size, bool) or not isinstance(image_size, int):
            raise TypeError("image_size must be an integer")
        if image_size < 16:
            raise ValueError("image_size must be at least 16")
        if localizer is not None and not callable(getattr(localizer, "localize", None)):
            raise TypeError("localizer must provide localize(image, damage_type, severity)")
        self._torch = torch
        self._device = torch.device(device)
        self._image_size = image_size
        self._localizer = localizer
        self._model = DamageClassifierNet().to(self._device)
        payload = torch.load(Path(weights), map_location=self._device, weights_only=True)
        state = payload["model_state"] if isinstance(payload, dict) and "model_state" in payload else payload
        self._model.load_state_dict(state)
        self._model.eval()

    def predict(self, image: np.ndarray) -> DamagePrediction:
        if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
            raise TypeError("image must be a grayscale uint8 ndarray")
        if image.ndim != 2 or not image.size:
            raise ValueError("image must be a nonempty H x W array")
        resized = cv2.resize(image, (self._image_size, self._image_size), interpolation=cv2.INTER_AREA)
        tensor = self._torch.from_numpy(resized.astype(np.float32) / 255.0)[None, None]
        tensor = tensor.to(self._device)
        with self._torch.no_grad():
            damage_logits, severity_logits = self._model(tensor)
            damage_probabilities = damage_logits.softmax(1)[0]
            damage_index = int(damage_probabilities.argmax())
            damage_type = DAMAGE_CLASSES[damage_index]
            if damage_type == DamageType.CLEAN:
                severity = Severity.NONE
            else:
                # NONE is forbidden for damaged samples, so choose among the
                # remaining three outputs instead of repairing an invalid pair.
                severity_index = int(severity_logits[0, 1:].argmax()) + 1
                severity = SEVERITY_CLASSES[severity_index]
            confidence = float(damage_probabilities[damage_index])
        return prediction_with_localizer(
            image,
            damage_type,
            severity,
            confidence,
            self._localizer,
        )


def prediction_with_localizer(
    image: np.ndarray,
    damage_type: DamageType,
    severity: Severity,
    confidence: float,
    localizer: DamageLocalizer | None,
) -> DamagePrediction:
    """Create a prediction and preserve safe fallback when localization fails."""
    if localizer is None or damage_type == DamageType.CLEAN:
        return DamagePrediction.unlocalized(image.shape, damage_type, severity, confidence)
    excluded = np.zeros(image.shape, dtype=np.bool_)
    try:
        if callable(getattr(type(localizer), "localize_with_exclusions", None)):
            masks = localizer.localize_with_exclusions(image, damage_type, severity)
            if masks is None:
                return DamagePrediction.unlocalized(image.shape, damage_type, severity, confidence)
            damage_mask, excluded = masks
        else:
            damage_mask = localizer.localize(image, damage_type, severity)
    except Exception:
        # Optional backend failures must not erase the classifier's prediction.
        logging.getLogger(__name__).warning("Damage localization failed", exc_info=True)
        damage_mask = None
    if damage_mask is None:
        return DamagePrediction.unlocalized(image.shape, damage_type, severity, confidence)
    return DamagePrediction(
        damage_type,
        severity,
        damage_mask,
        excluded,
        confidence,
    )
