"""Load a trained classifier and convert its labels to the shared contract."""

from pathlib import Path

import cv2
import numpy as np

from src.classification.model import DAMAGE_CLASSES, SEVERITY_CLASSES, DamageClassifierNet
from src.classification.prediction import DamagePrediction
from src.common.contracts import DamageType, Severity


class TorchDamageClassifier:
    """Inference adapter; localization remains explicitly unavailable."""

    def __init__(self, weights: Path, image_size: int = 128, device: str = "cpu") -> None:
        try:
            import torch
        except ModuleNotFoundError as exc:
            raise RuntimeError("Install requirements-training.txt for inference") from exc
        if isinstance(image_size, bool) or not isinstance(image_size, int):
            raise TypeError("image_size must be an integer")
        if image_size < 16:
            raise ValueError("image_size must be at least 16")
        self._torch = torch
        self._device = torch.device(device)
        self._image_size = image_size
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
        return DamagePrediction.unlocalized(image.shape, damage_type, severity, confidence)
