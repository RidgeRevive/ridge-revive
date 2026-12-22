"""Optional 128-pixel U-Net inference for the classification adapter."""
from pathlib import Path

import cv2
import numpy as np

from src.common.contracts import DamageType, Severity

CHANNELS = ("blur", "noise", "scratch", "partial_missing", "low_contrast")
UNSAFE = (DamageType.SCRATCH, DamageType.PARTIAL_MISSING)
SIZE = 128


def build_localizer():
    """Reference two-level U-Net. Outputs independent per-class logits."""
    from torch import cat, nn

    def block(inputs, outputs):
        return nn.Sequential(
            nn.Conv2d(inputs, outputs, 3, padding=1), nn.BatchNorm2d(outputs), nn.ReLU(),
            nn.Conv2d(outputs, outputs, 3, padding=1), nn.BatchNorm2d(outputs), nn.ReLU(),
        )

    class UNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc1 = block(1, 16)
            self.enc2 = block(16, 32)
            self.pool = nn.MaxPool2d(2)
            self.bottleneck = block(32, 64)
            self.up2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
            self.dec2 = block(64, 32)
            self.up1 = nn.ConvTranspose2d(32, 16, 2, stride=2)
            self.dec1 = block(32, 16)
            self.out = nn.Conv2d(16, len(CHANNELS), 1)

        def forward(self, x):
            a = self.enc1(x)
            b = self.enc2(self.pool(a))
            c = self.bottleneck(self.pool(b))
            d = self.dec2(cat((self.up2(c), b), dim=1))
            return self.out(self.dec1(cat((self.up1(d), a), dim=1)))

    return UNet()


class TorchDamageLocalizer:
    """Return a primary damage mask in original coordinates.

    Resize sigmoid probabilities with INTER_LINEAR before thresholding.
    Scratch and partial missing use unsafe_exclusion_threshold (default 0.10)
    for both damage and exclusion. Other labels use threshold (default 0.35).
    """

    def __init__(self, weights: Path, device: str = "cpu") -> None:
        try:
            import torch
        except ModuleNotFoundError as exc:
            raise RuntimeError("Install requirements-training.txt for localization") from exc

        self._device = torch.device(device)
        data = torch.load(Path(weights), map_location=self._device, weights_only=True)
        if not isinstance(data, dict) or data.get("image_size", SIZE) != SIZE:
            raise ValueError("Expected a 128-pixel localization checkpoint")
        self._channels = tuple(data.get("localization_classes", CHANNELS))
        if sorted(self._channels) != sorted(CHANNELS):
            raise ValueError("Invalid localization_classes")
        self._threshold = float(data.get("threshold", 0.35))
        self._unsafe = float(data.get("unsafe_exclusion_threshold", 0.10))
        if not 0 < self._unsafe <= self._threshold < 1:
            raise ValueError("Invalid localization thresholds")
        state = data.get("model_state", data.get("model_state_dict", data.get("state_dict", data)))
        self._model = build_localizer().to(self._device)
        self._model.load_state_dict(state, strict=True)
        self._model.eval()

    def localize(self, image: np.ndarray, damage_type: DamageType,
                 severity: Severity) -> np.ndarray | None:
        """True marks damage. None means unavailable. Empty masks remain empty."""
        import torch

        if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
            raise TypeError("Expected a grayscale uint8 ndarray")
        if image.ndim != 2 or not image.size:
            raise ValueError("Expected a nonempty H x W image")
        if not isinstance(damage_type, DamageType) or not isinstance(severity, Severity):
            raise TypeError("Expected DamageType and Severity")
        if (damage_type == DamageType.CLEAN) != (severity == Severity.NONE):
            raise ValueError("Only clean images have severity none")
        if damage_type == DamageType.CLEAN:
            return None

        resized = cv2.resize(image, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        inputs = torch.from_numpy(resized.astype(np.float32) / 255.0)[None, None]
        with torch.no_grad():
            logits = self._model(inputs.to(self._device))[0, self._channels.index(damage_type.value)]
            if not torch.isfinite(logits).all():
                return None
            probabilities = logits.sigmoid().cpu().numpy()
        h, w = image.shape
        aligned = cv2.resize(probabilities, (w, h), interpolation=cv2.INTER_LINEAR)
        return aligned >= (self._unsafe if damage_type in UNSAFE else self._threshold)
