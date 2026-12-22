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
    from collections import OrderedDict
    from torch import cat, nn

    def block(inputs, outputs):
        return nn.Sequential(OrderedDict(layers=nn.Sequential(
            nn.Conv2d(inputs, outputs, 3, padding=1), nn.BatchNorm2d(outputs), nn.ReLU(),
            nn.Conv2d(outputs, outputs, 3, padding=1), nn.BatchNorm2d(outputs), nn.ReLU(),
        )))

    class UNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder1 = block(1, 16)
            self.encoder2 = block(16, 32)
            self.pool = nn.MaxPool2d(2)
            self.bottleneck = block(32, 64)
            self.up2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
            self.decoder2 = block(64, 32)
            self.up1 = nn.ConvTranspose2d(32, 16, 2, stride=2)
            self.decoder1 = block(32, 16)
            self.head = nn.Conv2d(16, len(CHANNELS), 1)

        def forward(self, x):
            a = self.encoder1(x)
            b = self.encoder2(self.pool(a))
            c = self.bottleneck(self.pool(b))
            d = self.decoder2(cat((self.up2(c), b), dim=1))
            return self.head(self.decoder1(cat((self.up1(d), a), dim=1)))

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
        overrides = data.get("localization_thresholds", {})
        if not isinstance(overrides, dict) or set(overrides).difference(CHANNELS):
            raise ValueError("Invalid localization_thresholds")
        self._cutoffs = {}
        for name in CHANNELS:
            kind = DamageType(name)
            default = self._unsafe if kind in UNSAFE else self._threshold
            value = overrides.get(name, default)
            if not isinstance(value, (int, float)) or not 0 < value < 1:
                raise ValueError(f"Invalid threshold for {name}")
            if kind in UNSAFE and value > self._unsafe:
                raise ValueError(f"Cannot relax unsafe exclusion for {name}")
            self._cutoffs[kind] = value
        state = data.get("model_state", data.get("model_state_dict", data.get("state_dict", data)))
        self._model = build_localizer().to(self._device)
        self._model.load_state_dict(state, strict=True)
        self._model.eval()

    def localize(self, image: np.ndarray, damage_type: DamageType,
                 severity: Severity) -> np.ndarray | None:
        """True marks damage. None means unavailable. Empty masks remain empty."""
        masks = self.localize_with_exclusions(image, damage_type, severity)
        return None if masks is None else masks[0]

    def localize_with_exclusions(self, image: np.ndarray, damage_type: DamageType,
                                 severity: Severity) -> tuple[np.ndarray, np.ndarray] | None:
        """Return primary damage and independent unsafe regions from one pass."""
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
            logits = self._model(inputs.to(self._device))[0]
            if not torch.isfinite(logits).all():
                return None
            probabilities = logits.sigmoid().cpu().numpy()
        h, w = image.shape

        def aligned(kind):
            channel = probabilities[self._channels.index(kind.value)]
            return cv2.resize(channel, (w, h), interpolation=cv2.INTER_LINEAR)

        primary = aligned(damage_type)
        damage = primary >= self._cutoffs[damage_type]
        excluded = np.zeros(image.shape, dtype=bool)
        for kind in UNSAFE:
            excluded |= damage if kind == damage_type else aligned(kind) >= self._cutoffs[kind]
        return damage, excluded
