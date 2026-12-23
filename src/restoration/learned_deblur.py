"""Learned restoration for localized blur, noise and low contrast (needs PyTorch).

A small U-Net predicts a correction for the damaged pixels. Input: the image,
the damage mask and, for a multi-type model, one channel per damage type it
was trained on (the request's type is 1, the others 0). Output: a residual
added to the image inside the damage mask only, so verified pixels outside
it keep their values.

The network is trained on pairs of damaged and clean prints. Severe blur
removes most of the ridge pattern and the output there is partly an
estimate, so it is a team decision how to treat it (``severe``, applies to
blur only; noise and low contrast keep their ridges and are always restored):

- ``"skip"`` (default): the model does not touch severe blur; inside
  ``AdaptiveRestorer`` the classical path handles it as before.
- ``"exclude"``: the region is left out of matching (the shared contract
  then keeps its original pixels).
- ``"trust"``: the model output is written and matched.
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from src.common.contracts import DamageType, Gray, Mask, RestorationRequest, RestorationResult, Severity

PAD_MULTIPLE = 8
# Receptive-field radius of DeblurNet (two 3x3 convs per level, three levels):
# a written pixel this close to an exclusion may depend on unverified pixels.
RECEPTIVE_RADIUS = 24

try:
    import torch
    from torch import nn
except ModuleNotFoundError:  # The rest of the restoration package does not need PyTorch.
    torch = None
    nn = None


def pad_to_multiple(array: np.ndarray, multiple: int = PAD_MULTIPLE) -> np.ndarray:
    """Reflect-pad the bottom and right edges up to a multiple of ``multiple``."""
    h, w = array.shape[:2]
    ph, pw = (-h) % multiple, (-w) % multiple
    if not ph and not pw:
        return array
    return np.pad(array, ((0, ph), (0, pw)), mode="reflect")


SEVERITY_VALUE = {Severity.MILD: 1 / 3, Severity.MODERATE: 2 / 3, Severity.SEVERE: 1.0}


def input_channels(image: np.ndarray, mask: np.ndarray, kind: DamageType | None,
                   types: Sequence[DamageType], severity: Severity | None = None,
                   with_severity: bool = False) -> np.ndarray:
    """(C, H', W') float32 network input: image, mask, one channel per type,
    then (for severity-aware models) a constant channel with the severity."""
    channels = [pad_to_multiple(image.astype(np.float32) / 255.0),
                pad_to_multiple(mask.astype(np.float32))]
    for t in types:
        channels.append(np.full(channels[0].shape, 1.0 if t == kind else 0.0, np.float32))
    if with_severity:
        value = SEVERITY_VALUE.get(severity, 2 / 3)
        channels.append(np.full(channels[0].shape, value, np.float32))
    return np.stack(channels)


if nn is not None:

    def _block(cin: int, cout: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        )

    class DeblurNet(nn.Module):
        """Three-level U-Net: image, mask (and type channels) in, one residual out."""

        def __init__(self, width: int = 32, in_channels: int = 2) -> None:
            super().__init__()
            self.width = width
            self.down1, self.down2 = _block(in_channels, width), _block(width, 2 * width)
            self.bottom = _block(2 * width, 4 * width)
            self.up2 = nn.ConvTranspose2d(4 * width, 2 * width, 2, stride=2)
            self.dec2 = _block(4 * width, 2 * width)
            self.up1 = nn.ConvTranspose2d(2 * width, width, 2, stride=2)
            self.dec1 = _block(2 * width, width)
            self.out = nn.Conv2d(width, 1, 1)
            self.pool = nn.MaxPool2d(2)

        def forward(self, x):
            d1 = self.down1(x)
            d2 = self.down2(self.pool(d1))
            b = self.bottom(self.pool(d2))
            u2 = self.dec2(torch.cat([self.up2(b), d2], 1))
            u1 = self.dec1(torch.cat([self.up1(u2), d1], 1))
            return self.out(u1)

    def predict(model: "DeblurNet", images: np.ndarray, masks: np.ndarray,
                kinds: Sequence[DamageType | None] | None = None,
                types: Sequence[DamageType] = (),
                severities: Sequence[Severity | None] | None = None,
                with_severity: bool = False) -> np.ndarray:
        """Restore a batch (N, H, W) of uint8 images; pixels outside the masks are unchanged."""
        h, w = images.shape[1:]
        kinds = kinds if kinds is not None else [None] * len(images)
        severities = severities if severities is not None else [None] * len(images)
        x = np.stack([input_channels(i, m, k, types, v, with_severity)
                      for i, m, k, v in zip(images, masks, kinds, severities)])
        with torch.no_grad():
            residual = model(torch.from_numpy(x)).numpy()[:, 0, :h, :w]
        out = images.astype(np.float32) / 255.0 + residual * masks
        return np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8)


class LearnedDeblur:
    """Restorer for the damage types a trained ``DeblurNet`` checkpoint covers.

    A checkpoint without a ``types`` entry is a blur-only model.
    """

    SEVERE_MODES = ("skip", "exclude", "trust")

    def __init__(self, weights: Path, severe: str = "skip") -> None:
        if severe not in self.SEVERE_MODES:
            raise ValueError(f"severe must be one of {self.SEVERE_MODES}")
        if torch is None:
            raise RuntimeError("Install requirements-training.txt to use the learned restoration model")
        self.path = Path(weights)
        payload = torch.load(self.path, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict) or "model_state" not in payload:
            raise ValueError("Not a learned restoration checkpoint")
        self.types = tuple(DamageType(t) for t in payload.get("types", ()))
        self.handles = self.types or (DamageType.BLUR,)
        self.with_severity = bool(payload.get("severity_channel", False))
        self.model = DeblurNet(int(payload.get("width", 32)),
                               in_channels=2 + len(self.types) + int(self.with_severity))
        self.model.load_state_dict(payload["model_state"])
        self.model.eval()
        self.severe = severe

    def supports(self, damage_type: DamageType) -> bool:
        return damage_type in self.handles

    def takes(self, request: RestorationRequest) -> bool:
        """Whether this model should restore ``request``. Severe blur in "skip"
        mode is left to the classical restorer."""
        if not self.supports(request.damage_type):
            return False
        return not (request.damage_type == DamageType.BLUR and request.severity == Severity.SEVERE
                    and self.severe == "skip")

    def restore(self, request: RestorationRequest) -> RestorationResult:
        """Restore the damaged, verified pixels; excluded pixels keep their values."""
        image: Gray = request.image
        if not self.supports(request.damage_type):
            raise ValueError(f"This model does not restore {request.damage_type.value}")
        damage: Mask = (request.damage_mask if request.damage_mask is not None
                        else np.ones(image.shape, bool))
        target = damage & ~request.exclusion_mask
        severe_blur = request.damage_type == DamageType.BLUR and request.severity == Severity.SEVERE
        if not target.any() or (severe_blur and self.severe == "skip"):
            return RestorationResult(request, image, np.zeros(image.shape, bool))
        # Excluded pixels are never read: they enter as the mean of the verified ones.
        work = image.copy()
        if request.exclusion_mask.any():
            work[request.exclusion_mask] = int(image[~request.exclusion_mask].mean())
        restored = predict(self.model, work[None], target[None], [request.damage_type], self.types,
                           [request.severity], self.with_severity)[0]
        restored = np.where(target, restored, image).astype(np.uint8)
        unverified = np.zeros(image.shape, bool)
        if request.exclusion_mask.any():  # README rule 3: footprint touches exclusions.
            size = 2 * RECEPTIVE_RADIUS + 1
            near = cv2.dilate(request.exclusion_mask.astype(np.uint8), np.ones((size, size), np.uint8))
            unverified |= target & near.astype(bool)
        if severe_blur and self.severe == "exclude":
            # Excluded pixels keep their original values by contract, so the
            # region is shown unchanged and left out of matching.
            unverified |= target
        return RestorationResult(request, restored, unverified)
