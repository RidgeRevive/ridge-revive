"""Optional PyTorch multi-task CNN for damage type and severity."""

from src.common.contracts import DamageType, Severity

DAMAGE_CLASSES = tuple(DamageType)
SEVERITY_CLASSES = tuple(Severity)
DAMAGE_TO_INDEX = {label: index for index, label in enumerate(DAMAGE_CLASSES)}
SEVERITY_TO_INDEX = {label: index for index, label in enumerate(SEVERITY_CLASSES)}

try:
    import torch
    from torch import nn
except ModuleNotFoundError:  # Core contract tests intentionally do not require PyTorch.
    torch = None
    nn = None


if nn is not None:

    class DamageClassifierNet(nn.Module):
        """Compact shared encoder with separate damage and severity heads."""

        def __init__(self) -> None:
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(1, 24, 5, padding=2),
                nn.BatchNorm2d(24),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                nn.Conv2d(24, 48, 3, padding=1),
                nn.BatchNorm2d(48),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                nn.Conv2d(48, 96, 3, padding=1),
                nn.BatchNorm2d(96),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d(1),
            )
            self.dropout = nn.Dropout(0.25)
            self.damage_head = nn.Linear(96, len(DAMAGE_CLASSES))
            self.severity_head = nn.Linear(96, len(SEVERITY_CLASSES))

        def forward(self, image):
            encoded = self.features(image).flatten(1)
            encoded = self.dropout(encoded)
            return self.damage_head(encoded), self.severity_head(encoded)

else:

    class DamageClassifierNet:  # type: ignore[no-redef]
        def __init__(self) -> None:
            raise RuntimeError(
                "PyTorch is not installed. Install requirements-training.txt first."
            )
