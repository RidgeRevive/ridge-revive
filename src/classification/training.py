"""PyTorch training loop kept separate from the NumPy-only core tests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.classification.dataset import DatasetRecord, load_grayscale, read_manifest, split_by_subject
from src.classification.metrics import classification_metrics
from src.classification.model import (
    DAMAGE_CLASSES,
    DAMAGE_TO_INDEX,
    SEVERITY_CLASSES,
    SEVERITY_TO_INDEX,
    DamageClassifierNet,
)


class FingerprintDamageDataset(Dataset):
    """Resized grayscale images with labels.

    With ``augment`` every training read applies a random flip and a random
    multiple-of-90-degree rotation. Damage type and severity do not depend on
    orientation, so the labels stay valid.
    """

    def __init__(self, records: list[DatasetRecord], image_size: int = 128,
                 augment: bool = False, seed: int = 0) -> None:
        if not records:
            raise ValueError("records cannot be empty")
        if image_size < 16:
            raise ValueError("image_size must be at least 16")
        self.records = list(records)
        self.image_size = int(image_size)
        self.augment = bool(augment)
        self._rng = np.random.default_rng(seed)
        self._cache: dict[int, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.records)

    def _image(self, index: int) -> np.ndarray:
        if index not in self._cache:
            image = load_grayscale(self.records[index].path)
            self._cache[index] = cv2.resize(image, (self.image_size, self.image_size),
                                            interpolation=cv2.INTER_AREA)
        return self._cache[index]

    def __getitem__(self, index: int):
        record = self.records[index]
        image = self._image(index)
        if self.augment:
            if self._rng.random() < 0.5:
                image = image[:, ::-1]
            image = np.rot90(image, int(self._rng.integers(4)))
        tensor = torch.from_numpy(np.ascontiguousarray(image).astype(np.float32) / 255.0).unsqueeze(0)
        return (
            tensor,
            DAMAGE_TO_INDEX[record.damage_type],
            SEVERITY_TO_INDEX[record.severity],
        )


def inverse_frequency_weights(labels: list[int], class_count: int) -> torch.Tensor:
    """Weight each class by total / (classes * count); absent classes get 0."""
    counts = np.bincount(np.asarray(labels, int), minlength=class_count).astype(np.float64)
    weights = np.divide(counts.sum(), class_count * counts, out=np.zeros(class_count),
                        where=counts > 0)
    return torch.tensor(weights, dtype=torch.float32)


def _run_epoch(model, loader, optimizer, device, damage_weight=None, severity_weight=None):
    training = optimizer is not None
    model.train(training)
    damage_loss = nn.CrossEntropyLoss(weight=None if damage_weight is None else damage_weight.to(device))
    severity_loss = nn.CrossEntropyLoss(weight=None if severity_weight is None else severity_weight.to(device))
    total_loss = 0.0
    damage_truth: list[int] = []
    damage_predicted: list[int] = []
    severity_truth: list[int] = []
    severity_predicted: list[int] = []
    for images, damage_labels, severity_labels in loader:
        images = images.to(device)
        damage_labels = damage_labels.to(device)
        severity_labels = severity_labels.to(device)
        with torch.set_grad_enabled(training):
            damage_logits, severity_logits = model(images)
            loss = damage_loss(damage_logits, damage_labels) + severity_loss(
                severity_logits, severity_labels
            )
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        total_loss += float(loss.detach()) * images.shape[0]
        damage_truth.extend(damage_labels.cpu().tolist())
        damage_predicted.extend(damage_logits.argmax(1).cpu().tolist())
        severity_truth.extend(severity_labels.cpu().tolist())
        severity_predicted.extend(severity_logits.argmax(1).cpu().tolist())
    damage = classification_metrics(damage_truth, damage_predicted, len(DAMAGE_CLASSES))
    severity = classification_metrics(severity_truth, severity_predicted, len(SEVERITY_CLASSES))
    return {
        "loss": total_loss / len(loader.dataset),
        "damage_accuracy": damage.accuracy,
        "damage_macro_f1": damage.macro_f1,
        "severity_accuracy": severity.accuracy,
        "severity_macro_f1": severity.macro_f1,
        "damage_confusion_matrix": damage.confusion_matrix.tolist(),
        "severity_confusion_matrix": severity.confusion_matrix.tolist(),
    }


def train(
    manifest: Path,
    output: Path,
    epochs: int = 20,
    batch_size: int = 32,
    seed: int = 42,
    augment: bool = False,
    class_weights: bool = False,
    cosine: bool = False,
    select: str = "damage",
) -> dict:
    """Train and keep the epoch with the best validation damage macro F1.

    ``augment`` adds random flips and 90-degree rotations to training reads.
    ``class_weights`` weights both losses by inverse training class frequency
    (clean is 1 of every 16 images, so it is otherwise rarely predicted).
    """
    torch.manual_seed(seed)
    records = read_manifest(manifest)
    training, validation, test = split_by_subject(records, seed=seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DamageClassifierNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs) if cosine else None
    if select not in ("damage", "mean"):
        raise ValueError("select must be 'damage' or 'mean'")
    loaders = {
        "train": DataLoader(FingerprintDamageDataset(training, augment=augment, seed=seed),
                            batch_size, shuffle=True),
        "validation": DataLoader(FingerprintDamageDataset(validation), batch_size),
        "test": DataLoader(FingerprintDamageDataset(test), batch_size),
    }
    weights = (None, None)
    if class_weights:
        weights = (
            inverse_frequency_weights([DAMAGE_TO_INDEX[r.damage_type] for r in training], len(DAMAGE_CLASSES)),
            inverse_frequency_weights([SEVERITY_TO_INDEX[r.severity] for r in training], len(SEVERITY_CLASSES)),
        )
    history = []
    best_state = None
    best_score = -1.0
    for epoch in range(1, epochs + 1):
        train_metrics = _run_epoch(model, loaders["train"], optimizer, device, *weights)
        validation_metrics = _run_epoch(model, loaders["validation"], None, device)
        history.append({"epoch": epoch, "train": train_metrics, "validation": validation_metrics})
        if scheduler is not None:
            scheduler.step()
        score = validation_metrics["damage_macro_f1"]
        if select == "mean":  # damage and severity macro F1 equally
            score = 0.5 * (score + validation_metrics["severity_macro_f1"])
        if score > best_score:
            best_score = score
            # clone(): on CPU, .cpu() returns the same tensor, so without a copy the
            # "best" state would keep changing with training and end as the last epoch.
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    if best_state is None:  # pragma: no cover
        raise RuntimeError("Training produced no checkpoint")
    model.load_state_dict(best_state)
    test_metrics = _run_epoch(model, loaders["test"], None, device)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": best_state,
            "damage_classes": [label.value for label in DAMAGE_CLASSES],
            "severity_classes": [label.value for label in SEVERITY_CLASSES],
        },
        output,
    )
    report = {"configuration": {"seed": seed, "epochs": epochs, "batch_size": batch_size,
                                "augment": augment, "class_weights": class_weights,
                                "cosine": cosine,
                                "selection_metric": ("validation mean of damage and severity macro F1"
                                                     if select == "mean" else "validation damage_macro_f1")},
              "history": history, "test": test_metrics}
    output.with_suffix(".metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, default=Path("models/damage_classifier.pt"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--augment", action="store_true", help="random flips and 90-degree rotations")
    parser.add_argument("--class-weights", action="store_true", help="inverse-frequency loss weights")
    parser.add_argument("--cosine", action="store_true", help="cosine learning-rate schedule")
    parser.add_argument("--select", choices=("damage", "mean"), default="damage",
                        help="validation score for the kept epoch: damage macro F1, or its mean with severity")
    arguments = parser.parse_args()
    train(arguments.manifest, arguments.output, arguments.epochs, arguments.batch_size, arguments.seed,
          augment=arguments.augment, class_weights=arguments.class_weights,
          cosine=arguments.cosine, select=arguments.select)


if __name__ == "__main__":
    main()
