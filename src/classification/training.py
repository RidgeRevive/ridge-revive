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
    def __init__(self, records: list[DatasetRecord], image_size: int = 128) -> None:
        if not records:
            raise ValueError("records cannot be empty")
        if image_size < 16:
            raise ValueError("image_size must be at least 16")
        self.records = list(records)
        self.image_size = int(image_size)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        image = load_grayscale(record.path)
        image = cv2.resize(image, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)
        tensor = torch.from_numpy(image.astype(np.float32) / 255.0).unsqueeze(0)
        return (
            tensor,
            DAMAGE_TO_INDEX[record.damage_type],
            SEVERITY_TO_INDEX[record.severity],
        )


def _run_epoch(model, loader, optimizer, device):
    training = optimizer is not None
    model.train(training)
    loss_function = nn.CrossEntropyLoss()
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
            loss = loss_function(damage_logits, damage_labels) + loss_function(
                severity_logits, severity_labels
            )
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        total_loss += float(loss) * images.shape[0]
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
) -> dict:
    torch.manual_seed(seed)
    records = read_manifest(manifest)
    training, validation, test = split_by_subject(records, seed=seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DamageClassifierNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loaders = {
        "train": DataLoader(FingerprintDamageDataset(training), batch_size, shuffle=True),
        "validation": DataLoader(FingerprintDamageDataset(validation), batch_size),
        "test": DataLoader(FingerprintDamageDataset(test), batch_size),
    }
    history = []
    best_state = None
    best_score = -1.0
    for epoch in range(1, epochs + 1):
        train_metrics = _run_epoch(model, loaders["train"], optimizer, device)
        validation_metrics = _run_epoch(model, loaders["validation"], None, device)
        history.append({"epoch": epoch, "train": train_metrics, "validation": validation_metrics})
        if validation_metrics["damage_macro_f1"] > best_score:
            best_score = validation_metrics["damage_macro_f1"]
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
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
    report = {"history": history, "test": test_metrics}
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
    arguments = parser.parse_args()
    train(arguments.manifest, arguments.output, arguments.epochs, arguments.batch_size, arguments.seed)


if __name__ == "__main__":
    main()
