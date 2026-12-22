"""Damage classification and dataset preparation public API."""

from src.classification.augmentation import SyntheticDamageGenerator, SyntheticSample
from src.classification.dataset import (
    DatasetRecord,
    load_grayscale,
    load_mask,
    read_manifest,
    split_by_subject,
    write_manifest,
)
from src.classification.metrics import ClassificationMetrics, classification_metrics
from src.classification.inference import DamageLocalizer, TorchDamageClassifier
from src.classification.localizer import TorchDamageLocalizer
from src.classification.prediction import DamagePrediction

__all__ = [
    "ClassificationMetrics",
    "DamageLocalizer",
    "DamagePrediction",
    "DatasetRecord",
    "SyntheticDamageGenerator",
    "SyntheticSample",
    "TorchDamageClassifier",
    "TorchDamageLocalizer",
    "classification_metrics",
    "load_grayscale",
    "load_mask",
    "read_manifest",
    "split_by_subject",
    "write_manifest",
]
