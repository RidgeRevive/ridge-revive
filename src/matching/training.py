"""Build supervised pairs from verified extractions and Student 2 manifest records."""
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from src.classification.dataset import DatasetRecord, split_by_subject
from src.common.contracts import DamageType
from src.features.types import ExtractionResult
from src.matching.ml_matcher import MLMatcher, pair_features


@dataclass(frozen=True)
class LabeledPrint:
    """Supply verified hand and digit, e.g. left_index, consistently across records."""

    record: DatasetRecord
    finger_id: str
    extraction: ExtractionResult

    def __post_init__(self):
        if not isinstance(self.finger_id, str) or not self.finger_id.strip():
            raise ValueError("A verified finger identifier is required")
        object.__setattr__(self, "finger_id", self.finger_id.strip().casefold())

    @property
    def identity(self):
        return self.record.subject_id, self.finger_id


def split_prints(samples: Sequence[LabeledPrint], seed: int = 42):
    """Split subjects before pairing. Keep all derivatives in the same partition."""
    by_path = {item.record.path: item for item in samples}
    if len(by_path) != len(samples):
        raise ValueError("Duplicate image path")
    groups = split_by_subject([item.record for item in samples], seed=seed)
    if not all(groups):
        raise ValueError("Need enough subjects for nonempty train, validation and test sets")
    return tuple(tuple(by_path[r.path] for r in group) for group in groups)


@dataclass(frozen=True)
class TrainingReport:
    model: MLMatcher
    genuine: int
    impostor: int
    skipped: int


def train_matcher(training: Sequence[LabeledPrint], seed: int = 42) -> TrainingReport:
    """Fit only on the training partition. Sample one clean reference per class per probe."""
    if len({s.record.path for s in training}) != len(training):
        raise ValueError("Duplicate image path")
    references = {}
    for item in training:
        if item.record.damage_type == DamageType.CLEAN:
            references.setdefault(item.identity, []).append(item)
    if len(references) < 2:
        raise ValueError("Need clean references for at least two fingers")

    rng = np.random.default_rng(seed)
    identities = list(references)
    index = {identity: i for i, identity in enumerate(identities)}
    rows, labels = [], []
    skipped = 0
    for probe in training:
        if probe.record.damage_type == DamageType.CLEAN:
            continue
        if probe.identity not in references:
            raise ValueError("No clean reference for probe finger")
        other = int(rng.integers(len(identities) - 1))
        if other >= index[probe.identity]:
            other += 1
        for identity in (probe.identity, identities[other]):
            options = references[identity]
            ref = options[int(rng.integers(len(options)))]
            result, values = pair_features(probe.extraction, ref.extraction)
            if result.skipped:
                skipped += 1
                continue
            rows.append(values)
            labels.append(int(identity == probe.identity))

    if len(set(labels)) != 2:
        raise ValueError("Need usable genuine and impostor pairs")
    model = fit_logistic(rows, labels)
    return TrainingReport(model, sum(labels), len(labels) - sum(labels), skipped)


def fit_pipeline(rows, labels):
    """Use identical scaling and logistic parameters for studies and export."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    pipeline = make_pipeline(StandardScaler(), LogisticRegression(
        class_weight="balanced", max_iter=1000))
    pipeline.fit(rows, labels)
    if not np.any(pipeline[0].var_):
        raise ValueError("Training pairs have no feature variation")
    return pipeline


def fit_logistic(rows, labels, *, threshold=None) -> MLMatcher:
    """Fit verified training pairs and export a standalone scorer."""
    pipeline = fit_pipeline(rows, labels)
    scaler, fit = pipeline[0], pipeline[1]
    # Fold standardization into the coefficients for NumPy-only inference.
    weights = fit.coef_[0] / scaler.scale_
    bias = float(fit.intercept_[0] - weights @ scaler.mean_)
    return MLMatcher(tuple(weights.tolist()), bias, threshold)
