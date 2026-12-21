"""Manifest, Unicode-safe image I/O and leakage-safe dataset splitting."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np

from src.common.contracts import DamageType, Severity


@dataclass(frozen=True)
class DatasetRecord:
    """One labeled image in a local dataset manifest."""

    path: Path
    subject_id: str
    damage_type: DamageType
    severity: Severity
    damage_mask_path: Path | None = None
    exclusion_mask_path: Path | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "path", Path(self.path))
        if not self.subject_id or not self.subject_id.strip():
            raise ValueError("subject_id cannot be empty")
        if not isinstance(self.damage_type, DamageType):
            raise TypeError("damage_type must be a DamageType")
        if not isinstance(self.severity, Severity):
            raise TypeError("severity must be a Severity")
        if (self.damage_type == DamageType.CLEAN) != (self.severity == Severity.NONE):
            raise ValueError("Only clean samples may have severity none")
        for name in ("damage_mask_path", "exclusion_mask_path"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, Path(value))


def _decode(path: Path, flag: int) -> np.ndarray:
    path = Path(path)
    try:
        encoded = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"Cannot read image: {path}") from exc
    if not encoded:
        raise ValueError(f"Image is empty: {path}")
    image = cv2.imdecode(np.frombuffer(encoded, np.uint8), flag)
    if image is None or not image.size:
        raise ValueError(f"Image decode failed: {path}")
    return image


def load_grayscale(path: Path) -> np.ndarray:
    """Read a grayscale uint8 image from paths containing Unicode."""
    image = _decode(Path(path), cv2.IMREAD_GRAYSCALE)
    if image.dtype != np.uint8 or image.ndim != 2:
        raise ValueError(f"Expected an 8-bit grayscale image: {path}")
    return np.array(image, copy=True, order="C")


def load_mask(path: Path, shape: tuple[int, int] | None = None) -> np.ndarray:
    """Read a binary mask; every nonzero source value becomes ``True``."""
    mask = _decode(Path(path), cv2.IMREAD_GRAYSCALE) != 0
    if shape is not None and mask.shape != shape:
        raise ValueError(f"Mask {path} is not aligned with image shape {shape}")
    return np.array(mask, dtype=np.bool_, copy=True, order="C")


_FIELDS = (
    "path",
    "subject_id",
    "damage_type",
    "severity",
    "damage_mask_path",
    "exclusion_mask_path",
)


def _relative_or_absolute(value: str, root: Path) -> Path | None:
    if not value:
        return None
    path = Path(value)
    return path if path.is_absolute() else root / path


def read_manifest(path: Path) -> list[DatasetRecord]:
    """Read the CSV manifest without loading biometric images."""
    path = Path(path)
    try:
        stream = path.open("r", encoding="utf-8-sig", newline="")
    except OSError as exc:
        raise ValueError(f"Cannot read manifest: {path}") from exc
    records: list[DatasetRecord] = []
    with stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or not set(_FIELDS).issubset(reader.fieldnames):
            raise ValueError(f"Manifest must contain: {', '.join(_FIELDS)}")
        for line, row in enumerate(reader, start=2):
            try:
                records.append(
                    DatasetRecord(
                        _relative_or_absolute(row["path"], path.parent),
                        row["subject_id"].strip(),
                        DamageType(row["damage_type"].strip()),
                        Severity(row["severity"].strip()),
                        _relative_or_absolute(row["damage_mask_path"], path.parent),
                        _relative_or_absolute(row["exclusion_mask_path"], path.parent),
                    )
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid manifest row {line}: {exc}") from exc
    if not records:
        raise ValueError("Manifest contains no samples")
    return records


def _manifest_value(value: Path | None, root: Path) -> str:
    if value is None:
        return ""
    try:
        return str(value.relative_to(root))
    except ValueError:
        return str(value)


def write_manifest(records: Iterable[DatasetRecord], path: Path) -> None:
    """Write labels and paths only; image data remains outside Git."""
    path = Path(path)
    materialized = list(records)
    if not materialized:
        raise ValueError("Cannot write an empty manifest")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=_FIELDS)
        writer.writeheader()
        for record in materialized:
            writer.writerow(
                {
                    "path": _manifest_value(record.path, path.parent),
                    "subject_id": record.subject_id,
                    "damage_type": record.damage_type.value,
                    "severity": record.severity.value,
                    "damage_mask_path": _manifest_value(record.damage_mask_path, path.parent),
                    "exclusion_mask_path": _manifest_value(record.exclusion_mask_path, path.parent),
                }
            )


def _split_counts(total: int, ratios: Sequence[float]) -> list[int]:
    raw = np.asarray(ratios, dtype=float) * total
    counts = np.floor(raw).astype(int)
    for index in np.argsort(-(raw - counts))[: total - int(counts.sum())]:
        counts[index] += 1
    return counts.tolist()


def split_by_subject(
    records: Sequence[DatasetRecord],
    ratios: Sequence[float] = (0.7, 0.15, 0.15),
    seed: int = 42,
) -> tuple[list[DatasetRecord], ...]:
    """Split whole subjects, never impressions, across dataset partitions."""
    if not records:
        raise ValueError("records cannot be empty")
    values = np.asarray(ratios, dtype=float)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("ratios must contain at least two finite values")
    if (values <= 0).any() or not np.isclose(values.sum(), 1.0):
        raise ValueError("ratios must be positive and sum to one")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError("seed must be an integer")
    subjects = sorted({record.subject_id for record in records})
    if len(subjects) < len(values):
        raise ValueError("Not enough subjects to create every requested split")
    np.random.default_rng(int(seed)).shuffle(subjects)
    counts = _split_counts(len(subjects), values)
    offsets = np.cumsum([0, *counts])
    groups = [set(subjects[offsets[i] : offsets[i + 1]]) for i in range(len(counts))]
    return tuple(
        [record for record in records if record.subject_id in group] for group in groups
    )
