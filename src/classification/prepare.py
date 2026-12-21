"""Build a local labeled dataset from clean fingerprint images."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import cv2
import numpy as np

from src.classification.augmentation import SyntheticDamageGenerator
from src.classification.dataset import DatasetRecord, load_grayscale, write_manifest
from src.common.contracts import DamageType, Severity


_IMAGE_SUFFIXES = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}
_DAMAGED = tuple(label for label in DamageType if label != DamageType.CLEAN)
_LEVELS = (Severity.MILD, Severity.MODERATE, Severity.SEVERE)


def subject_from_name(path: Path) -> str:
    """Read SOCOFing's numeric subject prefix, with a generic fallback."""
    match = re.match(r"([^_]+)__", path.stem)
    subject = match.group(1) if match else path.stem.split("_", 1)[0]
    if not subject:
        raise ValueError(f"Cannot infer subject from filename: {path.name}")
    return subject


def _write_png(path: Path, image: np.ndarray) -> None:
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise ValueError(f"PNG encoding failed: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded.tobytes())


def prepare_dataset(source: Path, output: Path, seed: int = 42) -> list[DatasetRecord]:
    """Generate local images, aligned masks and a UTF-8 manifest.

    The caller must point ``source`` at clean/original impressions. Existing
    generated files with the same names are replaced deterministically.
    """
    source, output = Path(source), Path(output)
    if not source.is_dir():
        raise ValueError(f"Source directory does not exist: {source}")
    images = sorted(
        path for path in source.rglob("*") if path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES
    )
    if not images:
        raise ValueError(f"No supported fingerprint images found in: {source}")
    generator = SyntheticDamageGenerator(seed)
    records: list[DatasetRecord] = []
    for ordinal, source_path in enumerate(images):
        clean = load_grayscale(source_path)
        subject = subject_from_name(source_path)
        base = f"{ordinal:06d}-{source_path.stem}"
        clean_path = output / "images" / f"{base}__clean__none.png"
        _write_png(clean_path, clean)
        records.append(DatasetRecord(clean_path, subject, DamageType.CLEAN, Severity.NONE))
        for damage_type in _DAMAGED:
            for severity in _LEVELS:
                sample = generator.generate(clean, damage_type, severity)
                tag = f"{base}__{damage_type.value}__{severity.value}"
                image_path = output / "images" / f"{tag}.png"
                damage_path = output / "masks" / f"{tag}__damage.png"
                _write_png(image_path, sample.image)
                _write_png(damage_path, sample.damage_mask.astype(np.uint8) * 255)
                exclusion_path = None
                if sample.exclusion_mask.any():
                    exclusion_path = output / "masks" / f"{tag}__exclusion.png"
                    _write_png(exclusion_path, sample.exclusion_mask.astype(np.uint8) * 255)
                records.append(
                    DatasetRecord(
                        image_path,
                        subject,
                        damage_type,
                        severity,
                        damage_path,
                        exclusion_path,
                    )
                )
    write_manifest(records, output / "manifest.csv")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Directory containing clean fingerprints")
    parser.add_argument("--output", type=Path, default=Path("data/prepared"))
    parser.add_argument("--seed", type=int, default=42)
    arguments = parser.parse_args()
    records = prepare_dataset(arguments.source, arguments.output, arguments.seed)
    print(f"Prepared {len(records)} samples at {arguments.output}")


if __name__ == "__main__":
    main()
