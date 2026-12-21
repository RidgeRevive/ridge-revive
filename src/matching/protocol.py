"""Shared prepared-dataset verification, paired sampling and measurements."""
import csv
import re

import cv2
import numpy as np

from src.classification import SyntheticDamageGenerator, load_grayscale, load_mask
from src.common.contracts import DamageType, RestorationRequest
from src.features import FingerprintFeatureExtractor
from src.matching.ml_matcher import pair_features
from src.matching.training import LabeledPrint
from src.restoration.adaptive_restorer import AdaptiveRestorer


def verified_records(records, seed=42):
    """Replay generation from declared clean sources. Never infer safety from a blank path."""
    generator = SyntheticDamageGenerator(seed)
    sources = {}
    seen = set()
    for record in records:
        stem, kind, severity = record.path.stem.rsplit("__", 2)
        match = re.fullmatch(r"\d+-(\d+)__[MF]_(Left|Right)_(index|little|middle|ring|thumb)_finger", stem)
        if not match or match[1] != record.subject_id or (kind, severity) != (
                record.damage_type.value, record.severity.value):
            raise ValueError(f"Inconsistent label: {record.path.name}")
        finger = f"{match[2]}_{match[3]}"
        identity = (record.subject_id, finger)
        key = (identity, kind, severity)
        if key in seen:
            raise ValueError("Duplicate sample")
        seen.add(key)
        image = load_grayscale(record.path)
        if record.damage_type == DamageType.CLEAN:
            sources[identity] = (stem, image)
        if identity not in sources or sources[identity][0] != stem:
            raise ValueError("Missing corresponding clean source")
        sample = generator.generate(sources[identity][1], record.damage_type, record.severity)
        damage = load_mask(record.damage_mask_path, image.shape) if record.damage_mask_path else None
        if not np.array_equal(image, sample.image) or (
                damage is None and sample.damage_mask.any()) or (
                damage is not None and not np.array_equal(damage, sample.damage_mask)):
            raise ValueError(f"Generation mismatch: {record.path.name}")
        excluded = sample.exclusion_mask.copy()
        if record.exclusion_mask_path:
            excluded |= load_mask(record.exclusion_mask_path, image.shape)
        yield record, finger, RestorationRequest(image, record.damage_type, record.severity,
                                                 damage, excluded)


def extract(entry):
    cv2.setNumThreads(1)
    record, finger, request = entry
    result = AdaptiveRestorer().restore(request)
    pair = FingerprintFeatureExtractor().extract(result)
    row = dict(damage=record.damage_type.value, severity=record.severity.value,
               coverage=pair.verified_fraction, changed=int(np.any(result.restored != request.image)))
    for name, side in (("before", pair.before), ("after", pair.after)):
        row[name + "_points"] = len(side.detected)
        row[name + "_descriptors"] = side.descriptor_count
        row[name + "_reason"] = side.extraction.skip_reason or ""
    return LabeledPrint(record, finger, pair.before.extraction), pair.after.extraction, row


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def reference_pairs(samples):
    """Pair each damaged sample with its clean source and one other finger."""
    rng = np.random.default_rng(123)
    refs = {}
    for sample in samples:
        key, kind = sample[:2]
        if kind == DamageType.CLEAN:
            if key in refs:
                raise ValueError("Expected a single clean source per finger")
            refs[key] = sample
    keys = sorted(refs)
    for sample in samples:
        key, kind = sample[:2]
        if kind == DamageType.CLEAN:
            continue
        if key not in refs or len(keys) < 2:
            raise ValueError("Missing genuine or impostor reference")
        others = [k for k in keys if k != key]
        other = others[int(rng.integers(len(others)))]
        yield sample, refs[key], refs[other]


def trials(samples):
    for (_, _, before, after), genuine, impostor in reference_pairs(samples):
        yield True, before, after, genuine[2]
        yield False, before, after, impostor[2]


def extract_sample(entry):
    item, after, _ = extract(entry)
    return item.identity, item.record.damage_type, item.extraction, after


def measure(task):
    same, before, after, reference = task
    left = pair_features(before, reference)
    right = left if before == after else pair_features(after, reference)
    return same, left, right


def paired_data(measurements):
    """Keep zero-consensus scores, excluding only unavailable comparisons."""
    kept = [(same, a, b) for same, a, b in measurements
            if not a[0].skipped and not b[0].skipped]
    labels = [label for label, _, _ in kept]
    if len(set(labels)) != 2:
        raise ValueError("Both scored classes are required")
    stages = []
    for index in (1, 2):
        stages.append((np.array([r[index][0].similarity for r in kept]),
                       np.stack([r[index][1] for r in kept])))
    return labels, stages
