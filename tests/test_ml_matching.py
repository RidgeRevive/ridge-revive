"""Synthetic checks of matching labels, training and inference."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from src.classification import DatasetRecord, read_manifest, write_manifest
from src.common.contracts import DamageType, Severity
from src.features.types import ExtractionResult, FeatureSet, Minutia, MinutiaType
from src.matching import MLMatcher
from src.matching.training import LabeledPrint, split_prints, train_matcher


# Training needs scikit-learn (src/matching/requirements-training.txt).
NEEDS_SKLEARN = unittest.skipUnless(find_spec("sklearn"), "scikit-learn is not installed")


def sample(subject, finger, clean=True, blocked=False):
    kind = DamageType.CLEAN if clean else DamageType.NOISE
    severity = Severity.NONE if clean else Severity.MILD
    record = DatasetRecord(Path(f"{subject}-{finger}-{kind.value}.png"), str(subject), kind, severity)
    if blocked:
        return LabeledPrint(record, finger, ExtractionResult(None, "No verified region"))
    coords = [(10, 10), (40, 15), (20, 60), (60 if finger == "left_index" else 90, 70)]
    points = tuple(Minutia(x + int(clean), y, MinutiaType.ENDING, 0, 1) for x, y in coords)
    rows = tuple(tuple(row) for row in np.eye(4, 25))
    return LabeledPrint(record, finger, ExtractionResult(FeatureSet(points, rows)))


def examples(subject=1):
    return [sample(subject, finger, clean) for finger in ("left_index", "right_index")
            for clean in (True, False)]


class MLMatchingTests(unittest.TestCase):
    @NEEDS_SKLEARN
    def test_same_subject_different_fingers_and_held_out_scoring(self):
        report = train_matcher(examples())
        self.assertEqual((report.genuine, report.impostor, report.skipped), (2, 2, 0))
        ref, probe, other, _ = examples(2)
        same = report.model.match(probe.extraction, ref.extraction)
        different = report.model.match(probe.extraction, other.extraction)
        self.assertEqual(len(different.pairs), 3)
        self.assertEqual(len(same.pairs), 4)
        self.assertTrue(0 < different.similarity < same.similarity < 100)

    def test_subject_split_after_manifest_roundtrip(self):
        records = [item for i in range(10) for item in examples(i)]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "manifest.csv"
            write_manifest([s.record for s in records], path)
            loaded = [LabeledPrint(r, s.finger_id, s.extraction)
                      for r, s in zip(read_manifest(path), records)]
        groups = split_prints(loaded)
        subjects = [{item.record.subject_id for item in g} for g in groups]
        self.assertEqual(sum(map(len, subjects)), 10)
        self.assertEqual(len(set.union(*subjects)), 10)
        self.assertEqual(sum(map(len, groups)), len(records))

    @NEEDS_SKLEARN
    def test_blocked_extractions_do_not_receive_scores(self):
        blocked = sample(1, "left_index", False, True)
        items = examples()
        items[1] = blocked
        report = train_matcher(items)
        self.assertEqual(report.skipped, 2)
        result = report.model.match(blocked.extraction, items[0].extraction)
        self.assertIsNone(result.similarity)
        self.assertTrue(result.skipped)

    def test_missing_labels_and_duplicate_records(self):
        items = examples()
        with self.assertRaises(ValueError):
            LabeledPrint(items[0].record, " ", items[0].extraction)
        with self.assertRaises(ValueError):
            train_matcher(items + items)
        with self.assertRaises(ValueError):
            train_matcher(items[:2])
        with self.assertRaises(ValueError):
            train_matcher(items + [sample(1, "left_thumb", False)])
        with self.assertRaises(ValueError):
            train_matcher(items[::2])

    @NEEDS_SKLEARN
    def test_zero_consensus_stays_zero(self):
        items = examples()
        model = train_matcher(items).model
        left = items[0].extraction
        rows = tuple(tuple(row) for row in -np.eye(4, 25))
        right = ExtractionResult(FeatureSet(left.features.minutiae, rows))
        self.assertEqual(model.match(left, right).similarity, 0)

    @NEEDS_SKLEARN
    def test_json_roundtrip_and_schema(self):
        items = examples()
        model = train_matcher(items).model
        with TemporaryDirectory() as folder:
            path = Path(folder) / "matcher.json"
            model.save(path)
            self.assertEqual(model, MLMatcher.load(path))
            path.write_text('{"columns": []}', encoding="utf-8")
            with self.assertRaises(ValueError):
                MLMatcher.load(path)

    def test_frozen_threshold_roundtrip(self):
        model = MLMatcher((0.0,) * 6, 0.0, 62.69864214191509)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "matcher.json"
            model.save(path)
            self.assertEqual(model, MLMatcher.load(path))
        for threshold in (0, 101, float("nan")):
            with self.assertRaises(ValueError):
                MLMatcher(model.weights, model.intercept, threshold)


class MinimumPairsTests(unittest.TestCase):
    def test_min_pairs_blocks_weak_matches_and_round_trips(self):
        from src.matching.ml_matcher import _COLUMNS
        from src.matching.types import MatchResult

        model = MLMatcher((0.0,) * len(_COLUMNS), 0.0, threshold=50.0, min_pairs=5)
        weak = MatchResult(99.0, pairs=((0, 0), (1, 1), (2, 2)))
        strong = MatchResult(99.0, pairs=tuple((i, i) for i in range(5)))
        self.assertFalse(model.accepts(weak))
        self.assertTrue(model.accepts(strong))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "model.json"
            model.save(path)
            self.assertEqual(MLMatcher.load(path).min_pairs, 5)
        with self.assertRaises(ValueError):
            MLMatcher(model.weights, 0.0, threshold=50.0, min_pairs=-1)
