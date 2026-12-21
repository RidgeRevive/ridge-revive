"""Prepared-data adapter checks using synthetic fixtures only."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from src.classification.prepare import prepare_dataset
from src.matching.protocol import verified_records


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        source = root / "source"
        source.mkdir()
        pixels = np.arange(96 * 103, dtype=np.uint8).reshape(103, 96)
        cv2.imwrite(str(source / "1__M_Left_index_finger.png"), pixels)
        self.records = prepare_dataset(source, root / "output")

    def test_verified_generator_masks(self):
        samples = list(verified_records(self.records))
        self.assertEqual(len(samples), 16)
        self.assertEqual(sum(req.exclusion_mask.any() for _, _, req in samples), 6)
        self.assertTrue(all(finger == "Left_index" for _, finger, _ in samples))

    def test_mismatched_seed_fails_closed(self):
        with self.assertRaises(ValueError):
            list(verified_records(self.records, seed=1))

    def test_duplicate_rejected(self):
        with self.assertRaises(ValueError):
            list(verified_records(self.records[:1] * 2))
