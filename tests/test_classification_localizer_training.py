"""Single-label supervision and checkpoint compatibility."""
from dataclasses import replace
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from src.classification.dataset import DatasetRecord, write_manifest
from src.classification.localizer import CHANNELS, SIZE, UNSAFE, TorchDamageLocalizer
from src.classification.localizer_training import sample, train
from src.common.contracts import DamageType, Severity


class LocalizerTrainingTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.image = np.full((160, 192), 125, np.uint8)
        mask = np.zeros_like(self.image)
        mask[35, 67] = 255
        for name, data in [('image', self.image), ('mask', mask),
                           ('empty', mask * 0), ('small', mask[:10])]:
            (self.root / (name + '.png')).write_bytes(cv2.imencode('.png', data)[1].tobytes())
        self.record = DatasetRecord(self.root / 'image.png', '1', DamageType.SCRATCH,
                                    Severity.MILD, self.root / 'mask.png', self.root / 'mask.png')

    def test_thin_scratch_survives_and_input_is_not_masked(self):
        image, labels = sample(self.record)
        np.testing.assert_allclose(image, 125 / 255)
        self.assertEqual(labels.shape, (5, SIZE, SIZE))
        self.assertEqual(np.flatnonzero(labels.any((1, 2))).tolist(), [CHANNELS.index('scratch')])

    def test_only_explicit_clean_is_negative(self):
        clean = replace(self.record, damage_type=DamageType.CLEAN, severity=Severity.NONE,
                        damage_mask_path=None, exclusion_mask_path=None)
        self.assertFalse(sample(clean)[1].any())
        with self.assertRaises(ValueError):
            sample(replace(clean, exclusion_mask_path=self.record.exclusion_mask_path))

    def test_reject_ambiguous_or_unaligned_labels(self):
        for args in [dict(damage_mask_path=None), dict(exclusion_mask_path=None),
                     dict(damage_mask_path=self.root / 'empty.png'),
                     dict(exclusion_mask_path=self.root / 'empty.png'),
                     dict(damage_mask_path=self.root / 'small.png'),
                     dict(exclusion_mask_path=self.root / 'small.png'),
                     dict(damage_type=DamageType.BLUR)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                sample(replace(self.record, **args))

    @unittest.skipUnless(find_spec("torch"), "Optional training dependency")
    def test_train_and_load(self):
        records = [replace(self.record, subject_id=str(i), damage_type=DamageType(c),
                           exclusion_mask_path=self.record.exclusion_mask_path
                           if DamageType(c) in UNSAFE else None)
                   for i in range(10) for c in CHANNELS]
        manifest = self.root / "manifest.csv"
        write_manifest(records, manifest)
        output = self.root / "model.pt"
        train(manifest, output, epochs=1, batch_size=5)
        report = json.loads(output.with_suffix(".metrics.json").read_text())
        self.assertEqual(report["split_sizes"], [35, 10, 5])
        self.assertEqual(report["configuration"]["best_epoch"], 1)
        self.assertEqual(set(report["test"]["classes"]), set(CHANNELS))
        primary, excluded = TorchDamageLocalizer(output).localize_with_exclusions(
            self.image, DamageType.SCRATCH, Severity.MILD)
        self.assertEqual(primary.shape, self.image.shape)
        self.assertEqual(excluded.dtype, np.bool_)
        self.assertFalse((primary & ~excluded).any())
        with self.assertRaises(ValueError):
            train(manifest, output, epochs=1)
