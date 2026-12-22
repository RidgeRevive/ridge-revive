import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from src.classification import TorchDamageLocalizer
from src.classification.inference import prediction_with_localizer
from src.classification.localizer import CHANNELS, build_localizer
from src.classification.model import torch
from src.common.contracts import DamageType as D, Severity as S


class FallbackTests(unittest.TestCase):
    def test_backend_failure_preserves_labels_and_blocks_unsafe_matching(self):
        backend = Mock()
        backend.localize.side_effect = RuntimeError("worker failure")
        for kind in (D.SCRATCH, D.PARTIAL_MISSING, D.NOISE):
            with self.assertLogs('src.classification.inference', 'WARNING'):
                p = prediction_with_localizer(np.zeros((9, 7), np.uint8), kind, S.MILD, .8, backend)
            self.assertEqual((p.damage_type, p.severity, p.confidence), (kind, S.MILD, .8))
            self.assertIsNone(p.damage_mask)
            self.assertEqual(p.exclusion_mask.all(), kind != D.NOISE)


@unittest.skipUnless(torch is not None, "PyTorch is optional")
class LocalizerTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "localizer.pt"
        self.image = np.zeros((73, 191), np.uint8)
        self.image[4:31, 33:65] = 255
        net = build_localizer()
        with torch.no_grad():
            for p in net.parameters():
                p.zero_()
            net.head.bias.fill_(-1.4)  # sigmoid is about 0.198
        self.data = dict(model_state=net.state_dict(), image_size=128,
                         localization_classes=list(CHANNELS))
        torch.save(self.data, self.path)

    def test_thresholds_determinism_and_load_once(self):
        original = self.image.copy()
        with patch.object(torch, "load", wraps=torch.load) as load:
            adapter = TorchDamageLocalizer(self.path)
            for kind in (D.SCRATCH, D.PARTIAL_MISSING, D.NOISE, D.BLUR, D.LOW_CONTRAST):
                mask = adapter.localize(self.image, kind, S.MILD)
                self.assertEqual(mask.shape, original.shape)
                self.assertEqual(mask.dtype, np.bool_)
                self.assertTrue((mask == (kind in (D.SCRATCH, D.PARTIAL_MISSING))).all())
                np.testing.assert_array_equal(mask, adapter.localize(self.image, kind, S.MILD))
            load.assert_called_once()
        np.testing.assert_array_equal(self.image, original)

    def test_channel_order_and_alignment(self):
        self.data.update(localization_classes=list(reversed(CHANNELS)), threshold=.6)
        torch.save(self.data, self.path)
        adapter = TorchDamageLocalizer(self.path)

        def forward(x):
            self.assertFalse(torch.is_grad_enabled())
            self.assertEqual(tuple(x.shape), (1, 1, 128, 128))
            logits = torch.zeros((1, 5, 128, 128))
            logits[0, 0] = (x[0, 0] - .5) * 4
            return logits

        with patch.object(adapter._model, 'forward', forward):
            mask = adapter.localize(self.image, D.LOW_CONTRAST, S.SEVERE)
        pixels = cv2.resize(self.image, (128, 128), interpolation=cv2.INTER_AREA) / 255
        probs = 1 / (1 + np.exp(-4 * (pixels - .5)))
        expected = cv2.resize(probs, self.image.shape[::-1], interpolation=cv2.INTER_LINEAR) >= .6
        np.testing.assert_array_equal(mask, expected)

    def test_secondary_unsafe_regions_survive_primary_noise(self):
        adapter = TorchDamageLocalizer(self.path)
        pred = prediction_with_localizer(self.image, D.NOISE, S.MILD, .9, adapter)
        self.assertFalse(pred.damage_mask.any())
        self.assertTrue(pred.exclusion_mask.all())

    def test_bad_checkpoint_and_metadata(self):
        self.path.write_bytes(b'broken')
        with self.assertRaises(Exception):
            TorchDamageLocalizer(self.path)
        torch.save({'wrong': torch.ones(1)}, self.path)
        with self.assertRaises(RuntimeError):
            TorchDamageLocalizer(self.path)
        torch.save(dict(self.data, threshold=float('nan')), self.path)
        with self.assertRaises(ValueError):
            TorchDamageLocalizer(self.path)

    def test_class_cutoffs_preserve_secondary_exclusions(self):
        torch.save(dict(self.data, localization_thresholds={"noise": .15}), self.path)
        adapter = TorchDamageLocalizer(self.path)
        self.assertTrue(adapter.localize(self.image, D.NOISE, S.MILD).all())
        primary, unsafe = adapter.localize_with_exclusions(self.image, D.BLUR, S.MILD)
        self.assertFalse(primary.any())
        self.assertTrue(unsafe.all())

    def test_reject_relaxed_or_invalid_class_cutoffs(self):
        for values in ({"scratch": .11}, {"partial_missing": .2}, {"missing": .1},
                       {"blur": float("nan")}, {"noise": 0}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                torch.save(dict(self.data, localization_thresholds=values), self.path)
                TorchDamageLocalizer(self.path)

    def test_input_validation(self):
        adapter = TorchDamageLocalizer(self.path)
        with self.assertRaises(TypeError):
            adapter.localize(self.image.astype(float), D.NOISE, S.MILD)
        with self.assertRaises(ValueError):
            adapter.localize(self.image[:, :0], D.NOISE, S.MILD)
        self.assertIsNone(adapter.localize(self.image, D.CLEAN, S.NONE))
