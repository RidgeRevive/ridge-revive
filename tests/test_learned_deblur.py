import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.common.contracts import DamageType as D, RestorationRequest, Severity as S
from src.restoration.learned_deblur import pad_to_multiple

HAS_TORCH = importlib.util.find_spec("torch") is not None


class PaddingTests(unittest.TestCase):
    def test_pad_to_multiple(self):
        a = np.arange(103 * 96).reshape(103, 96)
        padded = pad_to_multiple(a)
        self.assertEqual(padded.shape, (104, 96))
        np.testing.assert_array_equal(padded[:103], a)


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
class LearnedDeblurTests(unittest.TestCase):
    def setUp(self):
        import torch

        from src.restoration.learned_deblur import DeblurNet

        self.tmp = tempfile.TemporaryDirectory()
        self.weights = Path(self.tmp.name) / "deblur.pt"
        torch.manual_seed(0)
        model = DeblurNet(width=4)
        with torch.no_grad():
            model.out.bias.fill_(0.3)  # a visible change wherever the model writes
        torch.save({"model_state": model.state_dict(), "width": 4}, self.weights)
        rng = np.random.default_rng(0)
        self.image = (rng.random((60, 52)) * 120).astype(np.uint8)
        self.damage = np.zeros(self.image.shape, bool)
        self.damage[20:40, 10:40] = True

    def tearDown(self):
        self.tmp.cleanup()

    def request(self, severity=S.MODERATE, excluded=None):
        excluded = np.zeros(self.image.shape, bool) if excluded is None else excluded
        return RestorationRequest(self.image, D.BLUR, severity, self.damage, excluded)

    def test_only_damaged_pixels_change(self):
        from src.restoration.learned_deblur import LearnedDeblur

        result = LearnedDeblur(self.weights).restore(self.request())
        changed = result.restored != self.image
        self.assertTrue(changed[self.damage].any())
        self.assertFalse(changed[~self.damage].any())
        self.assertFalse(result.exclusion_mask.any())

    def test_severe_blur_modes(self):
        from src.restoration.learned_deblur import LearnedDeblur

        skipped = LearnedDeblur(self.weights).restore(self.request(S.SEVERE))
        np.testing.assert_array_equal(skipped.restored, self.image)
        self.assertFalse(skipped.exclusion_mask.any())
        excluded = LearnedDeblur(self.weights, severe="exclude").restore(self.request(S.SEVERE))
        self.assertTrue(excluded.exclusion_mask[self.damage].all())
        np.testing.assert_array_equal(excluded.restored, self.image)  # contract keeps originals
        trusted = LearnedDeblur(self.weights, severe="trust").restore(self.request(S.SEVERE))
        self.assertFalse(trusted.exclusion_mask.any())
        self.assertTrue((trusted.restored != self.image)[self.damage].any())
        with self.assertRaises(ValueError):
            LearnedDeblur(self.weights, severe="maybe")

    def test_excluded_pixels_are_not_read_and_neighbours_are_marked(self):
        from src.restoration.learned_deblur import RECEPTIVE_RADIUS, LearnedDeblur

        excluded = np.zeros(self.image.shape, bool)
        excluded[:5, :5] = True
        restorer = LearnedDeblur(self.weights)
        first = restorer.restore(self.request(excluded=excluded))
        other = self.image.copy()
        other[excluded] = 255
        second = restorer.restore(RestorationRequest(other, D.BLUR, S.MODERATE, self.damage, excluded))
        np.testing.assert_array_equal(first.restored[~excluded], second.restored[~excluded])
        # (20, 10) is within RECEPTIVE_RADIUS of the excluded corner; (39, 39) is not.
        self.assertLessEqual(max(20 - 4, 10 - 4), RECEPTIVE_RADIUS)
        self.assertTrue(first.exclusion_mask[20, 10])
        self.assertGreater(39 - 4, RECEPTIVE_RADIUS)
        self.assertFalse(first.exclusion_mask[39, 39])

    def test_multi_type_checkpoint(self):
        import torch

        from src.restoration.learned_deblur import DeblurNet, LearnedDeblur

        from src.restoration.learned_deblur import input_channels

        path = Path(self.tmp.name) / "multi.pt"
        model = DeblurNet(width=4, in_channels=4)
        torch.save({"model_state": model.state_dict(), "width": 4, "types": ["blur", "noise"]}, path)
        restorer = LearnedDeblur(path)
        self.assertTrue(restorer.supports(D.NOISE) and not restorer.supports(D.LOW_CONTRAST))
        x = input_channels(self.image, self.damage, D.NOISE, restorer.types)
        self.assertEqual(x.shape[0], 4)
        self.assertTrue((x[2] == 0).all() and (x[3] == 1).all())  # one-hot: blur, noise
        noise = restorer.restore(RestorationRequest(self.image, D.NOISE, S.MODERATE, self.damage,
                                                    np.zeros(self.image.shape, bool)))
        self.assertFalse((noise.restored != self.image)[~self.damage].any())
        with self.assertRaises(ValueError):
            restorer.restore(RestorationRequest(self.image, D.LOW_CONTRAST, S.MILD, self.damage,
                                                np.zeros(self.image.shape, bool)))

    def test_rejects_other_checkpoints(self):
        import torch

        from src.restoration.learned_deblur import LearnedDeblur

        bad = Path(self.tmp.name) / "bad.pt"
        torch.save({"weights": 1}, bad)
        with self.assertRaises(ValueError):
            LearnedDeblur(bad)


class BlurAugmentTests(unittest.TestCase):
    def test_random_blur_shapes_and_mask(self):
        from src.restoration.blur_augment import random_blur

        rng = np.random.default_rng(0)
        clean = (np.random.default_rng(1).random((103, 96)) * 255).astype(np.uint8)
        for severity in (S.MILD, S.MODERATE, S.SEVERE):
            for _ in range(5):
                blurred, target, mask = random_blur(clean, severity, rng)
                self.assertEqual(blurred.shape, clean.shape)
                self.assertEqual(target.shape, clean.shape)
                self.assertEqual(blurred.dtype, np.uint8)
                self.assertTrue(mask.any())
                np.testing.assert_array_equal(blurred[~mask], target[~mask])


class SeverityChannelTests(unittest.TestCase):
    def test_severity_channel_values(self):
        from src.restoration.learned_deblur import input_channels

        image = np.zeros((8, 8), np.uint8)
        mask = np.ones((8, 8), bool)
        x = input_channels(image, mask, D.BLUR, (), S.SEVERE, with_severity=True)
        self.assertEqual(x.shape[0], 3)
        self.assertTrue(np.allclose(x[2], 1.0))
        self.assertEqual(input_channels(image, mask, D.BLUR, ()).shape[0], 2)


class AdaptiveRestorerRoutingTests(unittest.TestCase):
    def test_learned_models_are_opt_in_and_routed_by_type(self):
        import os
        from unittest import mock

        from src.restoration.adaptive_restorer import AdaptiveRestorer

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("RIDGEREVIVE_LEARNED_RESTORATION", None)
            self.assertIsNone(AdaptiveRestorer().learned_model_for(
                RestorationRequest(np.zeros((8, 8), np.uint8), D.BLUR, S.MILD, None,
                                   np.zeros((8, 8), bool))))

        class Fake:
            def __init__(self, kinds):
                self.kinds, self.calls = kinds, 0

            def supports(self, kind):
                return kind in self.kinds

            def restore(self, request):
                from src.common.contracts import RestorationResult
                self.calls += 1
                return RestorationResult(request, request.image, np.zeros(request.image.shape, bool))

        blur, multi = Fake({D.BLUR}), Fake({D.BLUR, D.NOISE})
        restorer = AdaptiveRestorer(learned=[blur, multi])
        image = (np.random.default_rng(0).random((32, 32)) * 255).astype(np.uint8)
        for kind, severity in ((D.BLUR, S.MILD), (D.NOISE, S.MILD), (D.LOW_CONTRAST, S.MILD)):
            restorer.restore(RestorationRequest(image, kind, severity, None, np.zeros(image.shape, bool)))
        self.assertEqual((blur.calls, multi.calls), (1, 1))  # first match wins; low contrast is classical

    def test_missing_checkpoints_fall_back_to_classical(self):
        from src.restoration.adaptive_restorer import load_learned_models

        with tempfile.TemporaryDirectory() as empty:
            self.assertEqual(load_learned_models(Path(empty)), [])


if __name__ == "__main__":
    unittest.main()
