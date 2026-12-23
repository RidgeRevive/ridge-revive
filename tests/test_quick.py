import unittest
from unittest.mock import patch
import numpy as np
import cv2

from src.restoration.automatic import restore_preview, localize
from src.classification.quick import features


class QuickTests(unittest.TestCase):
    def setUp(self):
        self.clean = np.random.default_rng(32).integers(0, 256, (103,96), dtype='uint8')
        mask = np.zeros_like(self.clean)
        cv2.ellipse(mask,(45,51),(26,28),42,0,360,1,-1)
        self.mask = mask.astype(bool)
        self.image = np.where(self.mask,cv2.GaussianBlur(self.clean,(0,0),1.5),self.clean)

    def test_localize_without_reference(self):
        found = localize(self.image, 'moderate')
        self.assertGreater((self.mask & found).sum()/(self.mask | found).sum(), .95)
        self.assertTrue(np.isfinite(features(self.image)).all())

    def test_preview_respects_mask(self):
        before = self.image.copy()
        with patch('src.classification.quick.classify',return_value=('blur','moderate',.8)):
            *_, mask, output = restore_preview(None, self.image)
        np.testing.assert_array_equal(before,self.image)
        np.testing.assert_array_equal(output[~mask],before[~mask])
        self.assertTrue(np.any(output != before))

    def test_abstains_when_uncertain_or_unrecoverable(self):
        for kind,vote in [('blur',.2),('partial_missing',.98),('scratch',.95),('clean',.9),('noise',.9),('low_contrast',.9)]:
            with patch('src.classification.quick.classify',return_value=(kind,'moderate',vote)):
                *_, mask, output = restore_preview(None,self.image)
            self.assertIsNone(mask)
            np.testing.assert_array_equal(output,self.image)

    def test_rejects_unusable_images(self):
        for a in (self.image[:30],np.zeros_like(self.image)):
            with self.assertRaises(ValueError):
                restore_preview(None,a)

    def test_mild_blur_recovers_visible_detail(self):
        image = np.where(self.mask, cv2.GaussianBlur(self.clean, (0, 0), .8), self.clean)
        with patch('src.classification.quick.classify', return_value=('blur', 'mild', .9)), \
             patch('src.restoration.automatic.localize', return_value=self.mask):
            *_, output = restore_preview(None, image)
        reference = self.clean[self.mask].astype(float)
        self.assertLess(np.mean((output[self.mask] - reference)**2),
                        np.mean((image[self.mask] - reference)**2))
        np.testing.assert_array_equal(output[~self.mask], image[~self.mask])
