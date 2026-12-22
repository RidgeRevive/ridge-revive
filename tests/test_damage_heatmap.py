import unittest

import numpy as np

from src.integration.damage_view import render_damage_heatmap
from src.integration.models import Availability
from src.visualization.damage_heatmap import (EXCLUSION_RGB, damage_density, damage_heatmap,
                                              exclusion_outline)


def ridges(shape=(40, 48)):
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    return (127 + 100 * np.sin(2 * np.pi * xx / 6.0)).astype(np.uint8)


class DamageDensityTests(unittest.TestCase):
    def test_empty_and_full_masks(self):
        self.assertFalse(damage_density(np.zeros((10, 12), bool)).any())
        np.testing.assert_allclose(damage_density(np.ones((10, 12), bool)), 1.0)

    def test_density_falls_off_away_from_damage(self):
        mask = np.zeros((40, 40), bool)
        mask[18:22, 18:22] = True
        density = damage_density(mask, radius=3)
        self.assertGreater(density[20, 20], density[20, 23])
        self.assertGreater(density[20, 23], 0.0)
        self.assertEqual(density[20, 30], 0.0)
        self.assertEqual(density.dtype, np.float32)

    def test_radius_must_be_positive(self):
        with self.assertRaises(ValueError):
            damage_density(np.zeros((4, 4), bool), radius=0)


class ExclusionOutlineTests(unittest.TestCase):
    def test_outline_is_the_border_of_the_region(self):
        mask = np.zeros((10, 10), bool)
        mask[2:7, 3:8] = True
        outline = exclusion_outline(mask)
        self.assertTrue(outline[2, 5] and outline[6, 5] and outline[4, 3] and outline[4, 7])
        self.assertFalse(outline[4, 5])
        self.assertFalse((outline & ~mask).any())

    def test_full_exclusion_draws_the_image_border(self):
        outline = exclusion_outline(np.ones((6, 6), bool))
        self.assertTrue(outline[0].all() and outline[:, -1].all())
        self.assertFalse(outline[2:4, 2:4].any())


class DamageHeatmapTests(unittest.TestCase):
    def setUp(self):
        self.image = ridges()
        self.damage = np.zeros(self.image.shape, bool)
        self.damage[15:20, :] = True
        self.excluded = self.damage.copy()

    def test_contract_shape_dtype(self):
        out = damage_heatmap(self.image, self.damage, self.excluded)
        self.assertEqual(out.shape, (*self.image.shape, 3))
        self.assertEqual(out.dtype, np.uint8)
        self.assertTrue(out.flags.c_contiguous)

    def test_far_from_damage_is_the_plain_fingerprint(self):
        out = damage_heatmap(self.image, self.damage, np.zeros_like(self.damage))
        np.testing.assert_array_equal(out[0], np.dstack([self.image[0]] * 3)[0])
        np.testing.assert_array_equal(out[-1], np.dstack([self.image[-1]] * 3)[0])

    def test_damage_is_tinted_warm(self):
        out = damage_heatmap(self.image, self.damage, np.zeros_like(self.damage)).astype(int)
        row = out[17]
        self.assertTrue((row[:, 0] > row[:, 2]).all())  # red above blue on damage

    def test_exclusion_border_is_marked(self):
        out = damage_heatmap(self.image, self.damage, self.excluded)
        np.testing.assert_array_equal(out[15, 10], EXCLUSION_RGB)
        np.testing.assert_array_equal(out[19, 10], EXCLUSION_RGB)
        self.assertFalse((out[17, 10] == EXCLUSION_RGB).all())

    def test_inputs_are_not_modified(self):
        image, damage, excluded = self.image.copy(), self.damage.copy(), self.excluded.copy()
        damage_heatmap(image, damage, excluded)
        np.testing.assert_array_equal(image, self.image)
        np.testing.assert_array_equal(damage, self.damage)
        np.testing.assert_array_equal(excluded, self.excluded)

    def test_validation(self):
        with self.assertRaises(TypeError):
            damage_heatmap(self.image.astype(np.float32), self.damage, self.excluded)
        with self.assertRaises(TypeError):
            damage_heatmap(self.image, self.damage.astype(np.uint8), self.excluded)
        with self.assertRaises(ValueError):
            damage_heatmap(self.image, self.damage[:-1], self.excluded)
        with self.assertRaises(ValueError):
            damage_heatmap(np.zeros((0, 0), np.uint8), np.zeros((0, 0), bool), np.zeros((0, 0), bool))

    def test_app_hook_picks_it_up(self):
        outcome = render_damage_heatmap(self.image, self.damage, self.excluded)
        self.assertEqual(outcome.status.state, Availability.AVAILABLE)
        np.testing.assert_array_equal(outcome.overlay, damage_heatmap(self.image, self.damage, self.excluded))


if __name__ == "__main__":
    unittest.main()
