import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.classification import (
    DamagePrediction,
    DatasetRecord,
    SyntheticDamageGenerator,
    classification_metrics,
    load_grayscale,
    load_mask,
    read_manifest,
    split_by_subject,
    write_manifest,
)
from src.classification.inference import (DEFAULT_UNSAFE_CONFIDENCE, UNSAFE_LABELS,
                                         choose_damage, prediction_with_localizer)
from src.classification.model import DAMAGE_CLASSES
from src.classification.prepare import prepare_dataset, subject_from_name
from src.common.contracts import DamageType as D, Severity as S


class PredictionTests(unittest.TestCase):
    def setUp(self):
        self.image = np.arange(80, dtype=np.uint8).reshape(8, 10)
        self.empty = np.zeros(self.image.shape, bool)

    def test_prediction_to_request(self):
        damage = self.empty.copy()
        damage[2:4, 3:7] = True
        prediction = DamagePrediction(D.BLUR, S.MODERATE, damage, self.empty, 0.85)
        request = prediction.to_request(self.image)
        self.assertEqual((request.damage_type, request.severity), (D.BLUR, S.MODERATE))
        np.testing.assert_array_equal(request.damage_mask, damage)
        self.assertFalse(request.image.flags.writeable)

    def test_unlocalized_irrecoverable_damage_blocks_matching(self):
        for kind in (D.SCRATCH, D.PARTIAL_MISSING):
            prediction = DamagePrediction.unlocalized(self.image.shape, kind, S.SEVERE, 0.7)
            self.assertTrue(prediction.exclusion_mask.all())
            self.assertTrue(prediction.to_request(self.image).exclusion_mask.all())

    def test_unlocalized_recoverable_damage_starts_verified(self):
        for kind in (D.BLUR, D.NOISE, D.LOW_CONTRAST):
            prediction = DamagePrediction.unlocalized(self.image.shape, kind, S.MILD, 0.5)
            self.assertFalse(prediction.exclusion_mask.any())

    def test_invalid_prediction(self):
        with self.assertRaises(ValueError):
            DamagePrediction(D.CLEAN, S.MILD, None, self.empty, 0.5)
        with self.assertRaises(ValueError):
            DamagePrediction(D.NOISE, S.NONE, None, self.empty, 0.5)
        for confidence in (-0.1, 1.1, np.nan):
            with self.assertRaises(ValueError):
                DamagePrediction(D.CLEAN, S.NONE, None, self.empty, confidence)


class SyntheticDamageTests(unittest.TestCase):
    def setUp(self):
        y, x = np.mgrid[:64, :64]
        self.image = np.rint(128 + 70 * np.cos(2 * np.pi * (x + y) / 9)).astype(np.uint8)

    def test_all_labels_and_levels(self):
        for kind in D:
            levels = (S.NONE,) if kind == D.CLEAN else (S.MILD, S.MODERATE, S.SEVERE)
            for level in levels:
                with self.subTest(kind=kind, level=level):
                    source = self.image.copy()
                    sample = SyntheticDamageGenerator(19).generate(source, kind, level)
                    np.testing.assert_array_equal(source, self.image)
                    self.assertEqual((sample.image.shape, sample.image.dtype), (source.shape, np.uint8))
                    self.assertEqual(sample.damage_mask.dtype, np.bool_)
                    self.assertEqual(sample.exclusion_mask.dtype, np.bool_)
                    request = sample.request()
                    self.assertEqual((request.damage_type, request.severity), (kind, level))
                    if kind == D.CLEAN:
                        np.testing.assert_array_equal(sample.image, source)
                    else:
                        self.assertTrue(sample.damage_mask.any())
                        self.assertTrue((sample.image != source).any())

    def test_deterministic_seed(self):
        first = SyntheticDamageGenerator(8).generate(self.image, D.NOISE, S.SEVERE)
        second = SyntheticDamageGenerator(8).generate(self.image, D.NOISE, S.SEVERE)
        np.testing.assert_array_equal(first.image, second.image)
        np.testing.assert_array_equal(first.damage_mask, second.damage_mask)

    def test_scratch_and_missing_are_excluded(self):
        for kind in (D.SCRATCH, D.PARTIAL_MISSING):
            sample = SyntheticDamageGenerator(2).generate(self.image, kind, S.MODERATE)
            np.testing.assert_array_equal(sample.exclusion_mask, sample.damage_mask)


class DatasetTests(unittest.TestCase):
    def records(self):
        records = []
        for subject in range(10):
            for kind in (D.CLEAN, D.BLUR):
                records.append(
                    DatasetRecord(
                        Path(f"subject-{subject}-{kind.value}.png"),
                        str(subject),
                        kind,
                        S.NONE if kind == D.CLEAN else S.MILD,
                    )
                )
        return records

    def test_subject_split_is_disjoint_and_deterministic(self):
        first = split_by_subject(self.records(), seed=3)
        second = split_by_subject(self.records(), seed=3)
        self.assertEqual(first, second)
        groups = [{record.subject_id for record in split} for split in first]
        self.assertFalse(groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
        self.assertEqual(set.union(*groups), {str(i) for i in range(10)})

    def test_manifest_round_trip_and_unicode_image_io(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_path = root / "parmak izi ğ.png"
            mask_path = root / "maske ş.png"
            image = np.arange(20, dtype=np.uint8).reshape(4, 5)
            mask = image > 10
            ok_image, encoded_image = cv2.imencode(".png", image)
            ok_mask, encoded_mask = cv2.imencode(".png", mask.astype(np.uint8) * 255)
            self.assertTrue(ok_image and ok_mask)
            image_path.write_bytes(encoded_image.tobytes())
            mask_path.write_bytes(encoded_mask.tobytes())
            manifest = root / "manifest.csv"
            records = [DatasetRecord(image_path, "kişi-1", D.SCRATCH, S.MILD, mask_path, mask_path)]
            write_manifest(records, manifest)
            loaded = read_manifest(manifest)
            self.assertEqual(loaded, records)
            np.testing.assert_array_equal(load_grayscale(image_path), image)
            np.testing.assert_array_equal(load_mask(mask_path, image.shape), mask)

    def test_prepare_dataset_from_clean_images(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "Real"
            source.mkdir()
            image = np.tile(np.arange(64, dtype=np.uint8), (64, 1))
            success, encoded = cv2.imencode(".bmp", image)
            self.assertTrue(success)
            clean_path = source / "7__M_Left_index_finger.BMP"
            clean_path.write_bytes(encoded.tobytes())
            output = root / "prepared"
            records = prepare_dataset(source, output, seed=4)
            self.assertEqual(len(records), 16)
            self.assertEqual({record.subject_id for record in records}, {"7"})
            self.assertEqual(len(read_manifest(output / "manifest.csv")), 16)
            self.assertEqual(len(list((output / "images").glob("*.png"))), 16)
            self.assertEqual(len(list((output / "masks").glob("*__damage.png"))), 15)

    def test_subject_name_parsing(self):
        self.assertEqual(subject_from_name(Path("123__M_Right_thumb.BMP")), "123")
        self.assertEqual(subject_from_name(Path("person42_left.png")), "person42")


class MetricsTests(unittest.TestCase):
    def test_known_confusion_matrix(self):
        result = classification_metrics([0, 0, 1, 1, 2], [0, 1, 1, 1, 0], 3)
        np.testing.assert_array_equal(result.confusion_matrix, [[1, 1, 0], [0, 2, 0], [1, 0, 0]])
        self.assertAlmostEqual(result.accuracy, 0.6)
        self.assertAlmostEqual(result.precision[0], 0.5)
        self.assertAlmostEqual(result.recall[1], 1.0)
        self.assertAlmostEqual(result.f1[2], 0.0)

    def test_invalid_metrics(self):
        with self.assertRaises(ValueError):
            classification_metrics([], [], 2)
        with self.assertRaises(ValueError):
            classification_metrics([0], [2], 2)




class ConfidenceGateTests(unittest.TestCase):
    @staticmethod
    def probs(**values):
        p = np.zeros(len(DAMAGE_CLASSES))
        for name, v in values.items():
            p[DAMAGE_CLASSES.index(D(name))] = v
        return p

    def label(self, p, tau):
        index, review = choose_damage(p, tau)
        return DAMAGE_CLASSES[index], review

    def test_confident_unsafe_label_is_kept(self):
        self.assertEqual(self.label(self.probs(scratch=0.9, noise=0.1), 0.7), (D.SCRATCH, False))

    def test_unsure_unsafe_label_falls_back_to_best_damage_label(self):
        p = self.probs(scratch=0.5, partial_missing=0.3, noise=0.15, clean=0.05)
        self.assertEqual(self.label(p, 0.7), (D.NOISE, False))

    def test_unsure_unsafe_label_is_never_turned_into_clean(self):
        p = self.probs(scratch=0.45, clean=0.35, noise=0.2)
        self.assertEqual(self.label(p, 0.7), (D.SCRATCH, True))

    def test_safe_label_and_disabled_gate_use_argmax(self):
        self.assertEqual(self.label(self.probs(blur=0.4, noise=0.35, scratch=0.25), 0.7), (D.BLUR, False))
        self.assertEqual(self.label(self.probs(scratch=0.6, clean=0.4), None), (D.SCRATCH, False))

    def test_threshold_is_inclusive_and_validated(self):
        p = self.probs(partial_missing=0.7, clean=0.3)
        self.assertEqual(self.label(p, 0.7), (D.PARTIAL_MISSING, False))
        with self.assertRaises(ValueError):
            choose_damage(p, 1.5)
        with self.assertRaises(ValueError):
            choose_damage(np.ones(3), 0.7)

    def test_defaults(self):
        self.assertEqual(set(UNSAFE_LABELS), {D.SCRATCH, D.PARTIAL_MISSING})
        self.assertIsNone(DEFAULT_UNSAFE_CONFIDENCE)

    def test_review_prediction_blocks_the_whole_image(self):
        shape = (8, 10)
        review = DamagePrediction.unlocalized(shape, D.SCRATCH, S.MILD, 0.45, needs_review=True)
        self.assertTrue(review.needs_review)
        self.assertTrue(review.exclusion_mask.all())
        self.assertTrue(review.to_request(np.zeros(shape, np.uint8)).exclusion_mask.all())
        damaged = DamagePrediction(D.NOISE, S.MILD, None, np.zeros(shape, bool), 0.4, True)
        self.assertTrue(damaged.exclusion_mask.all())
        self.assertFalse(DamagePrediction.unlocalized(shape, D.NOISE, S.MILD, 0.6).needs_review)
        with self.assertRaises(TypeError):
            DamagePrediction(D.NOISE, S.MILD, None, np.zeros(shape, bool), 0.4, "yes")

    def test_review_prediction_is_not_localized(self):
        class Localizer:
            calls = 0

            def localize(self, image, damage_type, severity):
                Localizer.calls += 1
                return np.zeros(image.shape, bool)

        image = np.zeros((8, 10), np.uint8)
        review = prediction_with_localizer(image, D.SCRATCH, S.MILD, 0.45, Localizer(), True)
        self.assertEqual(Localizer.calls, 0)
        self.assertTrue(review.needs_review and review.exclusion_mask.all())
        localized = prediction_with_localizer(image, D.SCRATCH, S.MILD, 0.9, Localizer())
        self.assertEqual(Localizer.calls, 1)
        self.assertFalse(localized.needs_review)


if __name__ == "__main__":
    unittest.main()


class PredictionProbabilityTests(unittest.TestCase):
    def test_probabilities_are_sorted_and_validated(self):
        from src.classification.prediction import DamagePrediction
        from src.common.contracts import DamageType, Severity
        p = DamagePrediction.unlocalized((4, 4), DamageType.BLUR, Severity.MILD, .6)
        self.assertIsNone(p.probabilities)
        import dataclasses
        p = dataclasses.replace(p, probabilities=((DamageType.NOISE, .1), (DamageType.BLUR, .6),
                                                  (DamageType.CLEAN, .3)))
        self.assertEqual([label for label, _ in p.probabilities],
                         [DamageType.BLUR, DamageType.CLEAN, DamageType.NOISE])
        with self.assertRaises(ValueError):
            dataclasses.replace(p, probabilities=((DamageType.BLUR, 1.5),))
        with self.assertRaises(TypeError):
            dataclasses.replace(p, probabilities=(("blur", .5),))
