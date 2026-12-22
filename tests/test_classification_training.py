import importlib.util
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.classification.dataset import DatasetRecord, write_manifest
from src.common.contracts import DamageType as D, Severity as S

HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
class ClassifierTrainingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        rng = np.random.default_rng(0)
        records = []
        kinds = [(D.CLEAN, S.NONE), (D.NOISE, S.MILD), (D.BLUR, S.SEVERE)]
        for subject in range(1, 11):
            for i, (kind, severity) in enumerate(kinds):
                path = self.root / f"{subject}-{i}.png"
                image = (rng.random((24, 20)) * 255).astype(np.uint8)
                image[:4] = 255  # orientation cue, so flips change the pixels
                cv2.imwrite(str(path), image)
                records.append(DatasetRecord(path, str(subject), kind, severity))
        self.manifest = self.root / "manifest.csv"
        write_manifest(records, self.manifest)
        self.records = records

    def tearDown(self):
        self.tmp.cleanup()

    def test_inverse_frequency_weights(self):
        from src.classification.training import inverse_frequency_weights

        weights = inverse_frequency_weights([0, 1, 1, 1], 3).tolist()
        self.assertAlmostEqual(weights[0], 4 / 3)
        self.assertAlmostEqual(weights[1], 4 / 9)
        self.assertEqual(weights[2], 0.0)

    def test_augmentation_keeps_labels_and_shape(self):
        from src.classification.training import FingerprintDamageDataset

        plain = FingerprintDamageDataset(self.records[:3], image_size=16)
        augmented = FingerprintDamageDataset(self.records[:3], image_size=16, augment=True, seed=1)
        changed = False
        for i in range(3):
            a, b = plain[i], augmented[i]
            self.assertEqual(tuple(a[0].shape), (1, 16, 16))
            self.assertEqual(a[1:], b[1:])
            changed |= not np.array_equal(a[0].numpy(), b[0].numpy())
        for _ in range(10):
            changed |= not np.array_equal(plain[0][0].numpy(), augmented[0][0].numpy())
        self.assertTrue(changed)

    def test_saved_checkpoint_is_the_best_validation_epoch(self):
        import torch

        from src.classification import training

        seen = []
        original = training._run_epoch

        def run(model, loader, optimizer, device, *weights):
            metrics = original(model, loader, optimizer, device, *weights)
            if optimizer is None and loader.dataset.records[0] in validation:
                # Score: epoch 1 best, later epochs worse.
                metrics["damage_macro_f1"] = 1.0 / (len(seen) + 1)
                seen.append({k: v.clone() for k, v in model.state_dict().items()})
            return metrics

        _, validation, _ = training.split_by_subject(self.records, seed=42)
        training._run_epoch = run
        try:
            training.train(self.manifest, self.root / "model.pt", epochs=3, batch_size=4)
        finally:
            training._run_epoch = original
        saved = torch.load(self.root / "model.pt", weights_only=True)["model_state"]
        for key, value in seen[0].items():
            self.assertTrue(torch.equal(saved[key], value), key)
        self.assertFalse(all(torch.equal(saved[k], v) for k, v in seen[-1].items()))


if __name__ == "__main__":
    unittest.main()
