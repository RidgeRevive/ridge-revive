import math
import unittest

import numpy as np

from src.common.contracts import DamageType, RestorationRequest, Severity
from src.matching.types import MatchResult
from src.visualization import pipeline_experiment as pe
from tests.test_quality import noisy, ridges


def request(kind=DamageType.NOISE, severity=Severity.MODERATE):
    clean = ridges(64, period=8)
    damage = np.zeros(clean.shape, bool)
    damage[16:48, 16:48] = True
    image = np.where(damage, noisy(clean, 25), clean).astype(np.uint8)
    return clean, RestorationRequest(image, kind, severity, damage, np.zeros(clean.shape, bool))


class PipelineExperimentTests(unittest.TestCase):
    def test_relabel_keeps_image_and_masks(self):
        _, req = request()
        other = pe.relabel(req, DamageType.BLUR, Severity.MILD)
        np.testing.assert_array_equal(other.image, req.image)
        np.testing.assert_array_equal(other.damage_mask, req.damage_mask)
        self.assertEqual((other.damage_type, other.severity), (DamageType.BLUR, Severity.MILD))
        clean_label = pe.relabel(req, DamageType.CLEAN, Severity.NONE)
        self.assertIsNone(clean_label.damage_mask)

    def test_methods_and_shared_fidelity_region(self):
        clean, req = request()
        results = pe.run_methods(req, (DamageType.BLUR, Severity.MILD))
        self.assertEqual(list(results), list(pe.METHODS))
        np.testing.assert_array_equal(results["A"].restored, req.image)
        fid = pe.fidelity(clean, results, req.damage_mask)
        self.assertTrue(all(math.isfinite(p) for p, _ in fid.values()))
        self.assertTrue(all(math.isnan(p) for p, _ in pe.fidelity(clean, results, None).values()))

    def test_without_classifier_there_is_no_model_row(self):
        _, req = request()
        self.assertNotIn("C-model", pe.run_methods(req, None))

    def test_verification_uses_pairs_scored_by_every_method(self):
        # Probe "after" features are (method, finger); the stub scores a genuine
        # pair 90 and an impostor 10, except that B cannot score finger "b".
        class Scorer:
            def match(self, probe, reference):
                method, finger = probe
                if method == "B" and finger == "b" and reference == "rb":
                    return MatchResult(None, skip_reason="too few minutiae")
                return MatchResult(90.0 if reference == "r" + finger else 10.0)

        def samples(method):
            refs = [(("1", f), DamageType.CLEAN, "r" + f, "r" + f) for f in "abc"]
            probes = [(("1", f), DamageType.NOISE, None, (method, f)) for f in "abc"]
            return refs + probes

        data = {"A": samples("A"), "B": samples("B")}
        summary, by_damage, _ = pe.verification(data, {"stub": (Scorer(), 50.0)})
        rows = {r["method"]: r for r in summary}
        self.assertEqual(rows["A"]["attempts"], 6)
        self.assertEqual(rows["A"]["skipped"], 0)
        self.assertEqual(rows["B"]["skipped"], 1)
        # The pair B could not score is dropped for every method.
        self.assertEqual(rows["A"]["common_pairs"], 5)
        self.assertEqual(rows["A"]["genuine"], 2)
        self.assertEqual(rows["A"]["false_rejects"], 0)
        self.assertEqual(rows["A"]["false_accepts"], 0)
        noise = next(r for r in by_damage if r["method"] == "B" and r["damage_type"] == "noise")
        self.assertEqual((noise["genuine_pairs"], noise["genuine_skipped"]), (2, 1))
        self.assertEqual(noise["mean_similarity"], 90.0)


if __name__ == "__main__":
    unittest.main()
