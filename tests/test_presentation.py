import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from src.visualization.experiments import load_manifest, run_experiment
from src.visualization.presentation import (improvement_table, main, matching_summary, mean_ci,
                                            paired_deltas, plot_heatmap_comparison,
                                            plot_quality_vs_matching)
from tests.test_experiments import make_dataset


def trials():
    rows = []
    for i, (q, s, before, after) in enumerate([(1.0, 5.0, 10, 20), (2.0, 9.0, 10, 30),
                                               (-1.0, -2.0, 30, 10), (0.5, 1.0, 1, 2)]):
        for model in ("Classical", "Logistic"):
            rows.append(dict(trial=i, damage="noise", severity="mild", pair="Same", model=model,
                             quality_delta=q, before=before, after=after, similarity_delta=s,
                             threshold=15.0, skipped=""))
    rows.append(dict(trial=9, damage="scratch", severity="mild", pair="Same", model="Logistic",
                     quality_delta=math.nan, before=math.nan, after=math.nan,
                     similarity_delta=math.nan, threshold=15.0, skipped="Empty eligible region"))
    return rows


class PresentationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name) / "data"
        cls.root.mkdir()
        make_dataset(cls.root)
        cls.samples = load_manifest(cls.root)
        cls.rows = run_experiment(cls.samples)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_mean_ci(self):
        self.assertEqual(mean_ci([math.nan])[2], 0)
        mean, half, n = mean_ci([1.0, 3.0, math.nan])
        self.assertEqual((mean, n), (2.0, 2))
        self.assertGreater(half, 0)

    def test_paired_deltas_use_the_same_images(self):
        rows = [dict(damage_type="noise", severity="mild", image_id=i, method=m, psnr=v)
                for i, m, v in [("a", "A", 10.0), ("a", "C", 12.0), ("b", "A", 5.0),
                                ("b", "C", math.nan), ("c", "C", 30.0)]]
        self.assertEqual(paired_deltas(rows, "psnr"), {("noise", "mild"): [2.0]})

    def test_before_and_after_share_the_verified_area(self):
        for image in {r["image_id"] for r in self.rows}:
            group = [r for r in self.rows if r["image_id"] == image]
            self.assertEqual(len({r["coverage"] for r in group}), 1)
            self.assertEqual(len({r["region_px"] for r in group}), 1)

    def test_excluded_damage_gets_no_damage_region_score(self):
        for r in self.rows:
            if r["damage_type"] == "partial_missing":
                self.assertTrue(math.isnan(r["score_damage"]))
            else:
                self.assertTrue(0 <= r["score_damage"] <= 100)

    def test_improvement_table(self):
        table = improvement_table(self.rows)
        noise = next(r for r in table if r["damage_type"] == "noise" and r["severity"] == "moderate")
        self.assertEqual(noise["psnr_n"], 2)
        missing = next(r for r in table if r["damage_type"] == "partial_missing" and r["severity"] == "mild")
        self.assertEqual(missing["score_damage_n"], 0)

    def test_heatmap_comparison_figure(self):
        fig = plot_heatmap_comparison(self.samples[:2])
        self.assertIsInstance(fig, Figure)
        labels = " ".join(ax.get_title() for ax in fig.axes)
        self.assertIn("Quality heatmap: before", labels)
        self.assertIn("Damage heatmap", labels)

    def test_matching_summary_and_figure(self):
        rows = trials()
        summary = {(r["model"], r["damage"]): r for r in matching_summary(rows)}
        noise = summary[("Classical", "noise")]
        self.assertEqual((noise["scored"], noise["to_match"], noise["to_no_match"]), (4, 2, 1))
        self.assertGreater(noise["pearson"], 0.9)
        self.assertEqual(summary[("Logistic", "scratch")]["scored"], 0)
        self.assertIsInstance(plot_quality_vs_matching(rows), Figure)

    def test_cli_writes_figures(self):
        from src.visualization.experiments import write_csv
        from src.matching.protocol import write_rows

        out = Path(self.tmp.name) / "out"
        raw = write_csv(self.rows, Path(self.tmp.name) / "raw.csv")
        trials_path = Path(self.tmp.name) / "trials.csv"
        write_rows(trials_path, trials())
        main(["--raw", str(raw), "--trials", str(trials_path), "--out", str(out)])
        for name in ("before_after_quality", "quality_improvement_by_type",
                     "quality_improvement_by_severity", "quality_vs_matching"):
            self.assertTrue((out / f"{name}.png").stat().st_size > 0)
        self.assertTrue((out / "quality_improvement.csv").exists())


if __name__ == "__main__":
    unittest.main()
