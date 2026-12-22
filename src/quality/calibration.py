"""Fit the quality score constants (``CLEAN_REFERENCE`` and ``WEIGHTS``).

Procedure (subject-wise split, so the score is checked on unseen fingers):

1. Calibration subjects (the team's train + validation subjects from
   ``split_by_subject``, seed 42; the test subjects are held out): every image of the labelled dataset,
   scored on its eligible pixels (not excluded), plus full-image Gaussian
   noise, blur and low-contrast versions of their clean prints, so the score
   also covers degradations stronger than the dataset's local damage.
2. ``CLEAN_REFERENCE`` = median of each metric over the calibration clean prints.
3. Target = 1 - SSIM against the clean print. Features = one-sided penalties
   from ``score.penalties``. ``WEIGHTS`` = non-negative least squares fit.
4. Report on held-out subjects: Spearman correlation between score and SSIM,
   and the mean score per damage type and severity.

Run from the repository root (needs scipy, installed with scikit-image)::

    python -m src.quality.calibration --data path/to/prepared

Paste the printed constants into ``src/quality/score.py``.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Sequence
from unittest import mock

import cv2
import numpy as np

from src.quality import metrics, score
from src.visualization.experiments import load_manifest, _read

METRICS = ("sharpness", "contrast", "noise_sigma", "ridge_clarity")
AUG_NOISE = (10, 25, 45, 70)
AUG_BLUR = (0.6, 1.0, 1.6)
AUG_CONTRAST = (0.6, 0.35, 0.15)


def _row(image: np.ndarray, eligible: np.ndarray, clean: np.ndarray, **info) -> dict:
    values = {m: getattr(metrics, m)(image, eligible) for m in METRICS}
    return {**info, **values, "ssim": metrics.ssim(clean, image, eligible)}


def augment(clean: np.ndarray, rng: np.random.Generator) -> list[tuple[str, np.ndarray]]:
    """Full-image degradations of one clean print."""
    out = []
    for s in AUG_NOISE:
        noisy = clean + rng.normal(0, s, clean.shape)
        out.append((f"noise{s}", np.clip(noisy, 0, 255).round().astype(np.uint8)))
    for b in AUG_BLUR:
        out.append((f"blur{b}", cv2.GaussianBlur(clean, (0, 0), b)))
    for k in AUG_CONTRAST:
        flat = 128 + (clean.astype(np.float64) - 128) * k
        out.append((f"contrast{k}", np.clip(flat, 0, 255).round().astype(np.uint8)))
    return out


def collect(data: str, calib_subjects: set[str], seed: int = 0) -> list[dict]:
    """Metric rows for every dataset image, plus augmentations of calibration prints."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in load_manifest(data, include_clean=True):
        image, clean = _read(s.image_path), _read(s.clean_path)
        excluded = (_read(s.exclusion_mask_path, True) if s.exclusion_mask_path
                    else np.zeros(image.shape, bool))
        split = "calib" if s.subject_id in calib_subjects else "test"
        try:
            rows.append(_row(image, ~excluded, clean, split=split,
                             damage_type=s.damage_type, severity=s.severity))
        except ValueError:
            continue  # too few eligible pixels to score
        if s.damage_type == "clean" and split == "calib":
            full = np.ones(clean.shape, bool)
            for name, img in augment(clean, rng):
                rows.append(_row(img, full, clean, split="calib",
                                 damage_type="augmented", severity=name))
    return rows


def fit(rows: Sequence[dict]) -> tuple[dict, dict]:
    """Clean reference (medians) and NNLS weights from calibration rows."""
    from scipy.optimize import nnls

    calib = [r for r in rows if r["split"] == "calib"]
    clean = [r for r in calib if r["damage_type"] == "clean"]
    reference = {m: float(np.median([r[m] for r in clean])) for m in METRICS}
    with mock.patch.dict(score.CLEAN_REFERENCE, reference):
        X = np.array([list(score.penalties(*(r[m] for m in METRICS)).values()) for r in calib])
    y = np.array([1.0 - r["ssim"] for r in calib])
    w, _ = nnls(X, y)
    keys = list(score.penalties(1, 1, 1, 1).keys())
    return reference, dict(zip(keys, (float(v) for v in w)))


def evaluate(rows: Sequence[dict], reference: dict, weights: dict) -> dict:
    """Held-out Spearman rho (score vs SSIM) and mean score per type/severity."""
    from scipy.stats import spearmanr

    test = [r for r in rows if r["split"] == "test"]
    with mock.patch.dict(score.CLEAN_REFERENCE, reference), \
            mock.patch.dict(score.WEIGHTS, weights):
        scores = [score.combine(*(r[m] for m in METRICS)) for r in test]
    groups = defaultdict(list)
    for r, s in zip(test, scores):
        groups[(r["damage_type"], r["severity"])].append(s)
    return {
        "spearman": float(spearmanr(scores, [r["ssim"] for r in test]).statistic),
        "n": len(test),
        "means": {k: float(np.mean(v)) for k, v in groups.items()},
    }


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", required=True, help="folder with manifest.csv, images/, masks/")
    args = p.parse_args(argv)

    from pathlib import Path
    from src.classification import read_manifest, split_by_subject
    train, val, _ = split_by_subject(read_manifest(Path(args.data) / "manifest.csv"))
    subjects = {r.subject_id for r in train + val}
    rows = collect(args.data, subjects)
    reference, weights = fit(rows)
    report = evaluate(rows, reference, weights)

    print("CLEAN_REFERENCE =", {k: round(v, 4) for k, v in reference.items()})
    print("WEIGHTS =", {k: round(v, 3) for k, v in weights.items()})
    print(f"held-out images: {report['n']}, Spearman(score, SSIM) = {report['spearman']:.3f}")
    print("mean score on held-out subjects:")
    means = report["means"]
    if ("clean", "none") in means:
        print(f"  clean: {means[('clean', 'none')]:.1f}")
    for t in ("blur", "noise", "low_contrast", "scratch", "partial_missing"):
        vals = [means.get((t, s)) for s in ("mild", "moderate", "severe")]
        if any(v is not None for v in vals):
            print(f"  {t}: " + " / ".join("-" if v is None else f"{v:.1f}" for v in vals))


if __name__ == "__main__":
    main()
