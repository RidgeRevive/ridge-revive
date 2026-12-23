"""Run from the repository root: python -m scripts.evaluate_deblur ~/Downloads/prepared"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import structural_similarity

from src.common.contracts import DamageType, RestorationRequest, Severity
from src.restoration import AdaptiveRestorer


def scores(clean, image, mask):
    """PSNR over damaged pixels and mean SSIM at damaged window centers."""
    mse = np.mean((image[mask].astype(float) - clean[mask]) ** 2)
    _, similarity = structural_similarity(clean, image, full=True, data_range=255)
    return (10 * np.log10(255**2 / mse) if mse else np.inf, similarity[mask].mean())


def read(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Cannot read {path}")
    return image


def evaluate(root, level, stride):
    rows = []
    files = sorted((root / "images").glob(f"*__blur__{level}.png"))
    if not files:
        raise ValueError(f"No {level} blur images in {root / 'images'}")
    for path in files[::stride]:
        damaged = read(path)
        mask = read(root / "masks" / (path.stem + "__damage.png")) > 0
        if not mask.any():
            raise ValueError(f"Empty mask for {path}")
        request = RestorationRequest(damaged, DamageType.BLUR, Severity(level),
                                     mask, np.zeros_like(mask))
        restored = AdaptiveRestorer().restore(request).restored
        clean = read(path.with_name(path.name.replace(f"blur__{level}", "clean__none")))
        rows.append((*scores(clean, damaged, mask), *scores(clean, restored, mask)))
    before, s0, after, s1 = np.mean(rows, axis=0)
    print(f"{level} n={len(rows)} PSNR {before:.3f} -> {after:.3f} dB "
          f"SSIM {s0:.4f} -> {s1:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--stride", type=int, default=5)
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("--stride must be positive")
    for severity in ("moderate", "severe"):
        evaluate(args.root.expanduser(), severity, args.stride)
