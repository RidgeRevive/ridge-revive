"""Varied synthetic blur for training the learned deblurring model.

The dataset holds one kind of blur: a Gaussian with sigma 0.8 / 1.5 / 2.5
inside an ellipse. A model trained only on that learns that exact pattern.
``random_blur`` draws, for a given severity:

- the kernel: Gaussian (60%), motion (20%) or defocus disk (20%), with a
  strength drawn from a continuous range per severity;
- the area: an ellipse of random size and angle (70%) or the whole image;
- the print scale: the clean print is resized by 0.8-3.0 (log-uniform)
  first, so ridge spacing ranges from SOCOFing's ~3 px to ~10 px;
- the gray levels: the clean print is mapped to a random contrast (30-100%)
  and offset, and sometimes lightly smoothed, so the model keeps the input's
  own gray range and texture instead of imposing SOCOFing's black-and-white
  ink (out of distribution it used to stretch every print to 0-255);
- sensor noise: Gaussian with sigma 0-4 gray levels (50%).
"""
from __future__ import annotations

import cv2
import numpy as np

from src.common.contracts import Severity

STRENGTH = {Severity.MILD: (0.6, 1.1), Severity.MODERATE: (1.1, 2.0), Severity.SEVERE: (2.0, 3.0)}


def _kernel(rng: np.random.Generator, sigma: float) -> np.ndarray:
    kind = rng.random()
    if kind < 0.6:
        radius = int(np.ceil(3 * sigma))
        g = cv2.getGaussianKernel(2 * radius + 1, sigma)
        return g @ g.T
    if kind < 0.8:  # motion: a line of length ~2.5 sigma
        length = max(3, int(round(2.5 * sigma)) | 1)
        k = np.zeros((length, length))
        k[length // 2] = 1.0
        rot = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), float(rng.uniform(0, 180)), 1.0)
        k = cv2.warpAffine(k, rot, (length, length))
        return k / k.sum()
    radius = max(1.0, 1.5 * sigma)  # defocus: a disk
    size = int(np.ceil(radius)) * 2 + 1
    yy, xx = np.mgrid[:size, :size] - size // 2
    k = (xx ** 2 + yy ** 2 <= radius ** 2).astype(float)
    return k / k.sum()


def _rescale(clean: np.ndarray, factor: float) -> np.ndarray:
    h, w = clean.shape
    resized = cv2.resize(clean, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA
                         if factor < 1 else cv2.INTER_CUBIC)
    rh, rw = resized.shape
    if rh >= h and rw >= w:
        y, x = (rh - h) // 2, (rw - w) // 2
        return resized[y:y + h, x:x + w]
    py, px = max(0, h - rh), max(0, w - rw)
    padded = cv2.copyMakeBorder(resized, py // 2, py - py // 2, px // 2, px - px // 2, cv2.BORDER_REFLECT)
    return padded[:h, :w]


def _ellipse(shape, rng) -> np.ndarray:
    h, w = shape
    mask = np.zeros(shape, np.uint8)
    center = (int(rng.integers(w // 4, 3 * w // 4 + 1)), int(rng.integers(h // 4, 3 * h // 4 + 1)))
    axes = (int(w * rng.uniform(0.15, 0.45)), int(h * rng.uniform(0.15, 0.45)))
    cv2.ellipse(mask, center, axes, float(rng.uniform(0, 180)), 0, 360, 1, -1)
    return mask != 0


def random_blur(clean: np.ndarray, severity: Severity, rng: np.random.Generator
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (blurred, clean target, damage mask); the target is the rescaled clean print."""
    target = _rescale(clean, float(np.exp(rng.uniform(np.log(0.8), np.log(3.0)))))
    target = target.astype(np.float64)
    if rng.random() < 0.3:
        target = cv2.GaussianBlur(target, (0, 0), float(rng.uniform(0.3, 1.0)))
    if rng.random() < 0.7:
        mean = target.mean()
        target = mean + rng.uniform(0.3, 1.0) * (target - mean) + rng.uniform(-40, 40)
    target = np.clip(np.rint(target), 0, 255).astype(np.uint8)
    sigma = float(rng.uniform(*STRENGTH[severity]))
    blurred = cv2.filter2D(target.astype(np.float64), -1, _kernel(rng, sigma), borderType=cv2.BORDER_REFLECT)
    if rng.random() < 0.5:
        blurred = blurred + rng.normal(0, rng.uniform(0, 4), blurred.shape)
    mask = _ellipse(target.shape, rng) if rng.random() < 0.7 else np.ones(target.shape, bool)
    out = np.where(mask, np.clip(np.rint(blurred), 0, 255), target).astype(np.uint8)
    return out, target, mask
