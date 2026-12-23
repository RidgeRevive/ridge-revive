"""Unverified severe-blur preview, isolated from the restoration contract."""
from pathlib import Path

import numpy as np

from src.common.contracts import DamageType, RestorationRequest, RestorationResult, Severity


def estimate_severe_blur(image: np.ndarray, damage_mask: np.ndarray | None):
    """Return (image, method, reason) for an estimate-only severe-blur preview.

    This function never changes a RestorationResult and never returns a mask for
    analysis. The estimate is composited strictly inside the supplied damage mask.
    """
    if damage_mask is None or not np.asarray(damage_mask, dtype=bool).any():
        return None, "none", "No damage mask available; an estimated ridge preview was not generated."
    mask = np.asarray(damage_mask, dtype=bool)
    source = np.asarray(image, dtype=np.uint8)
    if source.ndim != 2 or mask.shape != source.shape:
        raise ValueError("image and damage_mask must be aligned grayscale arrays")

    models_dir = Path(__file__).resolve().parents[2] / "models"
    checkpoint = models_dir / "deblur.pt"
    if checkpoint.is_file():
        try:
            from src.restoration.learned_deblur import LearnedDeblur
            request = RestorationRequest(source, DamageType.BLUR, Severity.SEVERE, mask,
                                         np.zeros(mask.shape, dtype=bool))
            model = LearnedDeblur(checkpoint, severe="trust")
            estimate = model.restore(request).restored
            return np.where(mask, estimate, source).astype(np.uint8), "learned deblur.pt", None
        except (ImportError, RuntimeError, ValueError, OSError):
            pass

    from src.preprocessing.segmentation import segment_foreground
    from src.restoration.ridge_reconstruction import reconstruct_blurred_ridges
    request = RestorationRequest(source, DamageType.BLUR, Severity.SEVERE, mask,
                                 np.zeros(mask.shape, dtype=bool))
    foreground = segment_foreground(source, np.zeros(mask.shape, dtype=bool))
    estimate, _ = reconstruct_blurred_ridges(request, foreground, mask)
    return np.where(mask, estimate, source).astype(np.uint8), "ridge reconstruction fallback", None
