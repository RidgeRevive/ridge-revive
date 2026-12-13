"""Preprocessing steps applied before damage-specific restoration."""
from src.preprocessing.contrast import apply_clahe, equalize_histogram
from src.preprocessing.grayscale import to_grayscale
from src.preprocessing.normalization import normalize_image

__all__ = ["to_grayscale", "normalize_image", "equalize_histogram", "apply_clahe"]
