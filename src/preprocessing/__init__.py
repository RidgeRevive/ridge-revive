"""Preprocessing steps applied before damage-specific restoration."""
from src.preprocessing.grayscale import to_grayscale
from src.preprocessing.normalization import normalize_image

__all__ = ["to_grayscale", "normalize_image"]
