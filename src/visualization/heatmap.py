"""Block-wise quality heatmaps for regional damage analysis.

A quality heatmap measures how clear the ridges look (or how sharp the
image is) in each block. It is NOT AI damage detection: a block can score
low because the print is naturally faint, and localized damage can be small
enough to leave a block's mean high. Detected damage is drawn by
``src.visualization.damage_heatmap`` from the localizer's damage mask.

The image is split into square blocks. Each block is scored from per-pixel
maps computed once on the whole image, counting only pixels whose filter
footprint is fully eligible. Blocks with too little eligible area get NaN:
they are drawn gray and never receive a score.

Use the same eligible mask (``RestorationResult.matching_mask()``) for the
before and after images so the two heatmaps are comparable.
"""
import cv2
import numpy as np
from matplotlib import colormaps
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.figure import Figure

from src.common.contracts import Gray, Mask
from src.quality.metrics import CLARITY_RADIUS, _validate, coherence_map, footprint_mask

METRICS = ("clarity", "sharpness")
METRIC_LABELS = {
    "clarity": "Ridge clarity (orientation coherence, 0-1; quality, not damage detection)",
    "sharpness": "Sharpness (Laplacian variance; quality, not damage detection)",
}
_GRAY = np.array([128, 128, 128], np.uint8)


def _per_pixel(image: Gray, eligible: Mask, metric: str) -> tuple[np.ndarray, Mask]:
    if metric == "clarity":
        return coherence_map(image), footprint_mask(eligible, CLARITY_RADIUS)
    if metric == "sharpness":
        lap = cv2.Laplacian(image.astype(np.float64), cv2.CV_64F, ksize=1)
        return lap, footprint_mask(eligible, 1)
    raise ValueError(f"Unknown metric {metric!r}; choose one of {METRICS}")


def block_scores(
    image: Gray,
    eligible: Mask,
    block: int = 16,
    metric: str = "clarity",
    min_coverage: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Score every block and return ``(scores, coverage)``, both (rows, cols).

    ``clarity`` is the mean orientation coherence (0-1). ``sharpness`` is the
    Laplacian variance (unbounded). Blocks at the right/bottom edge may be
    smaller than ``block``. A block whose scorable fraction is below
    ``min_coverage`` gets NaN in ``scores``.
    """
    _validate(image, eligible)
    if block < 4:
        raise ValueError("block must be at least 4 pixels")
    if not 0.0 < min_coverage <= 1.0:
        raise ValueError("min_coverage must be in (0, 1]")
    values, region = _per_pixel(image, eligible, metric)
    h, w = image.shape
    rows, cols = -(-h // block), -(-w // block)
    scores = np.full((rows, cols), np.nan)
    coverage = np.zeros((rows, cols))
    for r in range(rows):
        for c in range(cols):
            ys, xs = slice(r * block, (r + 1) * block), slice(c * block, (c + 1) * block)
            sel = region[ys, xs]
            coverage[r, c] = sel.mean()
            if coverage[r, c] < min_coverage:
                continue
            picked = values[ys, xs][sel]
            scores[r, c] = picked.mean() if metric == "clarity" else picked.var()
    return scores, coverage


def colorize(scores: np.ndarray, vmin: float = 0.0, vmax: float = 1.0) -> np.ndarray:
    """Map block scores to RGB (red = poor, green = good); NaN blocks are gray."""
    if vmax <= vmin:
        raise ValueError("vmax must be greater than vmin")
    norm = np.clip((np.nan_to_num(scores, nan=vmin) - vmin) / (vmax - vmin), 0.0, 1.0)
    rgb = (colormaps["RdYlGn"](norm)[..., :3] * 255).round().astype(np.uint8)
    rgb[np.isnan(scores)] = _GRAY
    return rgb


def overlay(
    image: Gray,
    scores: np.ndarray,
    block: int = 16,
    alpha: float = 0.45,
    vmin: float = 0.0,
    vmax: float = 1.0,
) -> np.ndarray:
    """Blend the colored block heatmap over the fingerprint. Returns RGB uint8 (H, W, 3)."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    h, w = image.shape
    rows, cols = scores.shape
    if rows != -(-h // block) or cols != -(-w // block):
        raise ValueError("scores grid does not match image size and block")
    colors = colorize(scores, vmin, vmax)
    full = np.repeat(np.repeat(colors, block, axis=0), block, axis=1)[:h, :w]
    base = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    return cv2.addWeighted(full, alpha, base, 1.0 - alpha, 0.0)


def comparison_figure(
    before: Gray,
    after: Gray,
    eligible: Mask,
    block: int = 16,
    metric: str = "clarity",
    title: str = "Quality heatmap (ridge clarity) before / after restoration",
) -> Figure:
    """Side-by-side before/after heatmap figure sharing one color scale.

    Save it with ``fig.savefig(path, dpi=200)`` for the report or slides.
    """
    s_before, _ = block_scores(before, eligible, block, metric)
    s_after, _ = block_scores(after, eligible, block, metric)
    if metric == "clarity":
        vmin, vmax = 0.0, 1.0
    else:
        both = np.concatenate([s_before[~np.isnan(s_before)], s_after[~np.isnan(s_after)]])
        vmin, vmax = (0.0, float(both.max())) if both.size and both.max() > 0 else (0.0, 1.0)

    fig = Figure(figsize=(10, 5), layout="constrained")
    axes = fig.subplots(1, 2)
    for ax, img, s, name in ((axes[0], before, s_before, "Before"),
                             (axes[1], after, s_after, "After")):
        ax.imshow(overlay(img, s, block, vmin=vmin, vmax=vmax))
        valid = s[~np.isnan(s)]
        mean = f"{valid.mean():.3f}" if valid.size else "n/a"
        ax.set_title(f"{name} (mean {metric}: {mean})")
        ax.axis("off")
    fig.colorbar(ScalarMappable(Normalize(vmin, vmax), colormaps["RdYlGn"]),
                 ax=list(axes), shrink=0.8, label=METRIC_LABELS.get(metric, metric))
    fig.suptitle(title)
    fig.text(0.5, 0.01, "Quality map, not AI damage detection. Same color scale for both images; "
             "gray blocks have too few verified pixels to score.", ha="center", fontsize=8)
    return fig
