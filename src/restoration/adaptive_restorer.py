"""Apply one mask-aware restoration policy without changing coordinates."""
import os
from functools import partial
from pathlib import Path

import cv2
import numpy as np

from src.common.contracts import DamageType, Gray, Mask, RestorationRequest, RestorationResult, Severity
from src.preprocessing.segmentation import segment_foreground
from src.restoration.fine_blur import sharpen_fine_blur, use_fine_blur
from src.restoration.morphology import refine_foreground
from src.restoration.ridge_reconstruction import can_deblur, deblur, likely_missing
from src.restoration.strategy import select_strategy


def _flat_regions(image: Gray, excluded: Mask) -> Mask:
    """Protect every member of a uniform verified 2x2 patch, including edges."""
    flat = np.zeros_like(excluded)
    windows = np.lib.stride_tricks.sliding_window_view
    pixels = windows(image, (2, 2))
    valid = ~windows(excluded, (2, 2)).any(axis=(-2, -1))
    uniform = valid & (pixels.min(axis=(-2, -1)) == pixels.max(axis=(-2, -1)))
    for y, x in np.ndindex(2, 2):
        flat[y:y + uniform.shape[0], x:x + uniform.shape[1]] |= uniform
    return flat


# Equal-valued pixels forming a flat gap. On noisy ridges (Gaussian noise
# sigma 8-25, 40 images of 128x128), random 8-connected runs of five or
# more pixels of one mid-gray level covered about 2 pixels per image, so a
# five-pixel run already identifies a short gap in any orientation and at
# any intensity. Clusters with gaps of one pixel (Chebyshev distance 2)
# reached 11 random members while a level held at most 1.6% of the
# verified pixels. Denser levels (clipped noise or salt-and-pepper
# impulses, up to 13%) chain into large clusters, so they need four times
# the cluster size. The density, not the gray value, sets the threshold.
_MIN_FLAT_RUN = 5
_MIN_FLAT_CLUSTER = 16
_DENSE_LEVEL = 0.03
_DENSE_FACTOR = 4
# Offsets within Chebyshev distance 2 and which pairs point to opposite sides.
_OFFSETS = np.array([(dy, dx) for dy in range(-2, 3) for dx in range(-2, 3) if dy or dx])
_OPPOSITE = (_OFFSETS @ _OFFSETS.T < 0).astype(np.float32)


def _flat_runs(image: Gray, excluded: Mask) -> Mask:
    """Protect constant gaps, including thin, diagonal and dotted ones.

    A noise filter would fill a thin constant gap from the ridges on
    either side, synthesizing ridges. A gap narrower than a pixel
    rasterizes into dots up to two pixels apart, so samples of one level
    are grouped both as 8-connected runs and as clusters within distance
    2. Random equal values in noise form only small groups, so minimum
    sizes keep them filterable. Thresholds never depend on the gray value
    itself, so saturated gaps are protected like mid-gray ones. Excluded
    samples never support a run.
    """
    # C order, whatever the input layout: protected pixels are written
    # through ravel(), which is a view only for a C-contiguous array.
    runs = np.zeros(excluded.shape, bool)
    height, width = image.shape
    bridge = np.ones((3, 3), np.uint8)
    # Group verified pixels by level once; each level is then processed on
    # its own members and the bounding box around them (two pixels wider,
    # the largest neighbourhood read below), not on the whole image.
    verified_pixels = np.flatnonzero(~excluded)
    values = image.ravel()[verified_pixels]
    by_level = verified_pixels[np.argsort(values, kind="stable")]
    counts = np.bincount(values, minlength=256)
    ends = np.cumsum(counts)
    verified = max(verified_pixels.size, 1)
    for level in np.flatnonzero(counts):
        flat = by_level[ends[level] - counts[level]:ends[level]]
        ys, xs = np.divmod(flat, width)
        top, left = max(int(ys.min()) - 2, 0), max(int(xs.min()) - 2, 0)
        ys, xs = ys - top, xs - left
        members = np.zeros((min(int(ys.max()) + top + 3, height) - top,
                            min(int(xs.max()) + left + 3, width) - left), np.uint8)
        members[ys, xs] = 1
        factor = _DENSE_FACTOR if flat.size > _DENSE_LEVEL * verified else 1
        count, pieces = cv2.connectedComponents(members, connectivity=8)
        piece = pieces[ys, xs]
        solid = np.bincount(piece, minlength=count)[piece] >= _MIN_FLAT_RUN
        count, labels = cv2.connectedComponents(cv2.dilate(members, bridge), connectivity=8)
        label = labels[ys, xs]
        clustered = np.bincount(label, minlength=count)[label] >= factor * _MIN_FLAT_CLUSTER
        protected = solid
        if clustered.any():
            # A cluster protects its pieces that continue a chain, and the
            # end dots of dotted chains: pieces beside a chained dot that
            # is not part of a solid run.
            linked = np.zeros(piece.max() + 1, bool)
            cy, cx = ys[clustered], xs[clustered]
            linked[piece[clustered][_chained(members, cy, cx)]] = True
            chained = clustered & linked[piece]
            dots = np.zeros(members.shape, np.uint8)
            dots[ys[chained & ~solid], xs[chained & ~solid]] = 1
            near = _within(dots, cy, cx, 2)
            linked[piece[clustered][near]] = True
            protected = solid | (clustered & linked[piece])
        runs.ravel()[flat[protected]] = True
    return runs


def _within(raster: np.ndarray, ys: np.ndarray, xs: np.ndarray, radius: int) -> np.ndarray:
    """Whether ``raster`` is nonzero within Chebyshev ``radius`` of each point."""
    padded = np.pad(raster != 0, radius)
    found = np.zeros(ys.size, bool)
    for dy, dx in np.ndindex(2 * radius + 1, 2 * radius + 1):
        found |= padded[ys + dy, xs + dx]
    return found


def _chained(members: np.ndarray, ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
    """Points with same-level partners on opposite sides within distance 2.

    Dots and pieces of a gap continue a chain, so some member of every
    piece has partners on two opposite sides. A sample beside a run (an
    impulse sharing the gap's level) has partners on one side only, so
    chaining it into the cluster no longer protects it.
    """
    padded = np.pad(members != 0, 2)
    present = np.stack([padded[ys + 2 + dy, xs + 2 + dx] for dy, dx in _OFFSETS], axis=1)
    pairs = present.astype(np.float32) @ _OPPOSITE  # opposite partners per offset
    return (pairs * present).any(axis=1)


LEARNED_ENV = "RIDGEREVIVE_LEARNED_RESTORATION"
SEVERE_BLUR_ENV = "RIDGEREVIVE_SEVERE_BLUR"
# Tried in order; the first model that supports a damage type restores it.
LEARNED_CHECKPOINTS = ("deblur.pt", "learned_restoration.pt")


def load_learned_models(models_dir: Path = Path("models"), severe: str = "skip") -> list:
    """Learned restorers found in ``models_dir``; empty without PyTorch or checkpoints."""
    try:
        from src.restoration.learned_deblur import LearnedDeblur
    except ImportError:  # pragma: no cover - the module itself imports without torch
        return []
    models = []
    for name in LEARNED_CHECKPOINTS:
        path = Path(models_dir) / name
        if path.is_file():
            try:
                models.append(LearnedDeblur(path, severe=severe))
            except (RuntimeError, ValueError, OSError):
                continue  # no PyTorch or not a usable checkpoint: keep the classical path
    return models


_LEARNED_CACHE: dict[tuple, list] = {}


def _default_learned() -> list:
    """Opt-in: set RIDGEREVIVE_LEARNED_RESTORATION=1 (and optionally
    RIDGEREVIVE_SEVERE_BLUR=skip|exclude|trust) to use the learned models.
    Loaded once per setting and shared by every AdaptiveRestorer."""
    if not learned_enabled():
        return []
    key = (os.environ.get(SEVERE_BLUR_ENV, "skip"), str(Path("models").resolve()))
    if key not in _LEARNED_CACHE:
        _LEARNED_CACHE[key] = load_learned_models(severe=key[0])
    return _LEARNED_CACHE[key]


def learned_enabled() -> bool:
    """Whether new AdaptiveRestorer instances use the learned models."""
    return os.environ.get(LEARNED_ENV, "").lower() in ("1", "true", "yes")


def set_learned_enabled(enabled: bool) -> None:
    """Switch the learned models on or off for restorers created from now on
    (the desktop app's engine selector). Tests leave it off by default."""
    os.environ[LEARNED_ENV] = "1" if enabled else "0"


def learned_available(models_dir: Path = Path("models")) -> bool:
    """True when at least one learned checkpoint can be loaded (PyTorch and a file)."""
    key = (os.environ.get(SEVERE_BLUR_ENV, "skip"), str(Path(models_dir).resolve()))
    if key not in _LEARNED_CACHE:
        _LEARNED_CACHE[key] = load_learned_models(Path(models_dir), severe=key[0])
    return bool(_LEARNED_CACHE[key])


def learned_model_name(request: RestorationRequest) -> str | None:
    """File name of the learned model the default AdaptiveRestorer would use, or None."""
    model = AdaptiveRestorer().learned_model_for(request)
    return None if model is None else Path(getattr(model, "path", "learned model")).name


class AdaptiveRestorer:
    """Stateless implementation of the shared Restorer protocol.

    None means unknown localization for recoverable damage. An explicit
    empty mask selects no pixels. Verified neighbours can supply context
    outside the write area. Background is never a matching exclusion by
    itself. Scratch and missing-region safety is enforced by the request.

    ``learned`` restorers (see ``src.restoration.learned_deblur``) take over
    the damage types they support; every other request uses the classical
    policies. By default none are used unless RIDGEREVIVE_LEARNED_RESTORATION
    is set, so tests and experiments stay reproducible.
    """

    def __init__(self, learned: list | None = None) -> None:
        self._learned = list(learned) if learned is not None else _default_learned()

    def learned_model_for(self, request: RestorationRequest):
        """The learned restorer that will handle ``request``, or None."""
        takes = lambda m: m.takes(request) if hasattr(m, "takes") else m.supports(request.damage_type)
        return next((m for m in self._learned if takes(m)), None)

    def restore(self, request: RestorationRequest) -> RestorationResult:
        if not isinstance(request, RestorationRequest):
            raise TypeError("Expected a RestorationRequest")
        learned = self.learned_model_for(request)
        if learned is not None:
            return learned.restore(request)
        image, excluded = request.image, request.exclusion_mask

        def unchanged() -> RestorationResult:
            return RestorationResult(request, image, excluded)

        policy = select_strategy(request)
        if policy is None or excluded.all() or min(image.shape) < 3:
            return unchanged()
        # Pixels this request may write: verified and inside the damage mask.
        scope = ~excluded
        if request.damage_mask is not None:
            scope &= request.damage_mask
        target = scope.copy()
        if not target.any():
            return unchanged()

        if likely_missing(request):
            return RestorationResult(request, image, excluded | scope)
        if can_deblur(request):
            return RestorationResult(request, deblur(request), excluded)

        if (request.damage_type == DamageType.BLUR and request.severity == Severity.SEVERE
                and request.damage_mask is not None and request.damage_mask.all()):
            # No safe context for localized deconvolution.
            return unchanged()

        # A standard deviation of two gray levels can already be meaningful
        # for low contrast. Other paths retain the segmentation default.
        threshold = 4.0 if request.damage_type == DamageType.LOW_CONTRAST else 100.0
        raw = segment_foreground(image, excluded, block_size=8, variance_threshold=threshold)
        foreground = raw & refine_foreground(raw, excluded, kernel_size=3)
        if request.damage_type != DamageType.LOW_CONTRAST:
            # Low contrast maps every verified pixel in scope through one
            # monotone curve, background included, so no gray level keeps
            # its value beside a stretched copy of itself (no seams).
            target &= foreground
        if request.damage_type == DamageType.NOISE:
            eligible = ~excluded & foreground & ~_flat_runs(image, excluded)
            target &= eligible
            if request.damage_mask is not None:
                # Pixels outside the damage mask are unaffected by contract.
                # Selected like the target, they show how each noise pass
                # would treat this print's undamaged ridges; never written.
                outside = ~excluded & foreground & ~request.damage_mask
                policy = partial(policy, control=eligible & outside, outside=outside)
        elif request.damage_type == DamageType.BLUR and use_fine_blur(request, foreground):
            target &= ~(_flat_regions(image, excluded) | _flat_runs(image, excluded))
            policy = sharpen_fine_blur
        # Low contrast writes flat patches too: one monotone tone curve keeps
        # every plateau uniform and cannot split or merge ridges. Pinning
        # plateaus blocked the stretch on near-binary prints (SOCOFing:
        # ridges and valleys are plateaus), leaving severe faint prints in
        # their 96-160 range and thickening ridges at the pinned levels.
        if not target.any():
            return unchanged()

        processed, propagated = policy(request, foreground, target)
        # README handoff rule 3: once a filter has run, every output it
        # writes (the target) whose input footprint intersects the current
        # exclusions is marked, whether or not its value changed. Pixels
        # outside the target keep their original value, read no footprint
        # and stay eligible. The original exclusions are always kept.
        accumulated = excluded | (propagated & target)
        return RestorationResult(request, np.where(target, processed, image), accumulated)
