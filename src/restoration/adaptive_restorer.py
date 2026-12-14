"""Apply one mask-aware restoration policy without changing coordinates."""
import cv2
import numpy as np

from src.common.contracts import DamageType, Gray, Mask, RestorationRequest, RestorationResult
from src.preprocessing.segmentation import segment_foreground
from src.restoration.morphology import refine_foreground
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
    runs = np.zeros_like(excluded)
    bridge = np.ones((3, 3), np.uint8)
    verified = max(int((~excluded).sum()), 1)
    for level in np.unique(image[~excluded]):
        members = ((image == level) & ~excluded).astype(np.uint8)
        dense = members.sum() > _DENSE_LEVEL * verified
        factor = _DENSE_FACTOR if dense else 1
        count, pieces, stats, _ = cv2.connectedComponentsWithStats(members, connectivity=8)
        large = stats[:, cv2.CC_STAT_AREA] >= _MIN_FLAT_RUN
        large[0] = False
        solid = large[pieces]
        runs |= solid
        count, labels = cv2.connectedComponents(cv2.dilate(members, bridge), connectivity=8)
        sizes = np.bincount(labels[members != 0], minlength=count)
        large = sizes >= factor * _MIN_FLAT_CLUSTER
        large[0] = False
        clustered = large[labels] & (members != 0)
        if clustered.any():
            # A cluster protects its pieces that continue a chain, and the
            # end dots of dotted chains: pieces beside a chained dot that
            # is not part of a solid run.
            linked = np.zeros(pieces.max() + 1, bool)
            linked[pieces[_chained(members, clustered)]] = True
            linked[0] = False
            chained = clustered & linked[pieces]
            dots = cv2.dilate((chained & ~solid).astype(np.uint8), np.ones((5, 5), np.uint8))
            linked[pieces[clustered & (dots != 0)]] = True
            linked[0] = False
            runs |= clustered & linked[pieces]
    return runs


def _chained(members: np.ndarray, candidates: Mask) -> Mask:
    """Candidates with same-level partners on opposite sides within distance 2.

    Dots and pieces of a gap continue a chain, so some member of every
    piece has partners on two opposite sides. A sample beside a run (an
    impulse sharing the gap's level) has partners on one side only, so
    chaining it into the cluster no longer protects it.
    """
    ys, xs = np.nonzero(candidates)
    padded = np.pad(members != 0, 2)
    present = np.stack([padded[ys + 2 + dy, xs + 2 + dx] for dy, dx in _OFFSETS], axis=1)
    pairs = present.astype(np.float32) @ _OPPOSITE  # opposite partners per offset
    chained = np.zeros(members.shape, bool)
    chained[ys, xs] = (pairs * present).any(axis=1)
    return chained


class AdaptiveRestorer:
    """Stateless implementation of the shared Restorer protocol.

    None means unknown localization for recoverable damage. An explicit
    empty mask selects no pixels. Verified neighbours can supply context
    outside the write area. Background is never a matching exclusion by
    itself. Scratch and missing-region safety is enforced by the request.
    """

    def restore(self, request: RestorationRequest) -> RestorationResult:
        if not isinstance(request, RestorationRequest):
            raise TypeError("Expected a RestorationRequest")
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

        # A standard deviation of two gray levels can already be meaningful
        # for low contrast. Other paths retain the segmentation default.
        threshold = 4.0 if request.damage_type == DamageType.LOW_CONTRAST else 100.0
        raw = segment_foreground(image, excluded, block_size=8, variance_threshold=threshold)
        foreground = raw & refine_foreground(raw, excluded, kernel_size=3)
        target &= foreground
        if request.damage_type == DamageType.NOISE:
            target &= ~_flat_runs(image, excluded)
        elif request.damage_type == DamageType.LOW_CONTRAST:
            target &= ~_flat_regions(image, excluded)
        if not target.any():
            return unchanged()

        processed, propagated = policy(request, foreground, target)
        # README handoff rule 3: once a filter has run, every output in the
        # request scope whose input footprint intersects the current
        # exclusions is marked, whether or not its value changed. The
        # original exclusions are always kept.
        accumulated = excluded | (propagated & scope)
        return RestorationResult(request, np.where(target, processed, image), accumulated)
