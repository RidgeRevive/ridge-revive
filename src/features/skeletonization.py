"""Mask-aware Guo-Hall thinning for paired ridge maps."""
from dataclasses import dataclass

import numpy as np

from src.common.contracts import Mask, RestorationResult
from src.features.masking import valid_centers
from src.features.ridges import detect_ridges_pair


@dataclass(frozen=True, eq=False)
class SkeletonMap:
    """Only interpret skeleton pixels inside the final shared eligibility."""

    eligible: Mask
    skeleton: Mask
    skip_reason: str | None


def _deletion_table(protect_east: bool) -> Mask:
    """Guo-Hall deletion decisions for all 256 clockwise neighbor patterns."""
    patterns = np.arange(256)
    n, ne, e, se, s, sw, w, nw = [(patterns >> i) & 1 for i in range(8)]
    transitions = ((1 - n) * (ne | e) + (1 - e) * (se | s)
                   + (1 - s) * (sw | w) + (1 - w) * (nw | n))
    pairs_a = (nw | n) + (ne | e) + (se | s) + (sw | w)
    pairs_b = (n | ne) + (e | se) + (s | sw) + (w | nw)
    neighbors = np.minimum(pairs_a, pairs_b)
    if protect_east:
        protected = (n | ne | (1 - se)) & e
    else:
        protected = (s | sw | (1 - nw)) & w
    return (transitions == 1) & (neighbors >= 2) & (neighbors <= 3) & (protected == 0)


_TABLES = (_deletion_table(protect_east=True), _deletion_table(protect_east=False))
_OFFSETS = ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))


def _thin_pass(pixels: Mask, centers: Mask, table: Mask) -> bool:
    """Read only verified neighborhoods, then delete simultaneously."""
    y, x = np.nonzero(pixels & centers)
    pattern = np.zeros(y.size, dtype=np.uint8)
    for bit, (dy, dx) in enumerate(_OFFSETS):
        pattern |= pixels[y + dy, x + dx].astype(np.uint8) << bit
    remove = table[pattern]
    pixels[y[remove], x[remove]] = False
    return bool(remove.any())


def skeletonize_pair(result: RestorationResult) -> tuple[SkeletonMap, SkeletonMap]:
    """Thin in lockstep so both images retain exactly the same support."""
    maps = detect_ridges_pair(result)
    eligible = maps[0].eligible
    images = [item.ridges.copy() for item in maps]

    # Each subiteration reads the previous 3x3 neighborhood. Even an
    # unchanged decision depends on that neighborhood, including the last pass.
    changed = True
    while changed and eligible.any() and any(image.any() for image in images):
        changed = False
        for table in _TABLES:
            eligible = valid_centers(eligible, 1)
            for image in images:
                changed |= _thin_pass(image, eligible, table)
                image &= eligible

    eligible.setflags(write=False)

    def output(index: int) -> SkeletonMap:
        skeleton = images[index]
        skeleton.setflags(write=False)
        reason = maps[index].skip_reason
        if reason is None and not eligible.any():
            reason = "No verified neighborhood remains after thinning"
        if reason is None and not skeleton.any():
            reason = "No verified skeleton pixels remain"
        return SkeletonMap(eligible, skeleton, reason)

    return output(0), output(1)
