"""Mask-aware Guo-Hall thinning for paired ridge maps."""
from dataclasses import dataclass

import cv2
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


def _thin_pass(pixels: Mask, centers: Mask, table: Mask) -> Mask:
    """Read only verified neighborhoods, then delete simultaneously."""
    y, x = np.nonzero(pixels & centers)
    pattern = np.zeros(y.size, dtype=np.uint8)
    for bit, (dy, dx) in enumerate(_OFFSETS):
        pattern |= pixels[y + dy, x + dx].astype(np.uint8) << bit
    remove = table[pattern]
    deleted = np.zeros_like(pixels)
    deleted[y[remove], x[remove]] = True
    pixels[deleted] = False
    return deleted


def skeletonize_pair(result: RestorationResult) -> tuple[SkeletonMap, SkeletonMap]:
    """Thin in lockstep so both images retain exactly the same support."""
    maps = detect_ridges_pair(result)
    eligible = maps[0].eligible
    images = [item.ridges.copy() for item in maps]

    # Run both rules everywhere once. A previously checked decision can
    # change only if its 3x3 neighborhood changed since that rule last ran.
    # Keep separate work masks because the rules alternate.
    pending = [eligible.copy(), eligible.copy()]
    kernel = np.ones((3, 3), np.uint8)
    while any(mask.any() for mask in pending) and any(image.any() for image in images):
        for i, table in enumerate(_TABLES):
            active = pending[i] & eligible
            pending[i].fill(False)
            if not active.any():
                continue
            safe = active & valid_centers(eligible, 1)
            # Never read invalid neighbors. Losing eligibility is not a ridge
            # deletion: it must not create artificial endpoints in the input.
            eligible = eligible & (~active | safe)
            deleted = np.zeros_like(eligible)
            for image in images:
                deleted |= _thin_pass(image, safe, table)
                image &= eligible
            if deleted.any():
                affected = cv2.dilate(deleted.astype(np.uint8), kernel) != 0
                for mask in pending:
                    mask |= affected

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
