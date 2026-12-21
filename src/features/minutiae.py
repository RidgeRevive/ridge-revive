"""Crossing-number minutiae with bounded branch verification."""
from dataclasses import dataclass
from math import atan2, hypot, tau

import numpy as np

from src.common.contracts import Mask, RestorationResult
from src.features.masking import valid_centers
from src.features.skeletonization import SkeletonMap, skeletonize_pair
from src.features.types import Minutia, MinutiaType

DEFAULT_TRACE_STEPS = 2
_RING = ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))


@dataclass(frozen=True, eq=False)
class MinutiaeResult:
    """Centers include the full trace footprint. Empty detections can be valid."""

    centers: Mask
    minutiae: tuple[Minutia, ...]
    skip_reason: str | None


def _neighbors(pixels: Mask, y: int, x: int):
    """Ignore diagonal shortcuts around an occupied orthogonal corner."""
    for dy, dx in _RING:
        if dy and dx and (pixels[y + dy, x] or pixels[y, x + dx]):
            continue
        if pixels[y + dy, x + dx]:
            yield y + dy, x + dx


def _branches(pixels: Mask, y: int, x: int, count: int, steps: int):
    """Reject short, merging or immediately branching arms within the trace."""
    seen = {(y, x)}
    arms = []
    for current in _neighbors(pixels, y, x):
        previous = (y, x)
        length = 0.0
        for step in range(steps):
            if current in seen:
                return None
            seen.add(current)
            cy, cx = current
            length += hypot(cy - previous[0], cx - previous[1])
            if step + 1 < steps:
                onward = [p for p in _neighbors(pixels, cy, cx) if p != previous]
                if len(onward) != 1:
                    return None
                previous, current = current, onward[0]
        arms.append((atan2(cy - y, cx - x) % tau, hypot(cy - y, cx - x) / length))
    return arms if len(arms) == count else None


def _extract(item: SkeletonMap, centers: Mask, steps: int) -> MinutiaeResult:
    if item.skip_reason or not centers.any():
        return MinutiaeResult(centers, (), item.skip_reason or "No verified trace neighborhood")

    pixels = item.skeleton
    ys, xs = np.nonzero(pixels & centers)
    ring = np.stack([pixels[ys + dy, xs + dx] for dy, dx in _RING])
    # Count cyclic 0-to-1 transitions, equivalent to half the total changes.
    cn = np.sum(ring & ~np.roll(ring, 1, axis=0), axis=0)
    points = []
    for i in np.flatnonzero((cn == 1) | (cn == 3)):
        y, x = int(ys[i]), int(xs[i])
        arms = _branches(pixels, y, x, int(cn[i]), steps)
        if not arms:
            continue
        # Endings point inward. At a fork choose the arm opposite the closest
        # pair of directions, breaking symmetric ties by clockwise angle.
        angles = sorted(angle for angle, _ in arms)
        if len(arms) == 1:
            kind, direction = MinutiaType.ENDING, angles[0]
        else:
            kind = MinutiaType.BIFURCATION
            gaps = [(angles[(j + 1) % 3] - angles[j]) % tau for j in range(3)]
            direction = min((gap, angles[(j + 2) % 3]) for j, gap in enumerate(gaps))[1]
        # Local straightness is a geometric heuristic, not a probability.
        quality = min(1.0, min(score for _, score in arms))
        points.append(Minutia(x, y, kind, direction, quality))
    return MinutiaeResult(centers, tuple(points), None)


def extract_minutiae_pair(
    result: RestorationResult, *, steps: int = DEFAULT_TRACE_STEPS
) -> tuple[MinutiaeResult, MinutiaeResult]:
    """Extract endings and forks on the shared before/after skeleton support."""
    if type(steps) is not int or steps < 2:
        raise ValueError("Trace length must be an integer of at least two pixels")
    before, after = skeletonize_pair(result)
    centers = valid_centers(before.eligible, steps)
    centers.setflags(write=False)
    return _extract(before, centers, steps), _extract(after, centers, steps)
