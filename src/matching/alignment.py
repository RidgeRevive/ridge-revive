"""Rigid geometric consensus from oriented minutia correspondences."""
from math import cos, pi, sin

import numpy as np

from src.features.types import FeatureSet
from src.matching.types import Alignment

_MAX_SEEDS = 256


def align(probe: FeatureSet, reference: FeatureSet, distances: np.ndarray,
          *, position_limit: float, angle_limit: float):
    """Resolve descriptor ties geometrically and enforce one-to-one assignments."""
    i, j = np.nonzero(np.isfinite(distances))
    if not i.size:
        return None, ()
    x, y, a = np.array([(p.x, p.y, p.orientation) for p in probe.minutiae], float).T[:, i]
    u, v, b = np.array([(p.x, p.y, p.orientation) for p in reference.minutiae], float).T[:, j]
    angles = (b - a + pi) % (2 * pi) - pi
    # Prefer distinctive pairs, but retain ties for repeated ridge patterns.
    seeds = np.argsort(distances[i, j], kind="stable")[:_MAX_SEEDS]
    best = (0, 0.0)
    transform, pairs = None, ()
    for k in seeds:
        angle = float(angles[k])
        c, s = cos(angle), sin(angle)
        tx = u - (c * x - s * y)
        ty = v - (s * x + c * y)
        position = np.hypot(tx - tx[k], ty - ty[k])
        rotation = np.abs((angles - angle + pi) % (2 * pi) - pi)
        valid = np.flatnonzero((position <= position_limit) & (rotation <= angle_limit))
        if valid.size < best[0]:
            continue
        cost = position / position_limit + rotation / angle_limit + distances[i, j]
        used_i, used_j, selected = set(), set(), []
        for t in valid[np.argsort(cost[valid], kind="stable")]:
            if i[t] not in used_i and j[t] not in used_j:
                used_i.add(i[t])
                used_j.add(j[t])
                selected.append(t)
        rank = (len(selected), -float(cost[selected].sum()))
        if rank > best:
            best = rank
            transform = Alignment(angle, float(tx[k]), float(ty[k]))
            pairs = tuple(sorted((int(i[t]), int(j[t])) for t in selected))
    return transform, pairs
