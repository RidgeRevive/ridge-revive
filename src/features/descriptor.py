"""Orientation-aligned local intensity descriptors for fingerprint minutiae."""
import cv2
import numpy as np

from src.common.contracts import Gray, RestorationResult
from src.features.masking import valid_centers
from src.features.minutiae import DEFAULT_TRACE_STEPS, MinutiaeResult, extract_minutiae_pair
from src.features.types import ExtractionResult, FeatureSet

# Eight samples per ring, ordered clockwise from the minutia direction.
_RADII = (2, 4, 6)
_ANGLES = np.arange(8) * (np.pi / 4)


def _describe(image: Gray, detections: MinutiaeResult, centers: np.ndarray,
              radii: tuple[int, int, int]) -> ExtractionResult:
    support = radii[-1] + 1
    if detections.skip_reason is not None:
        return ExtractionResult(None, detections.skip_reason)
    if not centers.any():
        return ExtractionResult(None, "No verified descriptor neighborhood")

    points = []
    rows = []
    for point in detections.minutiae:
        if not centers[point.y, point.x]:
            continue
        angles = _ANGLES + point.orientation
        # Sample a verified local patch so map coordinates stay small.
        x, y = point.x, point.y
        patch = image[y-support:y+support+1, x-support:x+support+1]
        map_x = support + np.outer(radii, np.cos(angles))
        map_y = support + np.outer(radii, np.sin(angles))
        samples = cv2.remap(patch.astype(np.float32), map_x.astype(np.float32),
                            map_y.astype(np.float32), cv2.INTER_LINEAR)
        # Include the center and normalize for uniform brightness and gain changes.
        values = np.append(samples.ravel(), image[y, x]).astype(np.float64)
        values -= values.mean()
        norm = np.linalg.norm(values)
        if norm == 0:
            continue
        points.append(point)
        rows.append(tuple((values / norm).tolist()))
    return ExtractionResult(FeatureSet(tuple(points), tuple(rows)))


def describe_with_detections(
    result: RestorationResult, *, radii: tuple[int, int, int] = _RADII,
    steps: int = DEFAULT_TRACE_STEPS,
) -> tuple[tuple[MinutiaeResult, ExtractionResult], tuple[MinutiaeResult, ExtractionResult]]:
    """Return detections and descriptors together for each image in one pass."""
    if (len(radii) != 3 or any(type(r) is not int for r in radii)
            or not 0 < radii[0] < radii[1] < radii[2]):
        raise ValueError("Expected three increasing positive integer radii")
    # Include one extra pixel for bilinear interpolation.
    support = radii[-1] + 1
    before, after = extract_minutiae_pair(result, steps=steps)
    centers = valid_centers(before.centers, support)
    return ((before, _describe(result.request.image, before, centers, radii)),
            (after, _describe(result.restored, after, centers, radii)))


def describe_pair(result: RestorationResult) -> tuple[ExtractionResult, ExtractionResult]:
    """Return 25-value rows and their corresponding minutiae for both images."""
    (_, left), (_, right) = describe_with_detections(result)
    return left, right
