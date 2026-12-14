"""Evidence-driven noise restoration.

The damage label says *that* the image is noisy, not *which* noise it is.
Two noise models need opposite treatment:

- Impulse (salt-and-pepper) noise replaces isolated pixels with extreme
  values. Linear smoothing spreads every impulse into its neighbourhood, so
  only the detected impulses are replaced, by the median of their
  non-impulse 3x3 neighbours (a switching median). Every other pixel keeps
  its value, so ridges and flat gaps are untouched.
- Continuous (Gaussian-like) noise affects every pixel. A smoother is used
  only if Stein's unbiased risk estimate (SURE), computed from the noisy
  image itself, predicts a clear error reduction. Otherwise the image is
  left as it is; severity caps the strongest smoother that may be chosen.

Decisions use verified foreground pixels whose whole footprint is verified,
never a clean reference. Every executed 3x3 pass propagates exclusions by
one pixel, and no pass creates a new 0 or 255.
"""
from collections import Counter
from itertools import combinations

import cv2
import numpy as np

from src.common.contracts import Gray, Mask
from src.restoration.filters import gaussian_filter, median_filter
from src.restoration.gabor import estimate_orientation
from src.restoration.masking import expand_exclusion_mask
from src.restoration.morphology import erode_mask

_MIN_SAMPLES = 64  # below this the statistics are not trusted: no change
_MAD_TO_SIGMA = 1.4826
# An impulse deviates from its 3x3 median by more than max(40, 5 robust
# spreads), is the extreme of its neighbourhood and has no neighbour
# within half its jump, except near-equal twins: one, or two at severe
# severity where dense impulses cluster (so ridge endings and graded lines
# are not impulses; constant lines of 5+ pixels are protected upstream). Gaussian noise exceeds 5
# spreads with probability below 1e-6.
_IMPULSE_FLOOR = 40.0
_IMPULSE_SPREADS = 5.0
_IMPULSE_FRACTION = 0.002
_JOIN_FRACTION = 1 / 2  # a neighbour this close (relative to the jump) continues it
_MIN_IMPULSES = 3
_MIN_SUPPORT = 3  # verified non-impulse neighbours needed to replace an impulse
# Immerkaer's kernel cancels locally planar signal (and nearly cancels
# oblique ridge waves); white noise of sigma s gives a response of 6 s.
_LAPLACE = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float64)
_LAPLACE_GAIN = 6.0
_NOISE_BLOCK = 16
_MIN_NOISE_BLOCKS = 4
_NOISE_PERCENTILE = 20
_ALONG = 2.0  # pixels; bilinear samples this far never reuse the centre
_MIN_COHERENCE = 0.5
# A smoother must predict at least this fraction of the identity risk.
_MAX_RISK_RATIO = 0.9
_TIE_MARGIN = 0.02  # of the identity risk; SURE is a noisy estimate
# Strongest smoother allowed per severity (mild, moderate, severe).
_SMOOTHERS = (("g0.55",), ("g0.55", "g0.8"), ("g0.55", "g0.8", "median"))


def _no_new_saturation(image: Gray, values: np.ndarray) -> Gray:
    """Round and clip, keeping 0 and 255 only where the input had them."""
    low = (image != 0).astype(np.float64)
    high = np.where(image == 255, 255.0, 254.0)
    return np.clip(np.rint(values), low, high).astype(np.uint8)


def _neighbours(values: np.ndarray) -> np.ndarray:
    """The 8 neighbours of every pixel, replicating the image border."""
    padded = np.pad(values, 1, mode="edge")
    h, w = values.shape
    return np.stack([padded[y:y + h, x:x + w] for y, x in np.ndindex(3, 3) if (y, x) != (1, 1)])


def detect_impulses(image: Gray, sample: Mask,
                    max_twins: int = 1) -> tuple[Mask, np.ndarray] | None:
    """Isolated extreme pixels and their joined neighbours.

    Returns ``(impulses, joined)``, or None if ``sample`` (pixels whose 3x3
    footprint is verified, where the robust residual spread is measured) is
    too small to judge. ``joined`` (8, H, W) marks neighbours within half
    of a pixel's jump (``_JOIN_FRACTION``); ``max_twins`` near-equal neighbours may share an
    impulse's value (dense impulses cluster). Apart from the global spread,
    both results read only each pixel's own 3x3 neighbourhood.
    """
    if np.count_nonzero(sample) < _MIN_SAMPLES:
        return None
    values = image.astype(np.int16)
    around = _neighbours(values)
    residual = values - cv2.medianBlur(image, 3).astype(np.int16)
    spread = max(_MAD_TO_SIGMA * float(np.median(np.abs(residual[sample]))), 1.0)
    threshold = max(_IMPULSE_FLOOR, _IMPULSE_SPREADS * spread)
    extreme = (values >= around.max(axis=0)) | (values <= around.min(axis=0))
    # A neighbour within half the jump continues a structure (a line or a
    # ridge ending), unless all such neighbours are near-equal twins.
    distance = np.abs(around - values)
    joined = distance <= np.abs(residual) * _JOIN_FRACTION
    partners = joined.sum(axis=0)
    twins = (joined & (distance <= threshold / 4)).sum(axis=0)
    isolated = partners == np.minimum(twins, max_twins)
    return extreme & (np.abs(residual) > threshold) & isolated, joined


def is_impulse_noise(impulses: Mask, sample: Mask) -> bool:
    found = int(np.count_nonzero(impulses & sample))
    return found >= _MIN_IMPULSES and found >= _IMPULSE_FRACTION * np.count_nonzero(sample)


def remove_impulses(image: Gray, impulses: Mask, joined: np.ndarray, write: Mask,
                    verified: Mask) -> Gray:
    """Replace impulses inside ``write`` by the median of their verified support.

    The support is the 8 neighbours minus every detected impulse (of either
    polarity: a salt next to a pepper must not pull the median), minus the
    impulse's joined twins and minus neighbours outside ``verified`` (pixels
    whose own 3x3 footprint, which decided their impulse flag, is free of
    exclusions; so excluded values never reach an output through a flag).
    Border replicas count as their source pixel. With fewer than
    ``_MIN_SUPPORT`` values left the impulse is kept: no value is guessed.
    """
    output = image.copy()
    ys, xs = np.nonzero(impulses & write)
    if not ys.size:
        return output
    values = _neighbours(image)[:, ys, xs].astype(np.float64)
    unusable = (joined[:, ys, xs] | _neighbours(impulses)[:, ys, xs]
                | ~_neighbours(verified)[:, ys, xs])
    values[unusable] = np.nan
    enough = np.count_nonzero(~unusable, axis=0) >= _MIN_SUPPORT
    ys, xs, values = ys[enough], xs[enough], values[:, enough]
    if ys.size:
        output[ys, xs] = _no_new_saturation(image[ys, xs], np.nanmedian(values, axis=0))
    return output


def _block_level(values: np.ndarray, sample: Mask) -> float:
    """Low percentile of per-block medians of ``values`` over ``sample``.

    Ridge signal adds to noise in quadrature and varies over the image;
    blocks where the estimator cancels it give the noise alone. With too
    few blocks the global median is used.
    """
    # Blocks as rows: unsampled entries sort last as +inf, so each sampled
    # block's median is its middle sorted value, or the mean of the two.
    height, width = values.shape
    rows, cols = -(-height // _NOISE_BLOCK), -(-width // _NOISE_BLOCK)
    padded = np.full((rows * _NOISE_BLOCK, cols * _NOISE_BLOCK), np.inf)
    np.copyto(padded[:height, :width], values, where=sample)
    inside = np.zeros(padded.shape, bool)
    inside[:height, :width] = sample
    counts = inside.reshape(rows, _NOISE_BLOCK, cols, _NOISE_BLOCK).sum(axis=(1, 3))
    kept = counts >= _MIN_SAMPLES
    if np.count_nonzero(kept) < _MIN_NOISE_BLOCKS:
        return float(np.median(values[sample]))
    blocks = padded.reshape(rows, _NOISE_BLOCK, cols, _NOISE_BLOCK).swapaxes(1, 2)[kept]
    blocks = blocks.reshape(-1, _NOISE_BLOCK * _NOISE_BLOCK)
    counts = counts[kept]
    blocks.sort(axis=1)
    rows = np.arange(counts.size)
    upper = blocks[rows, counts // 2]
    lower = blocks[rows, (counts - 1) // 2]
    estimates = np.where(counts % 2 == 1, upper, (lower + upper) / 2)
    return float(np.percentile(estimates, _NOISE_PERCENTILE))


def _laplace_sigma(image: Gray, sample: Mask) -> float:
    """Immerkaer estimate: white noise of sigma s gives a response of 6 s."""
    response = np.abs(cv2.filter2D(image.astype(np.float64), cv2.CV_64F, _LAPLACE,
                                   borderType=cv2.BORDER_REPLICATE))
    return _MAD_TO_SIGMA * _block_level(response, sample) / _LAPLACE_GAIN


def _bilinear(values: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Sample ``values`` at float positions, replicating the border."""
    height, width = values.shape
    x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    fx, fy = x - x0, y - y0
    cols = np.clip(x0, 0, width - 1), np.clip(x0 + 1, 0, width - 1)
    rows = np.clip(y0, 0, height - 1), np.clip(y0 + 1, 0, height - 1)
    del x0, y0
    top = values[rows[0], cols[0]] * (1 - fx)
    top += values[rows[0], cols[1]] * fx
    bottom = values[rows[1], cols[0]] * (1 - fx)
    bottom += values[rows[1], cols[1]] * fx
    del rows, cols, fx
    top *= 1 - fy
    bottom *= fy
    top += bottom
    return top


def _along_ridge_sigma(image: Gray, exclusion_mask: Mask, sample: Mask) -> float | None:
    """Noise from second differences along the local ridge direction.

    d = I(p + u) - 2 I(p) + I(p - u) with |u| = 2 along the ridge cancels a
    straight ridge pattern. Bilinear samples at distance 2 never reuse p,
    so white noise of sigma s gives d a deviation of s * sqrt(4 + 2 sum w^2)
    (w: the bilinear weights), which standardizes every sample exactly.
    """
    ridge, coherence, invalid = estimate_orientation(image, exclusion_mask)
    usable = sample & ~invalid & (coherence >= _MIN_COHERENCE)
    if np.count_nonzero(usable) < _MIN_SAMPLES:
        return None
    ys, xs = np.nonzero(usable)
    dx, dy = _ALONG * np.cos(ridge[ys, xs]), _ALONG * np.sin(ridge[ys, xs])
    del ridge, coherence, invalid
    work = image.astype(np.float64)
    total = -2.0 * work[ys, xs]
    for sign in (-1.0, 1.0):
        total += _bilinear(work, xs + sign * dx, ys + sign * dy)
    fx, fy = np.abs(dx) % 1, np.abs(dy) % 1
    squares = ((1 - fx) ** 2 + fx ** 2) * ((1 - fy) ** 2 + fy ** 2)
    standardized = np.zeros(image.shape)
    standardized[ys, xs] = np.abs(total) / np.sqrt(4 + 2 * squares)
    return _MAD_TO_SIGMA * _block_level(standardized, usable)


def estimate_noise_sigma(image: Gray, sample: Mask,
                         exclusion_mask: Mask | None = None) -> float | None:
    """Robust noise estimate over ``sample`` (pixels with verified footprints).

    Ridge signal only inflates either estimator, so the smaller of the
    Immerkaer block estimate and the along-ridge estimate is used; a low
    estimate only makes the smoother choice more conservative.
    """
    if np.count_nonzero(sample) < _MIN_SAMPLES:
        return None
    sigma = _laplace_sigma(image, sample)
    if exclusion_mask is not None:
        along = _along_ridge_sigma(image, exclusion_mask, sample)
        if along is not None:
            sigma = min(sigma, along)
    return sigma


def _border_weight(length: int, kernel: np.ndarray) -> np.ndarray:
    """Per-position weight of the centre sample along one axis.

    BORDER_REPLICATE copies the edge pixel into the missing tap, so at the
    first (last) position the centre also receives the outer tap's weight.
    """
    weight = np.full(length, float(kernel[1]))
    weight[0] += float(kernel[0])
    weight[-1] += float(kernel[2])
    if length == 1:
        weight[0] = 1.0
    return weight


def _footprint(values: np.ndarray) -> np.ndarray:
    """The 9 replicated 3x3 samples of every pixel, centre at index 4."""
    padded = np.pad(values, 1, mode="edge")
    h, w = values.shape
    return np.stack([padded[y:y + h, x:x + w] for y, x in np.ndindex(3, 3)])


def _tie_share(others: list[int], copies: int, rank: int) -> float:
    """P(a block of ``copies`` covers ``rank`` among tied units in random order).

    In a uniformly random order the centre block sits at a uniform place
    j, preceded by a uniform j-subset of the other units (``others``: the
    sizes of their blocks).
    """
    units = len(others) + 1
    total = 0.0
    for before in range(units):
        subsets = list(combinations(others, before))
        hits = sum(rank - copies <= sum(subset) < rank for subset in subsets)
        total += hits / len(subsets)
    return total / units


def _median_divergence(image: Gray, filtered: Gray) -> np.ndarray:
    """d median / d y_i for the replicated 3x3 median, ties split by dither.

    An infinitesimal dither orders tied samples at random; replicated
    copies of one pixel move together as a block. Inside the image every
    sample is its own pixel, giving 1/m for m tied samples; on the border
    the blocks are enumerated exactly.
    """
    footprint = _footprint(image)
    tied = footprint == filtered
    divergence = np.where(image == filtered, 1.0 / np.maximum(tied.sum(axis=0), 1), 0.0)
    height, width = image.shape
    border = np.zeros(image.shape, bool)
    border[[0, -1], :] = border[:, [0, -1]] = True
    for y, x in zip(*np.nonzero(border & (image == filtered))):
        # Flat index of the pixel each replicated footprint sample copies.
        rows = np.clip(y + np.arange(-1, 2), 0, height - 1)
        cols = np.clip(x + np.arange(-1, 2), 0, width - 1)
        sources = (rows[:, None] * width + cols[None, :]).ravel()[tied[:, y, x]]
        blocks = Counter(sources.tolist())
        copies = blocks.pop(y * width + x)
        rank = 5 - int(np.count_nonzero(footprint[:, y, x] < filtered[y, x]))
        divergence[y, x] = _tie_share(list(blocks.values()), copies, rank)
    return divergence


def _smooth(name: str, image: Gray, exclusion_mask: Mask) -> tuple[Gray, Mask, np.ndarray]:
    """Filter output, propagated mask and per-pixel SURE divergence d f_i / d y_i.

    Gaussian: the separable centre weight, with the replicated border taps
    added at the image edges. Median: the output moves with y_i when y_i
    (in all its replicated copies) is the median. Integer images tie often;
    a tie is split as if by an infinitesimal dither, so the derivative is
    the probability that the copies of y_i hold the median's rank. Excluded outputs
    keep their input (derivative 1); they are never scored.
    """
    if name == "median":
        filtered, excluded = median_filter(image, exclusion_mask, 3)
        divergence = _median_divergence(image, filtered)
    else:
        sigma = float(name[1:])
        filtered, excluded = gaussian_filter(image, exclusion_mask, 3, sigma)
        kernel = cv2.getGaussianKernel(3, sigma)[:, 0]
        divergence = np.outer(_border_weight(image.shape[0], kernel),
                              _border_weight(image.shape[1], kernel))
    return filtered, excluded, np.where(excluded, 1.0, divergence)


def choose_smoother(image: Gray, exclusion_mask: Mask, sample: Mask, sigma: float,
                    level: int) -> tuple[Gray, Mask] | None:
    """The weakest allowed smoother whose SURE is near the lowest, or None.

    SURE(f) = mean((f(y) - y)^2) - s^2 + 2 s^2 mean(df/dy); the identity
    scores s^2. Only pixels in ``sample`` are scored. A smoother must beat
    the identity clearly; risks within the tie margin of the lowest count
    as equal and the weakest of them wins, so near-ties stay conservative.

    Limitations: SURE is unbiased only for Gaussian noise of known
    variance. ``sigma`` is an estimate (biased low by design), which shrinks
    the divergence penalty and the identity risk alike; the risk ratio and
    tie margin absorb part of that error. Rounding to uint8 adds about 1/12
    to the squared change and is not differentiable; it is ignored, as are
    clipped (0/255) noise samples, whose true derivative is 0.
    """
    if sigma <= 0 or np.count_nonzero(sample) < _MIN_SAMPLES:
        return None
    variance = sigma * sigma
    scored = []
    for name in _SMOOTHERS[level]:  # weakest first
        filtered, excluded, divergence = _smooth(name, image, exclusion_mask)
        change = filtered[sample].astype(np.float64) - image[sample]
        risk = float(np.mean(change * change)) + variance * (2 * divergence[sample].mean() - 1)
        scored.append((risk, filtered, excluded))
    lowest = min(risk for risk, _, _ in scored)
    if lowest >= _MAX_RISK_RATIO * variance:
        return None
    for risk, filtered, excluded in scored:
        if risk <= lowest + _TIE_MARGIN * variance:
            return filtered, excluded
    return None


def restore_noise(image: Gray, exclusion_mask: Mask, foreground: Mask, target: Mask,
                  level: int) -> tuple[Gray, Mask]:
    """Impulse removal and/or SURE-selected smoothing inside ``target``.

    Returns the processed image and the exclusions propagated through every
    executed pass. ``target`` pixels whose footprint leaves the foreground
    keep their values.
    """
    region = target & erode_mask(foreground, 3)
    excluded = exclusion_mask
    current = image
    passes = 0

    sample = region & ~expand_exclusion_mask(excluded, 3)
    evidence = detect_impulses(current, sample, max_twins=2 if level == 2 else 1)
    if evidence is not None and is_impulse_noise(evidence[0], sample):
        excluded = expand_exclusion_mask(excluded, 3)
        current = remove_impulses(current, *evidence, region & ~excluded, ~excluded)
        passes += 1

    # A second 3x3 pass reads first-pass outputs: footprint radius 2.
    size = 2 * passes + 3
    region = target & erode_mask(foreground, size)
    sample = region & ~expand_exclusion_mask(excluded, 3)
    # Score smoothers away from protected gaps when enough such pixels
    # exist: a constant gap is not noise and would bias the risk.
    inner = sample & erode_mask(target, size)
    if np.count_nonzero(inner) >= _MIN_SAMPLES:
        sample = inner
    sigma = estimate_noise_sigma(current, sample, excluded)
    chosen = None if sigma is None else choose_smoother(current, excluded, sample, sigma, level)
    if chosen is not None:
        filtered, excluded = chosen
        current = np.where(region & ~excluded, filtered, current)
    return _no_new_saturation(image, current.astype(np.float64)), excluded
