"""Orientation-aware Gabor enhancement with exclusion propagation.

Angles are in radians in image coordinates (x to the right, y downward),
reduced to [0, pi). Two directions are kept apart:

- *ridge orientation*: the direction the ridges run along;
- *wave orientation*: the direction across the ridges, along which
  intensity oscillates. It equals the dominant gradient direction and is
  the ``theta`` that ``cv2.getGaborKernel`` expects.

``wave = (ridge - pi/2) mod pi``.

Footprints (all centered squares, BORDER_REPLICATE at image borders):

1. Sobel gradients read a 3x3 neighbourhood.
2. The structure tensor sums gradient products over an
   ``orientation_window`` square, so orientation at a pixel depends on the
   image within ``1 + orientation_window // 2``.
3. The Gabor filters and the local mean read a ``kernel_size`` square.
4. The periodicity check averages the Gabor pair energy over a
   ``periodicity_window`` square and compares it with the image variance
   over ``kernel_size + periodicity_window - 1``, so it depends on the
   image within ``kernel_size // 2 + periodicity_window // 2``.
5. The repetition check samples that band energy one wavelength before
   and after the pixel, adding ``ceil(wavelength)`` to the radius.
6. Direct cycle samples extend up to two wavelengths each way, clipped
   to the existing repetition footprint and image bounds.

Periodicity: coherence alone also accepts isolated step edges, which a
Gabor filter would turn into artificial ringing. A pixel is therefore only
enhanced if most of its local signal energy lies in the tuned ridge band,
measured with an even/odd (quadrature) Gabor pair. On synthetic tests,
repeated ridges with periods 7-11 (tuned to 9) score 0.4-1.0 even with
strong noise; step edges score below 0.2 and noise below 0.31, under the
default threshold of 0.35. A single dark line also carries in-band energy,
so repetition is required as well: the band energy one wavelength before
and after the pixel must be at least 0.7 of the largest of the three.
Replicated edges can also give uniform energy. Require alternating
ridge and valley samples on both sides in the original image as well.

Unusable pixels (excluded, or outside the supplied foreground) are zeroed
in a working copy, and every output whose footprint touches them is left
unenhanced. Exclusions are propagated through each footprint and returned;
background only blocks enhancement. Unenhanced pixels keep their original
values, so missing ridges are never reconstructed.
"""
import math

import cv2
import numpy as np

from src.common.contracts import Gray, Mask
from src.preprocessing.normalization import _validate
from src.restoration.masking import expand_exclusion_mask

_ENERGY_EPSILON = 1e-6  # squared Sobel units; a 1-level step already gives 16


def _odd_size(value: int, name: str, minimum: int = 3) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"Expected an integer {name}, got {type(value).__name__}")
    if value < minimum or value % 2 == 0:
        raise ValueError(f"{name} must be an odd integer >= {minimum}, got {value}")
    return int(value)


def _number(value: float, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"Expected a numeric {name}, got {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"{name} is too large to be represented as a float") from None
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {number}")
    return number


def _unusable_pixels(image: Gray, exclusion_mask: Mask, foreground: Mask | None) -> np.ndarray:
    _validate(image, exclusion_mask)
    if foreground is None:
        return exclusion_mask.copy()
    if not isinstance(foreground, np.ndarray) or foreground.dtype != np.bool_:
        raise TypeError("Expected foreground as a bool ndarray or None")
    if foreground.shape != image.shape:
        raise ValueError(
            f"foreground shape {foreground.shape} does not match image shape {image.shape}"
        )
    return exclusion_mask | ~foreground


def _orientation_field(
    work: np.ndarray, unusable: np.ndarray, window: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Wave orientation, coherence and invalid mask from the structure tensor."""
    gradient_invalid = expand_exclusion_mask(unusable, 3)
    gx = cv2.Sobel(work, cv2.CV_64F, 1, 0, ksize=3, borderType=cv2.BORDER_REPLICATE)
    gy = cv2.Sobel(work, cv2.CV_64F, 0, 1, ksize=3, borderType=cv2.BORDER_REPLICATE)
    gx[gradient_invalid] = 0.0
    gy[gradient_invalid] = 0.0

    def window_sum(values: np.ndarray) -> np.ndarray:
        return cv2.boxFilter(values, cv2.CV_64F, (window, window), normalize=False,
                             borderType=cv2.BORDER_REPLICATE)

    gxx, gyy, gxy = window_sum(gx * gx), window_sum(gy * gy), window_sum(gx * gy)
    del gx, gy
    invalid = expand_exclusion_mask(gradient_invalid, window)

    # Doubled-angle averaging: the dominant gradient (wave) direction.
    gxy *= 2.0
    difference = gxx - gyy
    wave = np.arctan2(gxy, difference)
    wave *= 0.5
    np.mod(wave, np.pi, out=wave)
    energy = gxx
    energy += gyy
    del gyy
    coherence = np.hypot(difference, gxy)
    del difference, gxy
    textured = energy > _ENERGY_EPSILON
    np.divide(coherence, energy, out=coherence, where=textured)
    coherence[~textured] = 0.0
    np.clip(coherence, 0.0, 1.0, out=coherence)
    coherence[invalid] = 0.0
    return wave, coherence, invalid


def estimate_orientation(
    image: Gray,
    exclusion_mask: Mask,
    foreground: Mask | None = None,
    window_size: int = 15,
) -> tuple[np.ndarray, np.ndarray, Mask]:
    """Estimate local ridge orientation and its coherence.

    Uses the structure tensor of Sobel gradients summed over a
    ``window_size`` square of verified foreground pixels only. Returns
    ``(ridge_orientation, coherence, invalid)``:

    - ``ridge_orientation``: float64 radians in [0, pi), NaN where invalid;
    - ``coherence``: float64 in [0, 1]; 1 for perfectly parallel ridges, 0
      for flat, isotropic or invalid regions;
    - ``invalid``: bool mask of pixels whose gradient or window footprint
      touches an excluded or background pixel.

    Raises:
        TypeError, ValueError: for invalid inputs or a ``window_size`` that
            is not an odd integer >= 3.
    """
    unusable = _unusable_pixels(image, exclusion_mask, foreground)
    window = _odd_size(window_size, "window_size")
    work = np.where(unusable, 0.0, image.astype(np.float64))
    wave, coherence, invalid = _orientation_field(work, unusable, window)
    ridge = np.mod(wave + np.pi / 2, np.pi)
    ridge[invalid] = np.nan
    return ridge, coherence, invalid


_MIN_WAVELENGTH = 3.0  # pixels per period; below this the sampled wave aliases
_MIN_PERIODS_IN_KERNEL = 1.5
_MIN_EFFICIENCY = 0.5  # cosine similarity between kernel and matched wave
_MAX_KERNEL_GAIN = 2.0  # L1 norm of the normalized kernel
# Band energy one wavelength before and after a pixel must be at least this
# fraction of the largest of the three.
_MIN_REPETITION = 0.7


def _shifted(values: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Sample ``values`` at ``(x + dx, y + dy)`` bilinearly, replicating borders."""
    matrix = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]])
    return cv2.warpAffine(values, matrix, (values.shape[1], values.shape[0]),
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


def _supported_cycles(
    work: np.ndarray, candidates: Mask, bins: np.ndarray, count: int,
    wavelength: float, mean: np.ndarray, variance: np.ndarray, radius: int,
) -> Mask:
    """Count alternating bright/dark lobes in the original wave profile.

    Sample both sides without border replication. Ignore weak crossings
    near the mean. Five transitions rule out even two isolated stripes.
    """
    y, x = np.nonzero(candidates)
    theta = bins[y, x] * (np.pi / count)
    dx = wavelength * np.cos(theta)
    dy = wavelength * np.sin(theta)
    inside = ((np.abs(dx) <= np.minimum(x, work.shape[1] - 1 - x) + 1e-10)
              & (np.abs(dy) <= np.minimum(y, work.shape[0] - 1 - y) + 1e-10))
    x, y, dx, dy = (v[inside] for v in (x, y, dx, dy))
    result = np.zeros_like(candidates)
    if not x.size:
        return result
    centre = mean[y, x]
    margin = 0.5 * np.sqrt(variance[y, x])
    previous = np.zeros(x.size, np.int8)
    transitions = np.zeros(x.size, np.int8)
    supported = np.ones(x.size, bool)
    steps = min(16, math.floor(8 * radius / wavelength))
    for offsets in (range(-steps, 1), range(1, steps + 1)):
        before = transitions.copy()
        for step in offsets:
            row = np.rint(y + dy * (step / 8)).astype(int)
            col = np.rint(x + dx * (step / 8)).astype(int)
            valid = (row >= 0) & (col >= 0) & (row < work.shape[0]) & (col < work.shape[1])
            sample = work[row.clip(0, work.shape[0] - 1), col.clip(0, work.shape[1] - 1)]
            high = valid & (sample > centre + margin)
            low = valid & (sample < centre - margin)
            sign = high.astype(np.int8) - low
            transitions += previous * sign < 0
            previous = np.where(sign, sign, previous)
        supported &= transitions - before >= 2
    result[y, x] = supported & (transitions >= 5)
    return result


def _gabor_pair(
    wave_orientation: float, size: int, sigma: float, wavelength: float, gamma: float
) -> tuple[np.ndarray, np.ndarray]:
    """Validated, zero-mean even and odd kernels with unit matched gain."""
    half = size // 2
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
    phase = 2 * np.pi * (xx * math.cos(wave_orientation) + yy * math.sin(wave_orientation)) / wavelength
    pair = []
    for psi, carrier in ((0.0, np.cos(phase)), (np.pi / 2, -np.sin(phase))):
        kernel = cv2.getGaborKernel((size, size), sigma, wave_orientation, wavelength, gamma, psi,
                                    ktype=cv2.CV_64F)
        kernel -= kernel.mean()
        gain = float((kernel * carrier).sum())
        norms = float(np.linalg.norm(kernel) * np.linalg.norm(carrier))
        # OpenCV builds the kernel point-reversed, which flips the odd kernel's
        # sign; dividing by the signed gain restores the matched polarity.
        if not (norms > 0 and abs(gain) / norms >= _MIN_EFFICIENCY):
            raise ValueError(
                "Gabor parameters give a degenerate kernel that barely matches the ridge "
                "wave; increase sigma or kernel_size relative to the wavelength"
            )
        kernel /= gain
        if np.abs(kernel).sum() > _MAX_KERNEL_GAIN:
            raise ValueError("Gabor parameters give an excessive kernel gain")
        pair.append(kernel)
    return pair[0], pair[1]


def _validated_gabor_params(
    kernel_size: int, sigma: float, wavelength: float, gamma: float
) -> tuple[int, float, float, float]:
    size = _odd_size(kernel_size, "kernel_size")
    sigma = _number(sigma, "sigma")
    wavelength = _number(wavelength, "wavelength")
    gamma = _number(gamma, "gamma")
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}")
    if gamma <= 0:
        raise ValueError(f"gamma must be positive, got {gamma}")
    if wavelength < _MIN_WAVELENGTH:
        raise ValueError(f"wavelength must be at least {_MIN_WAVELENGTH} pixels, got {wavelength}")
    if wavelength * _MIN_PERIODS_IN_KERNEL > size:
        raise ValueError(
            f"kernel_size {size} must span at least {_MIN_PERIODS_IN_KERNEL} periods of "
            f"wavelength {wavelength}"
        )
    return size, sigma, wavelength, gamma


def gabor_kernel(
    wave_orientation: float,
    kernel_size: int = 17,
    sigma: float = 4.0,
    wavelength: float = 9.0,
    gamma: float = 1.0,
) -> np.ndarray:
    """Zero-mean Gabor kernel tuned to waves along ``wave_orientation``.

    Built with ``cv2.getGaborKernel`` (phase 0, so it is even), shifted to
    zero mean so flat regions give no response, then scaled so a matching
    unit-amplitude cosine wave yields a response of exactly 1. ``gamma`` is
    the spatial aspect ratio of the Gaussian envelope.

    Validation: ``wavelength`` must be at least 3 pixels (sampling) and the
    kernel must span at least 1.5 periods. Kernels whose cosine similarity
    with the matched wave is below 0.5, or whose absolute weights sum to
    more than 2 (the largest possible amplification), are rejected as
    degenerate; such parameters would mostly amplify noise or saturate.

    Raises:
        TypeError, ValueError: for invalid or degenerate parameters.
    """
    theta = _number(wave_orientation, "wave_orientation")
    size, sigma, wavelength, gamma = _validated_gabor_params(kernel_size, sigma, wavelength, gamma)
    return _gabor_pair(theta, size, sigma, wavelength, gamma)[0]


def _local_structure(
    work: np.ndarray, candidates: Mask, bins: np.ndarray, count: int,
    size: int, wavelength: float,
) -> Mask:
    """Protect uniform runs, including the pixels on their boundaries.

    Three equal samples can form a one-pixel-wide gap. Accept such
    a target only if its varying profile repeats across ridges. For
    two-level ridges, allow a one-sample edge displacement by checking
    for both levels in each shifted patch.
    """
    h, w = work.shape
    padded = np.pad(work, 1, constant_values=-1)
    matches = np.zeros(work.shape, np.uint8)
    for y, x in np.ndindex(3, 3):
        matches += work == padded[y:y + h, x:x + w]
    # Include endpoints of thin connected runs, without counting
    # disconnected samples of the same intensity in nearby ridges.
    interior = np.pad(matches >= 3, 1)
    flat = matches >= 3
    for y, x in np.ndindex(3, 3):
        neighbour = np.s_[y:y + h, x:x + w]
        flat |= interior[neighbour] & (work == padded[neighbour])

    patch = np.ones((3, 3), np.uint8)
    patch_high, patch_low = cv2.dilate(work, patch), cv2.erode(work, patch)
    varying = patch_high != patch_low
    evidence = candidates & varying & ~flat
    y, x = np.nonzero(candidates & varying & flat)
    if not y.size:
        return evidence
    theta = bins[y, x] * (np.pi / count)
    dy = np.rint(wavelength * np.sin(theta)).astype(int)
    dx = np.rint(wavelength * np.cos(theta)).astype(int)
    inside = ((y >= abs(dy)) & (y < h - abs(dy))
              & (x >= abs(dx)) & (x < w - abs(dx)))
    y, x, dy, dx = (a[inside] for a in (y, x, dy, dx))
    # Every term (v - min) * (max - v) is nonnegative. A zero sum
    # identifies a two-level signal without a per-pixel histogram.
    kernel = np.ones((size, size), np.uint8)
    low, high = cv2.erode(work, kernel)[y, x], cv2.dilate(work, kernel)[y, x]

    def total(a: np.ndarray) -> np.ndarray:
        return cv2.boxFilter(a, -1, (size, size), normalize=False,
                             borderType=cv2.BORDER_REPLICATE)[y, x]

    binary = (low + high) * total(work) == total(work * work) + size**2 * low * high
    matched = np.ones(y.size, bool)
    for i, j in np.ndindex(3, 3):
        row, col = y + i, x + j
        same = ((padded[row, col] == padded[row - dy, col - dx])
                & (padded[row, col] == padded[row + dy, col + dx]))
        matched &= same
    for sign in (-1, 1):
        shifted = (y + sign * dy, x + sign * dx)
        binary &= (patch_low[shifted] == low) & (patch_high[shifted] == high)
    evidence[y, x] = matched | binary
    return evidence


def _gabor_terms(
    image: Gray,
    exclusion_mask: Mask,
    foreground: Mask | None = None,
    kernel_size: int = 17,
    sigma: float = 4.0,
    wavelength: float = 9.0,
    gamma: float = 1.0,
    orientation_window: int = 15,
    coherence_threshold: float = 0.5,
    num_orientations: int = 16,
    periodicity_window: int | None = None,
    periodicity_threshold: float = 0.35,
) -> tuple[np.ndarray, Mask, np.ndarray, Mask]:
    """Clipped matched response, enhance mask, local mean and exclusions."""
    unusable = _unusable_pixels(image, exclusion_mask, foreground)
    window = _odd_size(orientation_window, "orientation_window")
    size, sigma, wavelength, gamma = _validated_gabor_params(kernel_size, sigma, wavelength, gamma)
    if periodicity_window is None:
        period_window = 2 * math.ceil(wavelength) + 1
    else:
        period_window = _odd_size(periodicity_window, "periodicity_window")
    coherence_min = _number(coherence_threshold, "coherence_threshold")
    if not 0 <= coherence_min <= 1:
        raise ValueError(f"coherence_threshold must be in [0, 1], got {coherence_min}")
    periodicity_min = _number(periodicity_threshold, "periodicity_threshold")
    if not 0 <= periodicity_min <= 1:
        raise ValueError(f"periodicity_threshold must be in [0, 1], got {periodicity_min}")
    if isinstance(num_orientations, (bool, np.bool_)) or not isinstance(
        num_orientations, (int, np.integer)
    ):
        raise TypeError(f"Expected an integer num_orientations, got {type(num_orientations).__name__}")
    if num_orientations < 1:
        raise ValueError(f"num_orientations must be positive, got {num_orientations}")
    count = int(num_orientations)
    pairs = [_gabor_pair(i * np.pi / count, size, sigma, wavelength, gamma) for i in range(count)]

    # The repetition check samples band energy one wavelength away along the
    # wave direction (bilinear, so up to ceil(wavelength) pixels per axis).
    shift_window = 2 * math.ceil(wavelength) + 1

    def propagate(mask: np.ndarray) -> np.ndarray:
        orientation = expand_exclusion_mask(expand_exclusion_mask(mask, 3), window)
        filtering = expand_exclusion_mask(expand_exclusion_mask(mask, size), period_window)
        return orientation | expand_exclusion_mask(filtering, shift_window)

    accumulated = propagate(exclusion_mask)
    blocked = propagate(unusable)

    work = np.where(unusable, 0.0, image.astype(np.float64))
    wave, coherence, _ = _orientation_field(work, unusable, window)
    candidates = ~blocked & (coherence >= coherence_min)

    del coherence
    if not candidates.any():
        return np.zeros(image.shape, np.float64), candidates, work, accumulated

    def box(values: np.ndarray, side: int) -> np.ndarray:
        return cv2.boxFilter(values, cv2.CV_64F, (side, side), normalize=True,
                             borderType=cv2.BORDER_REPLICATE)

    period_side = int(wavelength) | 1
    local_mean = (box(work, size) + box(work, period_side)) * 0.5
    # Variance over every pixel the band energy reads (radius
    # size // 2 + period_window // 2), so a distant edge seen by the Gabor
    # filters is also counted in the denominator.
    support = size + period_window - 1
    signal_energy = np.maximum(box(work * work, support) - box(work, support) ** 2, 0.0)
    bins = np.rint(wave / (np.pi / count)).astype(np.int64) % count
    del wave
    # Candidates grouped by orientation bin; each bin's filters run on the
    # whole image (identical borders), but only its own pixels are kept.
    # Band energy and repetition are stored per candidate, not per pixel.
    ys, xs = np.nonzero(candidates)
    order = np.argsort(bins[ys, xs], kind="stable")
    indices, starts = np.unique(bins[ys[order], xs[order]], return_index=True)
    even_response = np.zeros_like(work)
    band_energy = np.zeros(ys.size)
    repetition = np.zeros(ys.size)
    for index, start, stop in zip(indices, starts, [*starts[1:], ys.size]):
        group = order[start:stop]
        y, x = ys[group], xs[group]
        even_kernel, odd_kernel = pairs[index]
        even = cv2.filter2D(work, cv2.CV_64F, even_kernel, borderType=cv2.BORDER_REPLICATE)
        power = cv2.filter2D(work, cv2.CV_64F, odd_kernel, borderType=cv2.BORDER_REPLICATE)
        power *= power
        power += even * even
        even_response[y, x] = even[y, x]
        del even
        energy = box(power, period_window)
        del power
        theta = index * np.pi / count
        dx, dy = wavelength * math.cos(theta), wavelength * math.sin(theta)
        centre = energy[y, x]
        before = _shifted(energy, -dx, -dy)[y, x]
        after = _shifted(energy, dx, dy)[y, x]
        del energy
        lowest = np.minimum(np.minimum(before, centre), after)
        highest = np.maximum(np.maximum(before, centre), after)
        uniformity = np.zeros_like(centre)
        np.divide(lowest, highest, out=uniformity, where=highest > _ENERGY_EPSILON)
        band_energy[group] = centre
        repetition[group] = uniformity

    signal = signal_energy[ys, xs]
    periodicity = np.zeros(ys.size)
    np.divide(band_energy, 2.0 * signal, out=periodicity, where=signal > _ENERGY_EPSILON)
    passed = ((periodicity >= periodicity_min) & (repetition >= _MIN_REPETITION)
              & (signal > _ENERGY_EPSILON))
    del band_energy, repetition, periodicity, signal, order
    enhance = np.zeros_like(candidates)
    enhance[ys[passed], xs[passed]] = True
    del ys, xs, passed
    if not enhance.any():
        return np.zeros(image.shape, np.float64), enhance, local_mean, accumulated

    radius = support // 2 + math.ceil(wavelength)
    enhance = _supported_cycles(
        work, enhance, bins, count, wavelength, local_mean, signal_energy, radius
    )
    enhance = _local_structure(work, enhance, bins, count, size, wavelength)
    amplitude = np.sqrt(2.0 * signal_energy[enhance])
    response = np.zeros(image.shape, np.float64)
    response[enhance] = np.clip(even_response[enhance], -amplitude, amplitude)
    return response, enhance, local_mean, accumulated


def gabor_enhance(
    image: Gray,
    exclusion_mask: Mask,
    foreground: Mask | None = None,
    kernel_size: int = 17,
    sigma: float = 4.0,
    wavelength: float = 9.0,
    gamma: float = 1.0,
    orientation_window: int = 15,
    coherence_threshold: float = 0.5,
    num_orientations: int = 16,
    periodicity_window: int | None = None,
    periodicity_threshold: float = 0.35,
) -> tuple[Gray, Mask]:
    """Enhance ridges with Gabor filters steered by local orientation.

    The wave orientation of every pixel is quantized to ``num_orientations``
    equally spaced angles in [0, pi) and filtered with the matching kernel
    from ``gabor_kernel``. The output is a local mean plus
    the Gabor response, which keeps a clean ridge pattern intact while
    suppressing noise that does not match the local orientation. The
    response is clipped to the local signal amplitude ``sqrt(2 * V)``
    (``V``: image variance over the periodicity support below; a cosine of
    amplitude ``a`` has ``V = a**2 / 2``). A final clamp keeps each output
    within the observed kernel range.
    Average the one-period and kernel means to balance local brightness
    tracking against noise suppression. Never introduce a new 0 or 255.

    A pixel is enhanced only if all of these hold:

    - coherence >= ``coherence_threshold`` (reliable orientation);
    - periodicity >= ``periodicity_threshold``: the even/odd Gabor pair
      energy averaged over the ``periodicity_window`` (default: the
      smallest odd size covering two wavelengths) divided by ``2 * V``,
      with ``V`` taken over ``kernel_size + periodicity_window - 1``.
      Repeated ridges near the tuned wavelength score near 1; isolated
      edges, noise and off-band patterns score low;
    - repetition: the band energy one wavelength before and after the pixel
      along the wave direction is at least 0.7 of the largest of the three,
      so isolated lines are not turned into ringing ridges;
    - at least one wavelength of real support on each side, with bright
      and dark samples on both sides and five alternating transitions;
    - local structure at the target itself, preserving flat gaps;
    - no footprint touches an excluded or background pixel.

    All other pixels keep their original value. ``foreground`` (bool, True
    = fingerprint) defaults to the whole image.

    Returns ``(enhanced_image, accumulated_exclusion_mask)``: the input
    exclusions propagated through the orientation footprint (radius
    ``1 + orientation_window // 2``) and the Gabor, periodicity and
    repetition footprint (radius ``kernel_size // 2 +
    periodicity_window // 2 + ceil(wavelength)``; 26 with the defaults).
    Background is not added to the mask.

    Raises:
        TypeError, ValueError: for invalid images, masks or parameters.
    """
    response, enhance, local_mean, accumulated = _gabor_terms(
        image, exclusion_mask, foreground, kernel_size, sigma, wavelength, gamma,
        orientation_window, coherence_threshold, num_orientations, periodicity_window,
        periodicity_threshold,
    )
    return _compose(image, response, enhance, local_mean, int(kernel_size)), accumulated


def _compose(image: Gray, response: np.ndarray, enhance: Mask, local_mean: np.ndarray,
             size: int) -> Gray:
    """Local mean plus response, clamped to the observed kernel range."""
    output = image.copy()
    if not enhance.any():
        return output
    footprint = np.ones((size, size), np.uint8)
    low = cv2.erode(image, footprint)[enhance]
    high = cv2.dilate(image, footprint)[enhance]
    original = image[enhance]
    low = np.maximum(low, (original != 0).astype(np.uint8))
    high = np.minimum(high, np.where(original == 255, 255, 254))
    values = np.clip(np.rint(local_mean[enhance] + response[enhance]), low, high)
    output[enhance] = values.astype(np.uint8)
    return output


def gabor_band(
    image: Gray,
    exclusion_mask: Mask,
    foreground: Mask | None = None,
    **params,
) -> tuple[np.ndarray, Mask, Gray, Mask]:
    """Matched ridge band and the ``gabor_enhance`` result from one pass.

    Returns ``(band, supported, enhanced, accumulated_exclusion_mask)``.
    ``band`` is the float64 even Gabor response clipped to the local
    amplitude where ``supported`` (every evidence test passed) and 0
    elsewhere; ``enhanced`` equals ``gabor_enhance`` output. Neither depends
    on excluded or background values. Adding a multiple of ``band`` scales
    the ridge oscillation without touching the local mean or off-band
    detail. Parameters and exclusions match ``gabor_enhance``.
    """
    response, enhance, local_mean, accumulated = _gabor_terms(
        image, exclusion_mask, foreground, **params)
    size = int(params.get("kernel_size", 17))
    return response, enhance, _compose(image, response, enhance, local_mean, size), accumulated
