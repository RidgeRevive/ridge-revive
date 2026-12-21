"""Explicit grayscale image loading and non-overwriting PNG export."""
import os
from pathlib import Path

import cv2
import numpy as np

from src.common.contracts import Gray


def _validate_grayscale(image: Gray) -> None:
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
        raise TypeError("Expected a grayscale uint8 NumPy array")
    if image.ndim != 2 or not image.size:
        raise ValueError("Expected a nonempty two-dimensional grayscale image")


def load_grayscale(path: str | Path) -> Gray:
    """Decode a file at a Unicode path as grayscale without changing its size.

    Missing files and filesystem errors retain their standard exception types.
    Empty, corrupt or invalid decoded images raise ``ValueError``/``TypeError``.
    """
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Image file does not exist: {source}")
    if not source.is_file():
        raise ValueError(f"Image path is not a regular file: {source}")
    data = source.read_bytes()
    if not data:
        raise ValueError(f"Image file is empty: {source}")
    try:
        flags = cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION
        image = cv2.imdecode(np.frombuffer(data, np.uint8), flags)
    except cv2.error as error:
        raise ValueError(f"Could not decode image file: {source}") from error
    if image is None:
        raise ValueError(f"Could not decode image file: {source}")
    _validate_grayscale(image)
    return image


def save_png(path: str | Path, image: Gray) -> Path:
    """Export an explicitly requested PNG, refusing every existing destination.

    Exclusive creation protects source images and existing aliases. No parent
    directory is created. Failed writes attempt to remove only the newly created
    output; unverifiable ownership and cleanup failures are attached to the error.
    """
    _validate_grayscale(image)
    destination = Path(path)
    if destination.suffix.lower() != ".png":
        raise ValueError("PNG export requires a .png destination")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Refusing to overwrite an existing file: {destination}")
    try:
        success, encoded = cv2.imencode(".png", image)
    except cv2.error as error:
        raise ValueError("PNG encoding failed; no image was written") from error
    if (not success or not isinstance(encoded, np.ndarray)
            or encoded.dtype != np.uint8 or encoded.size == 0
            or encoded.ndim not in (1, 2)):
        raise ValueError("PNG encoding failed; no image was written")
    payload = encoded.tobytes()
    created_identity = None
    created_output = False
    try:
        with destination.open("xb") as output:
            created_output = True
            created_identity = os.fstat(output.fileno())
            if output.write(payload) != len(payload):
                raise OSError("PNG export did not write the complete encoded image")
    except BaseException as error:
        # Also clean up on interruption; every exception is re-raised.
        if created_identity is not None:
            try:
                current = destination.stat(follow_symlinks=False)
                if os.path.samestat(created_identity, current):
                    destination.unlink(missing_ok=True)
                else:
                    error.add_note("PNG cleanup left a concurrently replaced destination unchanged")
            except FileNotFoundError:
                pass  # The incomplete output has already been removed.
            except OSError as cleanup_error:
                error.add_note(f"Could not remove incomplete PNG output: {destination}")
                raise error from cleanup_error
        elif created_output:
            # Without a file identity, unlinking by name could remove a
            # replacement belonging to someone else. Report the possible remnant.
            error.add_note(f"Could not verify output ownership; incomplete PNG may remain: {destination}")
        raise
    return destination
