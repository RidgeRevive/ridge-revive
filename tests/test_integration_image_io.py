"""Image I/O regressions using only small synthetic, non-biometric images."""
import os
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from src.integration.image_io import load_grayscale, save_png


class ImageLoadingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.image = np.arange(63, dtype=np.uint8).reshape(7, 9)

    def encoded_file(self, image=None, name="input.png"):
        image = self.image if image is None else image
        success, data = cv2.imencode(".png", image)
        self.assertTrue(success)
        source = self.directory / name
        source.write_bytes(data.tobytes())
        return source

    def test_valid_grayscale_image_loading_preserves_coordinates(self):
        loaded = load_grayscale(str(self.encoded_file()))
        np.testing.assert_array_equal(loaded, self.image)
        self.assertEqual(loaded.shape, (7, 9))
        self.assertEqual(loaded.dtype, np.uint8)

    def test_unicode_windows_compatible_path(self):
        directory = self.directory / "görüntüler_日本語"
        directory.mkdir()
        source = self.encoded_file(name="kaynak_çığ_图像.png")
        destination = directory / source.name
        source.rename(destination)
        np.testing.assert_array_equal(load_grayscale(destination), self.image)

    def test_color_image_decodes_to_grayscale_with_same_dimensions(self):
        color = np.stack([self.image, self.image, self.image], axis=-1)
        loaded = load_grayscale(self.encoded_file(color))
        np.testing.assert_array_equal(loaded, self.image)

    def test_exif_orientation_does_not_rotate_encoded_coordinates(self):
        success, encoded = cv2.imencode(".jpg", self.image)
        self.assertTrue(success)
        # A little-endian TIFF IFD containing orientation 6 (90 degrees CW).
        tiff = (b"II" + struct.pack("<HIH", 42, 8, 1)
                + struct.pack("<HHI", 0x0112, 3, 1)
                + struct.pack("<H", 6) + b"\x00\x00"
                + struct.pack("<I", 0))
        exif = b"Exif\x00\x00" + tiff
        jpeg = encoded.tobytes()
        tagged = jpeg[:2] + b"\xff\xe1" + struct.pack(">H", len(exif) + 2) + exif + jpeg[2:]
        source = self.directory / "oriented.jpg"
        source.write_bytes(tagged)
        loaded = load_grayscale(source)
        expected = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
        self.assertEqual(loaded.shape, self.image.shape)
        np.testing.assert_array_equal(loaded, expected)

    def test_missing_file_is_reported(self):
        with self.assertRaisesRegex(FileNotFoundError, "does not exist"):
            load_grayscale(self.directory / "missing.png")

    def test_directory_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "not a regular file"):
            load_grayscale(self.directory)

    def test_empty_file_is_rejected(self):
        source = self.directory / "empty.png"
        source.write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "empty"):
            load_grayscale(source)

    def test_corrupt_file_is_rejected(self):
        source = self.directory / "corrupt.png"
        source.write_bytes(b"synthetic invalid image file")
        with self.assertRaisesRegex(ValueError, "Could not decode"):
            load_grayscale(source)

    def test_invalid_decoded_shape_and_dtype_are_rejected(self):
        source = self.encoded_file()
        for decoded, error in (
            (np.zeros((0, 3), np.uint8), ValueError),
            (np.zeros((3, 3, 3), np.uint8), ValueError),
            (np.zeros((3, 3), np.uint16), TypeError),
            ([[1, 2]], TypeError),
        ):
            with self.subTest(decoded_type=type(decoded), error=error):
                with patch("src.integration.image_io.cv2.imdecode", return_value=decoded):
                    with self.assertRaises(error):
                        load_grayscale(source)

    def test_decoder_error_is_chained(self):
        source = self.encoded_file()
        failure = cv2.error("synthetic decoder failure")
        with patch("src.integration.image_io.cv2.imdecode", side_effect=failure):
            with self.assertRaisesRegex(ValueError, "Could not decode") as raised:
                load_grayscale(source)
        self.assertIs(raised.exception.__cause__, failure)

    def test_unexpected_decoder_error_is_not_swallowed(self):
        source = self.encoded_file()
        failure = RuntimeError("unexpected decoder failure")
        with patch("src.integration.image_io.cv2.imdecode", side_effect=failure):
            with self.assertRaises(RuntimeError) as raised:
                load_grayscale(source)
        self.assertIs(raised.exception, failure)

    def test_read_failure_is_not_swallowed(self):
        source = self.encoded_file()
        failure = PermissionError("synthetic read failure")
        with patch.object(Path, "read_bytes", side_effect=failure):
            with self.assertRaises(PermissionError) as raised:
                load_grayscale(source)
        self.assertIs(raised.exception, failure)


class PngExportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.image = np.arange(63, dtype=np.uint8).reshape(7, 9)

    def test_png_roundtrip_and_unicode_export(self):
        destination = self.directory / "çıktı_图像.PNG"
        returned = save_png(destination, self.image)
        self.assertEqual(returned, destination)
        np.testing.assert_array_equal(load_grayscale(destination), self.image)

    def test_non_contiguous_read_only_input_is_not_modified(self):
        image = self.image[::-1, ::2]
        expected = image.copy()
        image.flags.writeable = False
        destination = save_png(self.directory / "view.png", image)
        np.testing.assert_array_equal(image, expected)
        np.testing.assert_array_equal(load_grayscale(destination), expected)

    def test_existing_input_image_cannot_be_overwritten(self):
        source = save_png(self.directory / "input.png", self.image)
        original_bytes = source.read_bytes()
        image = load_grayscale(source)
        with self.assertRaisesRegex(FileExistsError, "Refusing to overwrite"):
            save_png(source, image + 1)
        self.assertEqual(source.read_bytes(), original_bytes)

    def test_any_existing_destination_is_preserved(self):
        destination = self.directory / "existing.png"
        destination.write_bytes(b"existing non-image content")
        with self.assertRaises(FileExistsError):
            save_png(destination, self.image)
        self.assertEqual(destination.read_bytes(), b"existing non-image content")

    def test_hard_link_alias_cannot_overwrite_source(self):
        source = save_png(self.directory / "source.png", self.image)
        alias = self.directory / "alias.png"
        os.link(source, alias)
        expected = source.read_bytes()
        with self.assertRaises(FileExistsError):
            save_png(alias, self.image + 1)
        self.assertEqual(source.read_bytes(), expected)

    def test_invalid_image_shape_and_dtype_are_rejected_before_writing(self):
        destination = self.directory / "invalid.png"
        for image, error in (
            ([[1, 2]], TypeError),
            (self.image.astype(np.uint16), TypeError),
            (self.image.astype(np.float32), TypeError),
            (np.zeros((0, 2), np.uint8), ValueError),
            (np.zeros((2, 2, 3), np.uint8), ValueError),
            (np.zeros((2,), np.uint8), ValueError),
        ):
            with self.subTest(image_type=type(image), error=error):
                with self.assertRaises(error):
                    save_png(destination, image)
                self.assertFalse(destination.exists())

    def test_non_png_suffix_is_rejected(self):
        for name in ("output", "output.jpg", "output.png.jpg"):
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, ".png destination"):
                    save_png(self.directory / name, self.image)
                self.assertFalse((self.directory / name).exists())

    def test_missing_parent_directory_is_not_created(self):
        destination = self.directory / "missing" / "output.png"
        with self.assertRaises(FileNotFoundError):
            save_png(destination, self.image)
        self.assertFalse(destination.parent.exists())

    def test_encoding_failure_flag_does_not_create_output(self):
        destination = self.directory / "failed.png"
        with patch("src.integration.image_io.cv2.imencode", return_value=(False, None)):
            with self.assertRaisesRegex(ValueError, "PNG encoding failed"):
                save_png(destination, self.image)
        self.assertFalse(destination.exists())

    def test_invalid_encoded_buffers_do_not_create_output(self):
        destination = self.directory / "failed.png"
        for encoded in (None, np.empty(0, np.uint8), np.ones(5, np.uint16), b"bytes"):
            with self.subTest(encoded_type=type(encoded)):
                with patch("src.integration.image_io.cv2.imencode", return_value=(True, encoded)):
                    with self.assertRaisesRegex(ValueError, "PNG encoding failed"):
                        save_png(destination, self.image)
                self.assertFalse(destination.exists())

    def test_encoder_error_is_chained_without_creating_output(self):
        destination = self.directory / "failed.png"
        failure = cv2.error("synthetic encoder failure")
        with patch("src.integration.image_io.cv2.imencode", side_effect=failure):
            with self.assertRaisesRegex(ValueError, "PNG encoding failed") as raised:
                save_png(destination, self.image)
        self.assertIs(raised.exception.__cause__, failure)
        self.assertFalse(destination.exists())

    def test_unexpected_encoder_error_is_not_swallowed(self):
        destination = self.directory / "failed.png"
        failure = RuntimeError("unexpected encoder failure")
        with patch("src.integration.image_io.cv2.imencode", side_effect=failure):
            with self.assertRaises(RuntimeError) as raised:
                save_png(destination, self.image)
        self.assertIs(raised.exception, failure)
        self.assertFalse(destination.exists())

    def test_creation_failure_preserves_existing_files(self):
        destination = self.directory / "protected.png"
        sentinel = self.directory / "sentinel.png"
        sentinel.write_bytes(b"existing data")
        with patch.object(Path, "open", side_effect=PermissionError("synthetic create failure")):
            with self.assertRaises(PermissionError):
                save_png(destination, self.image)
        self.assertEqual(sentinel.read_bytes(), b"existing data")
        self.assertFalse(destination.exists())

    def test_destination_created_between_check_and_open_is_preserved(self):
        destination = self.directory / "raced.png"
        real_open = Path.open

        def create_then_open(path, mode="r", *args, **kwargs):
            if path == destination and mode == "xb":
                with real_open(destination, "wb") as competing:
                    competing.write(b"competing export")
            return real_open(path, mode, *args, **kwargs)

        with patch.object(Path, "open", new=create_then_open):
            with self.assertRaises(FileExistsError):
                save_png(destination, self.image)
        self.assertEqual(destination.read_bytes(), b"competing export")

    def test_failed_write_removes_only_new_incomplete_output(self):
        destination = self.directory / "failed.png"
        sentinel = self.directory / "sentinel.png"
        sentinel.write_bytes(b"existing data")
        real_open = Path.open

        class FailedWriter:
            def __enter__(self):
                self.output = real_open(destination, "xb")
                return self

            def write(self, payload):
                self.output.write(payload[:5])
                raise OSError("synthetic disk write failure")

            def fileno(self):
                return self.output.fileno()

            def __exit__(self, *exc):
                self.output.close()

        with patch.object(Path, "open", return_value=FailedWriter()):
            with self.assertRaisesRegex(OSError, "synthetic disk write failure"):
                save_png(destination, self.image)
        self.assertFalse(destination.exists())
        self.assertEqual(sentinel.read_bytes(), b"existing data")

    def test_short_write_is_reported_and_removed(self):
        destination = self.directory / "short.png"
        real_open = Path.open

        class ShortWriter:
            def __enter__(self):
                self.output = real_open(destination, "xb")
                return self

            def write(self, payload):
                return self.output.write(payload[:5])

            def fileno(self):
                return self.output.fileno()

            def __exit__(self, *exc):
                self.output.close()

        with patch.object(Path, "open", return_value=ShortWriter()):
            with self.assertRaisesRegex(OSError, "complete encoded image"):
                save_png(destination, self.image)
        self.assertFalse(destination.exists())

    def test_identity_failure_reports_possible_incomplete_output(self):
        destination = self.directory / "unverified-output.png"
        cause = OSError("synthetic identity lookup failure")
        with patch("src.integration.image_io.os.fstat", side_effect=cause):
            with self.assertRaises(OSError) as raised:
                save_png(destination, self.image)
        self.assertIs(raised.exception, cause)
        self.assertIn("incomplete PNG may remain", " ".join(raised.exception.__notes__))
        self.assertTrue(destination.exists())
        self.assertEqual(destination.stat().st_size, 0)

    def test_failed_write_does_not_remove_replacement_destination(self):
        destination = self.directory / "replaced.png"
        moved = self.directory / "moved-incomplete.png"
        real_open = Path.open

        class ReplacedWriter:
            def __enter__(self):
                self.output = real_open(destination, "xb")
                return self

            def fileno(self):
                return self.output.fileno()

            def write(self, payload):
                self.output.write(payload[:5])
                self.output.close()
                destination.rename(moved)
                with real_open(destination, "wb") as replacement:
                    replacement.write(b"replacement file")
                raise OSError("synthetic interrupted export")

            def __exit__(self, *exc):
                self.output.close()

        with patch.object(Path, "open", return_value=ReplacedWriter()):
            with self.assertRaisesRegex(OSError, "synthetic interrupted export") as raised:
                save_png(destination, self.image)
        self.assertEqual(destination.read_bytes(), b"replacement file")
        self.assertTrue(moved.exists())
        self.assertIn("concurrently replaced", " ".join(raised.exception.__notes__))


if __name__ == "__main__":
    unittest.main()
