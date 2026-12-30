"""P69 regression tests: IHDR 2^31-1 bounds, tEXt spec validation, max_bytes, atomic export, CLI bounds."""
from __future__ import annotations

import os
import struct
import tempfile
import unittest
import zlib

import pngparser
from pngparser import (
    PngFormatError,
    PngUnsupportedError,
    decode_png,
    load,
    write_pam,
    write_ppm,
)
from test_pngparser import SIGNATURE, encode_png, make_chunk


class TestP69SpecAndBoundsHardening(unittest.TestCase):
    def test_ihdr_rejects_dimensions_above_2_pow_31_minus_1(self):
        for width, height in ((0x80000000, 1), (1, 0x80000000), (0xFFFFFFFF, 1)):
            with self.subTest(width=width, height=height):
                ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
                data = (
                    SIGNATURE
                    + make_chunk(b"IHDR", ihdr)
                    + make_chunk(b"IDAT", zlib.compress(b"\x00\x00\x00\x00"))
                    + make_chunk(b"IEND", b"")
                )
                with self.assertRaises(PngFormatError):
                    decode_png(data, max_pixels=2**33)

    def test_text_chunk_validation_per_png_spec(self):
        base_row = [b"\x01\x02\x03"]
        # Valid keyword with single internal space and Latin-1 high byte
        valid = encode_png(1, 1, 8, 2, rows=base_row, texts=[("Short Key", "val"), ("K\xe4se", "ok")])
        img = decode_png(valid)
        self.assertEqual(img.text, {"Short Key": "val", "K\xe4se": "ok"})

        # Missing NUL separator
        no_nul = encode_png(1, 1, 8, 2, rows=base_row, extra_chunks=[(b"tEXt", b"NoSeparatorHere")])
        with self.assertRaises(PngFormatError):
            decode_png(no_nul)

        # Invalid keywords: empty, >79 bytes, leading/trailing/double space, control char
        bad_keywords = [
            b"",
            b"A" * 80,
            b" Leading",
            b"Trailing ",
            b"Double  Space",
            b"Ctrl\x07Char",
            b"Del\x7fChar",
            b"C1\x85Char",
        ]
        for kw in bad_keywords:
            with self.subTest(keyword=kw):
                raw = encode_png(1, 1, 8, 2, rows=base_row, extra_chunks=[(b"tEXt", kw + b"\x00value")])
                with self.assertRaises(PngFormatError):
                    decode_png(raw)

    def test_load_max_bytes_guard(self):
        png_bytes = encode_png(2, 2, 8, 2, rows=[b"\x00" * 6, b"\xff" * 6])
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "sample.png")
            with open(p, "wb") as fh:
                fh.write(png_bytes)

            with self.assertRaises(ValueError):
                load(p, max_bytes=0)

            with self.assertRaises(PngUnsupportedError):
                load(p, max_bytes=len(png_bytes) - 1)

            img = load(p, max_bytes=len(png_bytes))
            self.assertEqual((img.width, img.height), (2, 2))

    def test_atomic_write_ppm_and_pam_leave_no_temp_files(self):
        img = decode_png(encode_png(2, 1, 8, 6, rows=[b"\x10\x20\x30\xff\x40\x50\x60\x80"]))
        with tempfile.TemporaryDirectory() as td:
            ppm_path = os.path.join(td, "out.ppm")
            pam_path = os.path.join(td, "out.pam")
            write_ppm(img, ppm_path)
            write_pam(img, pam_path)
            self.assertEqual(sorted(os.listdir(td)), ["out.pam", "out.ppm"])
            with open(ppm_path, "rb") as fh:
                self.assertTrue(fh.read().startswith(b"P6\n2 1\n255\n"))
            with open(pam_path, "rb") as fh:
                self.assertTrue(fh.read().startswith(b"P7\nWIDTH 2\nHEIGHT 1\n"))

    def test_cli_rejects_negative_pixels(self):
        with self.assertRaises(SystemExit) as cm:
            pngparser.main(["dummy.png", "--pixels", "-1"])
        self.assertEqual(cm.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
