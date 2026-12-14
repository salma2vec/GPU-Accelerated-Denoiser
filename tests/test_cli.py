"""Black-box PGM/argument tests; only the Python standard library is needed."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

BINARY = str(Path(sys.argv.pop(1)).resolve())


class CliContract(unittest.TestCase):
    def run_image(self, payload, sigma="0", *args):
        with tempfile.TemporaryDirectory() as directory:
            source, target = Path(directory) / "in.pgm", Path(directory) / "out.pgm"
            source.write_bytes(payload)
            result = subprocess.run([BINARY, str(source), str(target), sigma, *args], capture_output=True, timeout=20)
            return result, target.read_bytes() if target.exists() else None

    def test_binary_identity_preserves_whitespace_raster_bytes(self):
        for first in [0, 9, 10, 13, 32, 255]:
            raster = bytes([first]) + bytes(range(63))
            result, output = self.run_image(b"P5\n# input\n8 8\n255\n" + raster)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(output, b"P5\n8 8\n255\n" + raster)

    def test_crlf_header(self):
        result, output = self.run_image(b"P5\r\n8 8\r\n255\r\n" + bytes([10]) * 64)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(output[-64:], bytes([10]) * 64)

    def test_ascii_comments(self):
        result, output = self.run_image(b"P2\n8 8\n255\n" + b"# value\n17\n" * 64)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(output[-64:], bytes([17]) * 64)

    def test_fractional_sigma_and_basic_stage(self):
        result, output = self.run_image(b"P5\n8 8\n255\n" + bytes([100]) * 64, "1.5", "cpu", "--basic")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(output[-64:], bytes([100]) * 64)

    def test_truncated_and_invalid_images(self):
        for payload in [b"P5\n8 8\n255\nabc", b"P2\n8 8\n255\n999", b"P5\n-8 8\n255\n", b"P5\n8 8\n65535\n"]:
            result, output = self.run_image(payload)
            self.assertNotEqual(result.returncode, 0)
            self.assertIsNone(output)

    def test_invalid_noise(self):
        image = b"P5\n8 8\n255\n" + bytes(64)
        for sigma in ["-1", "nan", "inf", "20x"]:
            result, output = self.run_image(image, sigma)
            self.assertNotEqual(result.returncode, 0)
            self.assertIsNone(output)

    def test_unknown_backend_or_option(self):
        image = b"P5\n8 8\n255\n" + bytes(64)
        for args in [("magic",), ("cpu", "--unknown")]:
            result, output = self.run_image(image, "10", *args)
            self.assertNotEqual(result.returncode, 0)
            self.assertIsNone(output)


if __name__ == "__main__":
    unittest.main()
